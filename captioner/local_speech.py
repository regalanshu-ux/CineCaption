import logging
import os
import queue
import re
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_FRAMES = 1536  # 96 ms (exact 3 x 512-sample Silero VAD windows)
AUDIO_QUEUE_MAXSIZE = 60
PRE_ROLL_CHUNKS = 3
SILENCE_TAIL_CHUNKS = 5  # ~500 ms pause finalizes an utterance
MAX_UTTERANCE_SAMPLES = int(6.5 * SAMPLE_RATE)
MIN_UTTERANCE_SAMPLES = int(0.45 * SAMPLE_RATE)
PARTIAL_UPDATE_INTERVAL_SEC = 1.0
SPEECH_PROB_THRESHOLD = 0.42
RMS_FALLBACK_THRESHOLD = 0.008

ALLOWED_AUTO_LANGUAGES = ("ru", "nl", "it", "de", "es")


def _models_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def _default_local_model() -> str:
    override = os.environ.get("CINECAPTION_LOCAL_MODEL")
    if override:
        return override
    small_cache = _models_dir() / "models--Systran--faster-whisper-small" / "snapshots"
    if small_cache.is_dir() and any(small_cache.glob("*/model.bin")):
        return "small"
    return "base"


DEFAULT_LOCAL_MODEL = _default_local_model()

_SOURCE_PARAM_TO_WHISPER = {
    "auto": None,
    "ru-RU": "ru",
    "nl-NL": "nl",
    "it-IT": "it",
    "de-DE": "de",
    "es-ES": "es",
    "es-US": "es",
    "fr-FR": "fr",
    "en-US": "en",
}

_HALLUCINATION_EXACT = frozenset(
    {
        "thank you",
        "thank you.",
        "thank you!",
        "thank you for watching",
        "thank you for watching.",
        "thanks for watching",
        "thanks for watching.",
        "bye",
        "bye.",
        "you",
        "...",
        ".",
    }
)
_NON_SPEECH_PATTERN = re.compile(r"^[\s\W_♪♫\[\]\(\)]+$")
_BRACKET_NOISE_PATTERN = re.compile(r"^[\[\(]\s*(music|applause|laughter|silence|noise)\s*[\]\)]$", re.I)


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        if audio.shape[1] == 1:
            mono = audio[:, 0]
        else:
            mono = np.mean(audio, axis=1, dtype=np.float32)
    else:
        mono = audio.astype(np.float32, copy=False)
    return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)


def _is_hallucination(text: str, no_speech_prob: float = 0.0) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if _NON_SPEECH_PATTERN.match(cleaned) or _BRACKET_NOISE_PATTERN.match(cleaned):
        return True
    if cleaned.lower() in _HALLUCINATION_EXACT:
        return True
    if no_speech_prob > 0.72 and len(cleaned.split()) <= 3:
        return True
    return False


def _pick_movie_language(language_probs, history: deque[str]) -> str:
    """Select the highest-probability language restricted to the supported movie audio pool."""
    if language_probs:
        prob_map = dict(language_probs)
        best_lang = max(ALLOWED_AUTO_LANGUAGES, key=lambda code: prob_map.get(code, 0.0))
        best_prob = prob_map.get(best_lang, 0.0)
        if best_prob >= 0.35 or not history:
            return best_lang

    if history:
        return Counter(history).most_common(1)[0][0]
    return "en"


class _SileroChunkVad:
    """Lightweight frame-level speech detector using faster-whisper's Silero VAD model."""

    def __init__(self):
        self._vad = None
        try:
            from faster_whisper.vad import get_vad_model

            self._vad = get_vad_model()
        except Exception:
            logger.debug("Silero VAD unavailable; using RMS threshold fallback", exc_info=True)

    def reset(self):
        pass

    def is_speech(self, chunk: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms < 0.0015:
            return False
        if self._vad is None:
            return rms >= RMS_FALLBACK_THRESHOLD

        try:
            mono = chunk.astype(np.float32, copy=False)
            rem = len(mono) % 512
            if rem:
                mono = np.pad(mono, (0, 512 - rem))
            probs = self._vad(mono)
            return float(np.max(probs)) >= SPEECH_PROB_THRESHOLD
        except Exception:
            logger.debug("Silero VAD chunk scoring failed; falling back to RMS", exc_info=True)
            return rms >= RMS_FALLBACK_THRESHOLD


class LocalSpeechTranslator:
    """Offline/free real-time movie speech-to-English translator using faster-whisper."""

    _model_lock = threading.Lock()
    _cached_model = None
    _cached_model_name = None

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or DEFAULT_LOCAL_MODEL

    @classmethod
    def _is_model_cached(cls, model_name: str) -> bool:
        snapshots = _models_dir() / f"models--Systran--faster-whisper-{model_name}" / "snapshots"
        return snapshots.is_dir() and any(snapshots.glob("*/model.bin"))

    @classmethod
    def _load_model(cls, model_name: str):
        with cls._model_lock:
            if cls._cached_model is not None and cls._cached_model_name == model_name:
                return cls._cached_model

            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from faster_whisper import WhisperModel

            models_dir = _models_dir()
            models_dir.mkdir(parents=True, exist_ok=True)
            max_threads = 4 if os.environ.get("RENDER") else 8
            threads = min(max_threads, os.cpu_count() or 2)
            cached_only = cls._is_model_cached(model_name)

            model = None
            for device, compute_type in (("cuda", "float16"), ("cpu", "int8")):
                try:
                    candidate = WhisperModel(
                        model_name,
                        device=device,
                        compute_type=compute_type,
                        cpu_threads=threads,
                        download_root=str(models_dir),
                        local_files_only=cached_only,
                    )
                    # Run a tiny silence probe so missing CUDA DLLs fail at load time, not mid-movie.
                    silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
                    list(candidate.transcribe(silence, beam_size=1, vad_filter=False)[0])
                    model = candidate
                    logger.info(
                        "Loaded local Whisper '%s' model on %s (%s)",
                        model_name,
                        device,
                        compute_type,
                    )
                    break
                except Exception as exc:
                    if device == "cuda":
                        logger.info("CUDA Whisper unavailable (%s); falling back to CPU int8", exc)
                        continue
                    if cached_only:
                        logger.info("Cached model incomplete (%s); retrying with download", exc)
                        cached_only = False
                        candidate = WhisperModel(
                            model_name,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=threads,
                            download_root=str(models_dir),
                            local_files_only=False,
                        )
                        model = candidate
                        break
                    raise

            cls._cached_model = model
            cls._cached_model_name = model_name
            return model

    def run(
        self,
        stop_event,
        publish_caption,
        get_target_language,
        source_language="auto",
        on_state=None,
    ):
        if on_state is not None:
            on_state("loading")

        model = self._load_model(self._model_name)
        if stop_event.is_set():
            return

        audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(
            maxsize=AUDIO_QUEUE_MAXSIZE
        )
        capture_error: list[Exception] = []

        def push_chunk(chunk: np.ndarray | None):
            if audio_queue.full():
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

        def capture_audio_loop():
            try:
                import soundcard as sc

                speaker = sc.default_speaker()
                if speaker is None:
                    raise RuntimeError("No audio output device was found.")

                loopback = sc.get_microphone(
                    id=str(speaker.name),
                    include_loopback=True,
                )
                logger.info("Capturing PC audio locally from %s", speaker.name)
                with loopback.recorder(
                    samplerate=SAMPLE_RATE,
                    blocksize=CHUNK_FRAMES,
                ) as recorder:
                    while not stop_event.is_set():
                        raw = recorder.record(numframes=CHUNK_FRAMES)
                        if stop_event.is_set():
                            break
                        push_chunk(_to_mono_float32(raw))
            except Exception as exc:
                capture_error.append(exc)
            finally:
                push_chunk(None)

        capture_thread = threading.Thread(
            target=capture_audio_loop,
            name="local-caption-audio-capture",
            daemon=True,
        )
        capture_thread.start()

        if on_state is not None:
            on_state("listening")

        vad = _SileroChunkVad()
        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_CHUNKS)
        speech_chunks: list[np.ndarray] = []
        speech_samples = 0
        silence_count = 0
        speaking = False
        utterance_counter = 0
        current_utterance_id = None
        last_partial_time = 0.0
        last_partial_text = ""
        language_history: deque[str] = deque(maxlen=5)
        fixed_source = _SOURCE_PARAM_TO_WHISPER.get(source_language)

        try:
            while not stop_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.2)
                except queue.Empty:
                    if capture_error:
                        raise capture_error[0]
                    continue

                if chunk is None:
                    if capture_error:
                        raise capture_error[0]
                    break

                is_speech = vad.is_speech(chunk)

                if not speaking:
                    pre_roll.append(chunk)
                    if is_speech:
                        speaking = True
                        utterance_counter += 1
                        current_utterance_id = f"local-{utterance_counter}"
                        speech_chunks = list(pre_roll)
                        speech_samples = sum(len(c) for c in speech_chunks)
                        silence_count = 0
                        last_partial_time = time.monotonic()
                        last_partial_text = ""
                    continue

                speech_chunks.append(chunk)
                speech_samples += len(chunk)
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1

                now = time.monotonic()
                should_finalize = (
                    silence_count >= SILENCE_TAIL_CHUNKS
                    or speech_samples >= MAX_UTTERANCE_SECONDS_SAMPLES()
                )

                if should_finalize:
                    if speech_samples >= MIN_UTTERANCE_SAMPLES:
                        audio_segment = np.concatenate(speech_chunks)
                        detected_lang, translated = self._process_segment(
                            model,
                            audio_segment,
                            fixed_source,
                            get_target_language(),
                            language_history,
                            is_final=True,
                        )
                        if translated:
                            target_code = get_target_language()
                            source_preview = translated if target_code == detected_lang else ""
                            publish_caption(
                                source_preview,
                                translated,
                                detected_lang,
                                caption_id=current_utterance_id,
                                is_partial=False,
                            )
                    speaking = False
                    speech_chunks = []
                    speech_samples = 0
                    silence_count = 0
                    pre_roll.clear()
                    vad.reset()
                elif (
                    speech_samples >= int(1.1 * SAMPLE_RATE)
                    and (now - last_partial_time) >= PARTIAL_UPDATE_INTERVAL_SEC
                    and audio_queue.qsize() < 8
                ):
                    audio_segment = np.concatenate(speech_chunks)
                    detected_lang, translated = self._process_segment(
                        model,
                        audio_segment,
                        fixed_source,
                        get_target_language(),
                        language_history,
                        is_final=False,
                    )
                    last_partial_time = time.monotonic()
                    if translated and translated != last_partial_text:
                        last_partial_text = translated
                        target_code = get_target_language()
                        source_preview = translated if target_code == detected_lang else ""
                        publish_caption(
                            source_preview,
                            translated,
                            detected_lang,
                            caption_id=current_utterance_id,
                            is_partial=True,
                        )
        finally:
            capture_thread.join(timeout=1.5)

    def _process_segment(
        self,
        model,
        audio: np.ndarray,
        fixed_source: str | None,
        target_language: str,
        language_history: deque[str],
        is_final: bool,
    ) -> tuple[str, str]:
        lang_hint = fixed_source
        if lang_hint is None and not is_final and language_history:
            lang_hint = language_history[-1]

        task = "transcribe" if (lang_hint is not None and target_language == lang_hint) else "translate"
        segments, info = model.transcribe(
            audio,
            language=lang_hint,
            task=task,
            beam_size=2 if is_final else 1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.2,
        )

        if fixed_source is not None:
            lang = fixed_source
        elif lang_hint is not None:
            lang = lang_hint
        else:
            all_probs = getattr(info, "all_language_probs", None)
            if all_probs:
                lang = _pick_movie_language(all_probs, language_history)
            elif getattr(info, "language", None) in ALLOWED_AUTO_LANGUAGES:
                lang = info.language
            else:
                lang = _pick_movie_language(None, language_history)
            if is_final and lang in ALLOWED_AUTO_LANGUAGES:
                language_history.append(lang)

        parts: list[str] = []
        for seg in segments:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            if _is_hallucination(seg_text, getattr(seg, "no_speech_prob", 0.0)):
                continue
            parts.append(seg_text)

        return lang, " ".join(parts).strip()


def MAX_UTTERANCE_SECONDS_SAMPLES() -> int:
    return MAX_UTTERANCE_SAMPLES
