import gc
import logging
import os
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .local_speech import (
    ALLOWED_AUTO_LANGUAGES,
    DEFAULT_LOCAL_MODEL,
    SAMPLE_RATE,
    LocalSpeechTranslator,
    _SOURCE_PARAM_TO_WHISPER,
    _is_hallucination,
    _pick_movie_language,
)
from .services import _SOURCE_LANGUAGE_CODES

logger = logging.getLogger(__name__)

_MAX_STORED_JOBS = 2 if os.environ.get("RENDER") else 6
_LANG_DETECT_SCAN_SECONDS = 600  # Inspect up to first 10 minutes for voiced dialogue
_LANG_DETECT_SAMPLE_SECONDS = 30
SRT_TIME_SHIFT_SECONDS = -5.0


def apply_time_shift(cues: list[dict], shift_seconds: float = SRT_TIME_SHIFT_SECONDS) -> list[dict]:
    """Shift subtitle cue timestamps by shift_seconds (negative = earlier)."""
    if not cues or shift_seconds == 0.0:
        return cues

    shifted: list[dict] = []
    for cue in cues:
        new_start = float(cue["start"]) + shift_seconds
        new_end = float(cue["end"]) + shift_seconds
        if new_end <= 0.0:
            continue
        new_start = max(0.0, new_start)
        new_end = max(new_start + 0.35, new_end)
        if shifted and new_start < shifted[-1]["end"]:
            new_start = shifted[-1]["end"]
            if new_end <= new_start:
                new_end = new_start + 0.35
        shifted.append({"start": new_start, "end": new_end, "text": cue["text"]})
    return shifted


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp (HH:MM:SS,mmm)."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{ms:03d}"


def cues_to_srt(cues: list[dict]) -> str:
    """Serialize subtitle cue dicts into valid SubRip (.srt) text."""
    blocks = []
    for idx, cue in enumerate(cues, start=1):
        start = format_srt_timestamp(cue["start"])
        end = format_srt_timestamp(cue["end"])
        text = cue["text"].strip()
        if not text:
            continue
        blocks.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def split_segment_into_cues(
    segment,
    max_chars: int = 84,
    max_duration: float = 6.0,
    pause_split_sec: float = 0.45,
) -> list[dict]:
    """Split a Whisper segment into crisp cues aligned to vocal start/end and pauses."""
    raw_text = (getattr(segment, "text", "") or "").strip()
    if not raw_text or _is_hallucination(raw_text, getattr(segment, "no_speech_prob", 0.0)):
        return []

    words = getattr(segment, "words", None) or []
    if not words:
        start = float(getattr(segment, "start", 0.0))
        end = max(start + 0.4, float(getattr(segment, "end", start + 0.8)))
        return [{"start": start, "end": end, "text": raw_text}]

    cues: list[dict] = []
    bucket: list = []

    def flush_bucket():
        if not bucket:
            return
        cue_text = "".join(getattr(w, "word", "") for w in bucket).strip()
        if not cue_text or _is_hallucination(cue_text, 0.0):
            bucket.clear()
            return
        cue_start = float(getattr(bucket[0], "start", segment.start))
        cue_end = max(cue_start + 0.35, float(getattr(bucket[-1], "end", segment.end)))
        cues.append({"start": cue_start, "end": cue_end, "text": cue_text})
        bucket.clear()

    for word in words:
        w_text = getattr(word, "word", "")
        if not w_text:
            continue
        if bucket:
            prev_end = float(getattr(bucket[-1], "end", 0.0))
            curr_start = float(getattr(word, "start", prev_end))
            gap = curr_start - prev_end
            projected_text = "".join(getattr(w, "word", "") for w in bucket) + w_text
            projected_dur = float(getattr(word, "end", curr_start)) - float(
                getattr(bucket[0], "start", curr_start)
            )
            prev_word_text = getattr(bucket[-1], "word", "").rstrip()
            ends_sentence = prev_word_text.endswith((".", "!", "?", "…"))

            if (
                gap >= pause_split_sec
                or len(projected_text.strip()) > max_chars
                or projected_dur > max_duration
                or (ends_sentence and len(projected_text.strip()) > 32)
            ):
                flush_bucket()
        bucket.append(word)

    flush_bucket()
    if not cues:
        start = float(getattr(segment, "start", 0.0))
        end = max(start + 0.4, float(getattr(segment, "end", start + 0.8)))
        return [{"start": start, "end": end, "text": raw_text}]
    return cues


def detect_video_language(model, audio: np.ndarray, source_language: str) -> str:
    """Detect the primary spoken movie language from voiced segments."""
    fixed = _SOURCE_PARAM_TO_WHISPER.get(source_language)
    if fixed is not None:
        return fixed

    from collections import deque
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    scan_samples = min(len(audio), _LANG_DETECT_SCAN_SECONDS * SAMPLE_RATE)
    scan_audio = audio[:scan_samples]

    try:
        speeches = get_speech_timestamps(
            scan_audio,
            VadOptions(threshold=0.45, min_speech_duration_ms=400, min_silence_duration_ms=300),
            sampling_rate=SAMPLE_RATE,
        )
    except Exception:
        speeches = []

    sample_parts: list[np.ndarray] = []
    collected = 0
    max_samples = _LANG_DETECT_SAMPLE_SECONDS * SAMPLE_RATE
    for span in speeches:
        chunk = scan_audio[span["start"] : span["end"]]
        if len(chunk) == 0:
            continue
        sample_parts.append(chunk)
        collected += len(chunk)
        if collected >= max_samples:
            break

    if sample_parts:
        speech_sample = np.concatenate(sample_parts)[:max_samples]
    else:
        speech_sample = scan_audio[:max_samples]

    if len(speech_sample) < SAMPLE_RATE:
        return "en"

    _, _, all_probs = model.detect_language(speech_sample)
    return _pick_movie_language(all_probs, deque())


def _decode_video_audio(video_path: str) -> np.ndarray:
    """Extract and resample the first audio track of a video file to 16 kHz mono float32."""
    import io
    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=SAMPLE_RATE,
    )
    raw_buffer = io.BytesIO()

    try:
        with av.open(video_path, mode="r") as container:
            if not container.streams.audio:
                raise RuntimeError("This video file does not contain an audio track.")
            audio_stream = container.streams.audio[0]
            audio_stream.thread_type = "AUTO"
            for frame in container.decode(audio_stream):
                for resampled in resampler.resample(frame):
                    raw_buffer.write(resampled.to_ndarray().tobytes())
            for resampled in resampler.resample(None):
                raw_buffer.write(resampled.to_ndarray().tobytes())
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Could not read an audio stream from this video ({exc})."
        ) from exc

    raw_bytes = raw_buffer.getvalue()
    raw_buffer.close()
    del raw_buffer
    if not raw_bytes:
        raise RuntimeError("This video file does not contain any audio samples.")

    pcm = np.frombuffer(raw_bytes, dtype=np.int16)
    audio = pcm.astype(np.float32) / 32768.0
    del raw_bytes, pcm
    gc.collect()
    return audio


class SrtJobManager:
    """Manages background full-video .srt analysis and translation jobs."""

    def __init__(self, model_name: str | None = None):
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._model_name = model_name or DEFAULT_LOCAL_MODEL

    def start_job(
        self,
        video_path: str,
        original_filename: str,
        source_language: str = "auto",
        target_language: str = "en",
    ) -> dict:
        job_id = uuid.uuid4().hex
        stem = Path(original_filename or "movie").stem or "movie"
        download_name = f"{stem}.{target_language}.srt"

        job = {
            "job_id": job_id,
            "state": "decoding",
            "progress": 5,
            "detected_language": "",
            "detected_language_code": "",
            "duration_seconds": 0.0,
            "cue_count": 0,
            "cues": [],
            "srt_content": "",
            "download_filename": download_name,
            "error": "",
        }
        with self._lock:
            self._jobs[job_id] = job
            while len(self._jobs) > _MAX_STORED_JOBS:
                _, oldest = self._jobs.popitem(last=False)
                oldest["srt_content"] = ""
                oldest["cues"] = []

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id, video_path, source_language, target_language),
            name=f"srt-job-{job_id[:8]}",
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job["job_id"],
                "state": job["state"],
                "progress": job["progress"],
                "detected_language": job["detected_language"],
                "detected_language_code": job["detected_language_code"],
                "duration_seconds": job["duration_seconds"],
                "cue_count": job["cue_count"],
                "download_filename": job["download_filename"],
                "error": job["error"],
                "cues": job["cues"] if job["state"] == "done" else [],
            }

    def get_srt_download(self, job_id: str) -> tuple[str, str] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] != "done":
                return None
            return job["download_filename"], job["srt_content"]

    def _update_job(self, job_id: str, **fields):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.update(fields)

    def _run_job(
        self,
        job_id: str,
        video_path: str,
        source_language: str,
        target_language: str,
    ):
        try:
            audio = _decode_video_audio(video_path)
        except Exception as error:
            logger.exception("Failed decoding video audio for SRT job %s", job_id)
            self._update_job(job_id, state="error", error=str(error))
            return
        finally:
            try:
                if os.path.exists(video_path):
                    os.remove(video_path)
            except OSError:
                pass

        duration = round(len(audio) / float(SAMPLE_RATE), 2)
        self._update_job(
            job_id,
            state="detecting",
            progress=12,
            duration_seconds=duration,
        )

        try:
            model = LocalSpeechTranslator._load_model(self._model_name)
            detected_code = detect_video_language(model, audio, source_language)
            detected_name = _SOURCE_LANGUAGE_CODES.get(detected_code, detected_code)
            self._update_job(
                job_id,
                state="translating",
                progress=18,
                detected_language=detected_name,
                detected_language_code=detected_code,
            )

            task = "transcribe" if target_language == detected_code else "translate"
            segments, _ = model.transcribe(
                audio,
                language=detected_code,
                task=task,
                beam_size=2,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={
                    "threshold": 0.42,
                    "min_speech_duration_ms": 250,
                    "min_silence_duration_ms": 420,
                    "speech_pad_ms": 180,
                },
                word_timestamps=True,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.2,
            )

            cues: list[dict] = []
            for segment in segments:
                new_cues = split_segment_into_cues(segment)
                for cue in new_cues:
                    if cues and cue["start"] < cues[-1]["end"]:
                        # Keep pauses/boundaries non-overlapping in SRT players.
                        cue["start"] = cues[-1]["end"]
                        if cue["end"] <= cue["start"]:
                            cue["end"] = cue["start"] + 0.35
                    cues.append(cue)

                if duration > 0:
                    pct = 18 + int(round((float(segment.end) / duration) * 80))
                    self._update_job(
                        job_id,
                        progress=min(98, max(18, pct)),
                        cue_count=len(cues),
                    )

            cues = apply_time_shift(cues, SRT_TIME_SHIFT_SECONDS)
            srt_text = cues_to_srt(cues)
            if not srt_text:
                raise RuntimeError("No spoken dialogue was detected in this video.")

            self._update_job(
                job_id,
                state="done",
                progress=100,
                cue_count=len(cues),
                cues=cues,
                srt_content=srt_text,
            )
        except Exception as error:
            logger.exception("SRT generation failed for job %s", job_id)
            self._update_job(job_id, state="error", error=str(error))
        finally:
            gc.collect()


srt_job_manager = SrtJobManager()
