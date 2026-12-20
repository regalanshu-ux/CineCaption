import asyncio
import inspect
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_FRAMES = 1600  # 100 ms frames for low-latency streaming
AUDIO_QUEUE_MAXSIZE = 12
PARTIAL_TRANSLATE_INTERVAL_SEC = 0.28
TRANSLATION_CACHE_SIZE = 2048
MAX_RECONNECT_DELAY_SEC = 4.0

AUTO_TRANSCRIBE_LANGUAGES = "ru-RU,nl-NL,it-IT,de-DE,es-ES"
TRANSCRIBE_LANGUAGES = AUTO_TRANSCRIBE_LANGUAGES

_TRANSCRIBE_TO_TRANSLATE_CODES = {
    "ru-RU": "ru",
    "nl-NL": "nl",
    "it-IT": "it",
    "de-DE": "de",
    "de-CH": "de",
    "es-ES": "es",
    "es-US": "es",
    "es-MX": "es",
    "fr-FR": "fr",
    "fr-CA": "fr",
    "en-US": "en",
    "en-GB": "en",
    "en-AU": "en",
    "en-IN": "en",
}

_NON_RETRYABLE_ERROR_MARKERS = (
    "no audio output device",
    "accessdenied",
    "unrecognizedclient",
    "invalidclienttokenid",
    "signaturedoesnotmatch",
    "expiredtoken",
    "badrequest",
    "validationexception",
    "unable to locate credentials",
    "missing credentials",
    "no aws credentials",
    "aws_access_key_id",
    "smithyidentityerror",
    "credentials are not configured",
)


def _audio_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert captured float audio frames into little-endian 16-bit mono PCM."""
    if audio.ndim == 2:
        if audio.shape[1] == 1:
            mono = audio[:, 0]
        else:
            mono = np.mean(audio, axis=1, dtype=np.float32)
    else:
        mono = audio.astype(np.float32, copy=False)

    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _is_non_retryable_error(error: Exception) -> bool:
    name = type(error).__name__.lower()
    message = str(error).lower()
    combined = f"{name} {message}"
    return any(marker in combined for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _resolve_credentials_resolver():
    """Return a fast async AWS credentials resolver supporting env vars and local profiles."""
    from smithy_aws_core.aio.identity import AsyncEnvironmentCredentialsResolver

    has_env_creds = bool(
        os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")
    )
    if has_env_creds:
        return AsyncEnvironmentCredentialsResolver()

    try:
        import botocore.session
        from smithy_aws_core.aio.identity import AsyncIdentityResolver
        from smithy_aws_core.identity import AWSCredentialsIdentity

        session = botocore.session.get_session()
        if session.get_credentials() is not None:

            class _BotocoreCredentialsResolver(AsyncIdentityResolver):
                async def get_identity(self, *, properties):
                    creds = session.get_credentials()
                    if creds is None:
                        raise RuntimeError("No AWS credentials were found.")
                    frozen = creds.get_frozen_credentials()
                    return AWSCredentialsIdentity(
                        access_key_id=frozen.access_key,
                        secret_access_key=frozen.secret_key,
                        session_token=frozen.token,
                    )

            return _BotocoreCredentialsResolver()
    except Exception:
        logger.debug("Falling back to environment AWS credentials resolver", exc_info=True)

    raise RuntimeError(
        "AWS credentials are not configured. Set AWS_ACCESS_KEY_ID and "
        "AWS_SECRET_ACCESS_KEY in D:\\Projects\\CineContext\\.env, Windows "
        "environment variables, or ~/.aws/credentials."
    )


def _extract_source_code(result, fallback_code):
    """Resolve Translate language code from a Transcribe result."""
    if getattr(result, "language_code", None):
        code = _TRANSCRIBE_TO_TRANSLATE_CODES.get(result.language_code)
        if code:
            return code

    language_id = getattr(result, "language_identification", None)
    if language_id:
        top = max(
            language_id,
            key=lambda item: getattr(item, "score", 0.0) or 0.0,
        )
        top_code = getattr(top, "language_code", None)
        if top_code:
            code = _TRANSCRIBE_TO_TRANSLATE_CODES.get(top_code)
            if code:
                return code

    return fallback_code


class AwsSpeechTranslator:
    def __init__(self, source_language="auto"):
        self._region = (
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        self._source_language = source_language or "auto"
        self._thread_local = threading.local()
        self._cache_lock = threading.Lock()
        self._translation_cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()

    def _get_translate_client(self):
        client = getattr(self._thread_local, "translate_client", None)
        if client is None:
            import boto3
            from botocore.config import Config

            config = Config(
                region_name=self._region,
                max_pool_connections=8,
                connect_timeout=3,
                read_timeout=5,
                retries={"max_attempts": 2, "mode": "standard"},
            )
            client = boto3.client("translate", region_name=self._region, config=config)
            self._thread_local.translate_client = client
        return client

    def run(
        self,
        stop_event,
        publish_caption,
        get_target_language,
        source_language=None,
        on_state=None,
    ):
        active_source = source_language or self._source_language or "auto"
        asyncio.run(
            self._run_with_reconnect(
                stop_event,
                publish_caption,
                get_target_language,
                active_source,
                on_state,
            )
        )

    async def _run_with_reconnect(
        self,
        stop_event,
        publish_caption,
        get_target_language,
        source_language,
        on_state,
    ):
        retry_delay = 0.5
        while not stop_event.is_set():
            try:
                await self._run_stream(
                    stop_event,
                    publish_caption,
                    get_target_language,
                    source_language,
                    on_state,
                )
                return
            except Exception as error:
                if stop_event.is_set():
                    return
                if _is_non_retryable_error(error):
                    raise
                logger.warning(
                    "Transcribe stream interrupted (%s); reconnecting in %.1fs",
                    error,
                    retry_delay,
                )
                if on_state is not None:
                    on_state("reconnecting")
                slept = 0.0
                while slept < retry_delay and not stop_event.is_set():
                    step = min(0.15, retry_delay - slept)
                    await asyncio.sleep(step)
                    slept += step
                retry_delay = min(retry_delay * 2.0, MAX_RECONNECT_DELAY_SEC)

    async def _run_stream(
        self,
        stop_event,
        publish_caption,
        get_target_language,
        source_language,
        on_state,
    ):
        from aws_sdk_transcribe_streaming.aio.client import (
            AsyncTranscribeStreamingClient,
        )
        from aws_sdk_transcribe_streaming.aio.config import (
            AsyncTranscribeStreamingConfig,
        )
        from aws_sdk_transcribe_streaming.models import (
            AudioEvent,
            AudioStreamAudioEvent,
            TranscriptEvent,
        )
        from smithy_http.aio.crt import AWSCRTHTTPClient

        endpoint_uri = f"https://transcribestreaming.{self._region}.amazonaws.com"
        config = await AsyncTranscribeStreamingConfig.resolve(
            endpoint_uri=endpoint_uri,
            region=self._region,
            aws_credentials_identity_resolver=_resolve_credentials_resolver(),
            transport=AWSCRTHTTPClient(),
        )

        supports_rich_publish = self._supports_rich_publish(publish_caption)
        loop = asyncio.get_running_loop()
        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=AUDIO_QUEUE_MAXSIZE
        )
        final_queue: asyncio.Queue[tuple[str, str, str] | None] = asyncio.Queue()
        work_event = asyncio.Event()
        partial_lock = threading.Lock()
        latest_partial: dict[str, object] = {"value": None}
        finalized_ids: set[str] = set()

        fixed_source_code = (
            None
            if source_language == "auto"
            else _TRANSCRIBE_TO_TRANSLATE_CODES.get(source_language)
        )
        last_detected_source_code = fixed_source_code

        stream_kwargs = {
            "media_sample_rate_hertz": SAMPLE_RATE,
            "media_encoding": "pcm",
            "enable_partial_results_stabilization": True,
            "partial_results_stability": "high",
        }
        if source_language == "auto":
            stream_kwargs["identify_language"] = True
            stream_kwargs["language_options"] = AUTO_TRANSCRIBE_LANGUAGES
        else:
            stream_kwargs["language_code"] = source_language

        capture_error: list[Exception] = []
        capture_stop = threading.Event()

        def enqueue_audio_chunk(chunk: bytes | None):
            if audio_queue.full():
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                audio_queue.put_nowait(chunk)
            except asyncio.QueueFull:
                pass

        def schedule_audio_chunk(chunk: bytes | None):
            if loop.is_closed():
                return
            try:
                loop.call_soon_threadsafe(enqueue_audio_chunk, chunk)
            except RuntimeError:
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
                logger.info("Streaming PC audio to AWS from %s", speaker.name)
                with loopback.recorder(
                    samplerate=SAMPLE_RATE,
                    blocksize=CHUNK_FRAMES,
                ) as recorder:
                    while not stop_event.is_set() and not capture_stop.is_set():
                        audio = recorder.record(numframes=CHUNK_FRAMES)
                        if stop_event.is_set() or capture_stop.is_set():
                            break
                        pcm_audio = _audio_to_pcm16(audio)
                        schedule_audio_chunk(pcm_audio)
            except Exception as error:
                capture_error.append(error)
            finally:
                schedule_audio_chunk(None)

        capture_thread = threading.Thread(
            target=capture_audio_loop,
            name="caption-audio-capture",
            daemon=True,
        )

        async with AsyncTranscribeStreamingClient(config=config) as client:
            stream = await asyncio.wait_for(
                client.start_stream_transcription(**stream_kwargs),
                timeout=10.0,
            )
            _, output_stream = await asyncio.wait_for(
                stream.await_output(),
                timeout=10.0,
            )
            if stop_event.is_set():
                return
            if on_state is not None:
                on_state("listening")

            capture_thread.start()
            executor = ThreadPoolExecutor(
                max_workers=3,
                thread_name_prefix="caption-translate",
            )

            async def send_audio():
                while True:
                    if stop_event.is_set() and audio_queue.empty():
                        break
                    try:
                        pcm_audio = await asyncio.wait_for(
                            audio_queue.get(),
                            timeout=0.2,
                        )
                    except TimeoutError:
                        if stop_event.is_set() or capture_error:
                            break
                        continue
                    if pcm_audio is None:
                        break
                    await stream.input_stream.send(
                        AudioStreamAudioEvent(
                            value=AudioEvent(audio_chunk=pcm_audio)
                        )
                    )
                if capture_error:
                    raise capture_error[0]
                await stream.input_stream.close()

            async def receive_transcripts():
                nonlocal last_detected_source_code
                fallback_counter = 0
                try:
                    async for event in output_stream:
                        if not isinstance(event.value, TranscriptEvent):
                            continue
                        transcript = event.value.transcript
                        if not transcript or not transcript.results:
                            continue
                        for result in transcript.results:
                            if not result.alternatives:
                                continue
                            source_text = result.alternatives[0].transcript.strip()
                            if not source_text:
                                continue

                            source_code = _extract_source_code(
                                result, last_detected_source_code
                            )
                            if not source_code:
                                continue
                            last_detected_source_code = source_code

                            result_id = getattr(result, "result_id", None)
                            if not result_id:
                                fallback_counter += 1
                                result_id = f"utt-{fallback_counter}"

                            if result.is_partial:
                                if not supports_rich_publish:
                                    continue
                                with partial_lock:
                                    latest_partial["value"] = (
                                        result_id,
                                        source_text,
                                        source_code,
                                    )
                                work_event.set()
                            else:
                                finalized_ids.add(result_id)
                                if len(finalized_ids) > 512:
                                    finalized_ids.clear()
                                    finalized_ids.add(result_id)
                                with partial_lock:
                                    cur = latest_partial["value"]
                                    if cur and cur[0] == result_id:
                                        latest_partial["value"] = None
                                await final_queue.put((result_id, source_text, source_code))
                                work_event.set()
                finally:
                    await final_queue.put(None)
                    work_event.set()

            def emit_caption(source_text, translated, source_code, caption_id, is_partial):
                if supports_rich_publish:
                    publish_caption(
                        source_text,
                        translated,
                        source_code,
                        caption_id=caption_id,
                        is_partial=is_partial,
                    )
                elif not is_partial:
                    publish_caption(source_text, translated, source_code)

            async def translate_item(source_text, source_code, target_code):
                if source_code == target_code:
                    return source_text
                return await loop.run_in_executor(
                    executor,
                    self._translate_text,
                    source_text,
                    source_code,
                    target_code,
                )

            async def process_translations():
                last_partial_key: tuple[str, str, str] | None = None
                last_partial_time = 0.0
                pending_timer = None
                stream_ended = False

                def schedule_partial_wakeup(delay: float):
                    nonlocal pending_timer
                    if pending_timer is not None and not pending_timer.cancelled():
                        return

                    def wake():
                        nonlocal pending_timer
                        pending_timer = None
                        work_event.set()

                    pending_timer = loop.call_later(max(0.01, delay), wake)

                try:
                    while not stream_ended or not final_queue.empty():
                        await work_event.wait()
                        work_event.clear()

                        # Always drain finalized utterances first so final subtitles are never delayed.
                        while not final_queue.empty():
                            item = final_queue.get_nowait()
                            if item is None:
                                stream_ended = True
                                continue
                            result_id, source_text, source_code = item
                            target_code = get_target_language()
                            translated = await translate_item(
                                source_text, source_code, target_code
                            )
                            emit_caption(
                                source_text,
                                translated,
                                source_code,
                                result_id,
                                False,
                            )

                        if stream_ended or stop_event.is_set():
                            continue

                        with partial_lock:
                            partial_item = latest_partial["value"]
                        if not partial_item:
                            continue

                        result_id, source_text, source_code = partial_item
                        if result_id in finalized_ids:
                            continue

                        target_code = get_target_language()
                        partial_key = (result_id, source_text, target_code)
                        if partial_key == last_partial_key:
                            continue

                        now = time.monotonic()
                        elapsed = now - last_partial_time
                        needs_api = source_code != target_code
                        if needs_api and elapsed < PARTIAL_TRANSLATE_INTERVAL_SEC:
                            schedule_partial_wakeup(
                                PARTIAL_TRANSLATE_INTERVAL_SEC - elapsed
                            )
                            continue

                        translated = await translate_item(
                            source_text, source_code, target_code
                        )
                        last_partial_key = partial_key
                        last_partial_time = time.monotonic()

                        # Drop late partial if this utterance already finalized while translating.
                        if result_id in finalized_ids:
                            continue
                        emit_caption(
                            source_text,
                            translated,
                            source_code,
                            result_id,
                            True,
                        )
                finally:
                    if pending_timer is not None and not pending_timer.cancelled():
                        pending_timer.cancel()

            send_task = asyncio.create_task(send_audio())
            receive_task = asyncio.create_task(receive_transcripts())
            translate_task = asyncio.create_task(process_translations())
            try:
                while not stop_event.is_set():
                    if receive_task.done():
                        await receive_task
                        raise RuntimeError(
                            "Amazon Transcribe ended the audio stream unexpectedly."
                        )
                    if send_task.done():
                        await send_task
                        raise RuntimeError(
                            "Audio capture ended before it was stopped."
                        )
                    if translate_task.done():
                        await translate_task
                    await asyncio.sleep(0.1)

                capture_stop.set()
                try:
                    await asyncio.wait_for(
                        asyncio.gather(send_task, receive_task, translate_task),
                        timeout=2.0,
                    )
                except TimeoutError:
                    pass
            finally:
                capture_stop.set()
                for task in (send_task, receive_task, translate_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(
                    send_task,
                    receive_task,
                    translate_task,
                    return_exceptions=True,
                )
                capture_thread.join(timeout=1.5)
                executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _supports_rich_publish(publish_caption) -> bool:
        try:
            params = inspect.signature(publish_caption).parameters
        except (TypeError, ValueError):
            return False
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return True
        return "caption_id" in params and "is_partial" in params

    def _translate_text(self, text, source_language, target_language):
        if source_language == target_language:
            return text

        cache_key = (source_language, target_language, text)
        with self._cache_lock:
            cached = self._translation_cache.get(cache_key)
            if cached is not None:
                self._translation_cache.move_to_end(cache_key)
                return cached

        client = self._get_translate_client()
        response = client.translate_text(
            Text=text,
            SourceLanguageCode=source_language,
            TargetLanguageCode=target_language,
        )
        translated = response["TranslatedText"]

        with self._cache_lock:
            self._translation_cache[cache_key] = translated
            self._translation_cache.move_to_end(cache_key)
            if len(self._translation_cache) > TRANSLATION_CACHE_SIZE:
                self._translation_cache.popitem(last=False)

        return translated
