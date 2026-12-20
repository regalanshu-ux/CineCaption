import logging
import os
import threading
from collections import deque

logger = logging.getLogger(__name__)

CAPTION_LANGUAGES = {
    "en": "English",
    "ru": "Russian",
    "nl": "Dutch",
    "it": "Italian",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
}

SOURCE_LANGUAGES = {
    "auto": "Auto-detect (RU/NL/IT/DE/ES)",
    "ru-RU": "Russian",
    "nl-NL": "Dutch",
    "it-IT": "Italian",
    "de-DE": "German",
    "es-ES": "Spanish",
    "es-US": "Spanish (US)",
    "fr-FR": "French",
    "en-US": "English",
}

ENGINE_MODES = {
    "auto": "Auto (Local / AWS)",
    "local": "Local Offline",
    "aws": "AWS Cloud",
}

_SOURCE_LANGUAGE_CODES = {
    "en": "English",
    "ru": "Russian",
    "nl": "Dutch",
    "it": "Italian",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
}

_ACTIVE_STATES = frozenset({"starting", "loading", "listening", "reconnecting"})


def has_aws_credentials() -> bool:
    """Return True if AWS credentials are available via env vars or local AWS config."""
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return True
    try:
        import botocore.session

        return botocore.session.get_session().get_credentials() is not None
    except Exception:
        return False


class CaptionService:
    def __init__(self):
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = None
        self._worker = None
        self._state = "stopped"
        self._error = ""
        self._target_language = "en"
        self._source_language = "auto"
        self._engine_mode = "auto"
        self._captions = deque(maxlen=8)
        self._version = 0
        self._session_counter = 0
        self._restart_requested = False

    def _bump_version_locked(self):
        self._version += 1
        self._condition.notify_all()

    def _resolve_engine_kind_locked(self) -> str:
        if self._engine_mode in ("local", "aws"):
            return self._engine_mode
        return "aws" if has_aws_credentials() else "local"

    def _snapshot_locked(self):
        return {
            "state": self._state,
            "error": self._error,
            "target_language": self._target_language,
            "target_language_name": CAPTION_LANGUAGES[self._target_language],
            "source_language": self._source_language,
            "source_language_name": SOURCE_LANGUAGES[self._source_language],
            "engine_mode": self._engine_mode,
            "active_engine": self._resolve_engine_kind_locked(),
            "live_capture_supported": not bool(os.environ.get("RENDER")),
            "region": os.environ.get(
                "AWS_REGION",
                os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
            ),
            "captions": list(self._captions),
            "version": self._version,
        }

    def get_status(self):
        with self._lock:
            return self._snapshot_locked()

    def wait_for_status(self, since_version=None, timeout=15.0):
        with self._lock:
            if since_version is not None and self._version == since_version:
                self._condition.wait(timeout=max(0.0, float(timeout)))
            return self._snapshot_locked()

    def set_target_language(self, language):
        if not isinstance(language, str) or language not in CAPTION_LANGUAGES:
            raise ValueError("Choose one of the available caption languages.")
        with self._lock:
            if self._target_language != language:
                self._target_language = language
                self._bump_version_locked()

    def set_source_language(self, language):
        if not isinstance(language, str) or language not in SOURCE_LANGUAGES:
            raise ValueError("Choose one of the available audio source languages.")
        with self._lock:
            if self._source_language == language:
                return
            self._source_language = language
            if (
                self._worker
                and self._worker.is_alive()
                and self._state in _ACTIVE_STATES
                and self._stop_event is not None
            ):
                # Restart active stream so speech engine switches language settings immediately.
                self._restart_requested = True
                self._state = "starting"
                self._stop_event.set()
            self._bump_version_locked()

    def set_engine_mode(self, mode):
        if not isinstance(mode, str) or mode not in ENGINE_MODES:
            raise ValueError("Choose one of the available speech engine modes.")
        with self._lock:
            if self._engine_mode == mode:
                return
            self._engine_mode = mode
            if (
                self._worker
                and self._worker.is_alive()
                and self._state in _ACTIVE_STATES
                and self._stop_event is not None
            ):
                self._restart_requested = True
                self._state = "starting"
                self._stop_event.set()
            self._bump_version_locked()

    def start(self):
        if os.environ.get("RENDER"):
            raise RuntimeError(
                "Live system-audio capture requires running CineCaption locally on your PC. "
                "On Render, open a movie and use Download .SRT or Load .SRT."
            )
        worker_to_join = None
        with self._lock:
            if self._worker and self._worker.is_alive():
                if self._state != "stopping":
                    return
                worker_to_join = self._worker

        if worker_to_join is not None:
            worker_to_join.join(timeout=2.0)

        with self._lock:
            if self._worker and self._worker.is_alive():
                if self._state == "stopping":
                    raise RuntimeError(
                        "Caption stream is still stopping; try again in a moment."
                    )
                return
            self._error = ""
            self._state = "starting"
            self._restart_requested = False
            self._session_counter += 1
            session_id = self._session_counter
            self._stop_event = threading.Event()
            self._worker = threading.Thread(
                target=self._run_loop,
                args=(session_id, self._stop_event),
                name="caption-audio-worker",
                daemon=True,
            )
            self._worker.start()
            self._bump_version_locked()

    def stop(self):
        with self._lock:
            self._restart_requested = False
            if self._stop_event:
                self._stop_event.set()
            if self._state not in ("stopped", "error"):
                self._state = "stopping"
                self._bump_version_locked()

    def _run_loop(self, session_id, initial_stop_event):
        stop_event = initial_stop_event

        while True:
            with self._lock:
                if session_id != self._session_counter:
                    return
                source_language = self._source_language
                engine_kind = self._resolve_engine_kind_locked()

            if engine_kind == "aws":
                from .speech import AwsSpeechTranslator

                engine = AwsSpeechTranslator()
            else:
                from .local_speech import LocalSpeechTranslator

                engine = LocalSpeechTranslator()

            try:
                engine.run(
                    stop_event,
                    self._publish_caption,
                    self._get_target_language,
                    source_language=source_language,
                    on_state=lambda state: self._set_worker_state(session_id, state),
                )
            except Exception as error:
                logger.exception("Audio captioning stopped because of an error")
                with self._lock:
                    if session_id == self._session_counter:
                        self._restart_requested = False
                        self._error = str(error)
                        self._state = "error"
                        self._bump_version_locked()
                return

            with self._lock:
                if session_id != self._session_counter:
                    return
                if self._restart_requested:
                    self._restart_requested = False
                    self._error = ""
                    self._state = "starting"
                    stop_event = threading.Event()
                    self._stop_event = stop_event
                    self._bump_version_locked()
                    continue
                self._state = "stopped"
                self._bump_version_locked()
                return

    def _set_worker_state(self, session_id, state):
        with self._lock:
            if session_id != self._session_counter:
                return
            if self._state == "stopping" or self._restart_requested:
                return
            if self._state != state:
                self._state = state
                self._bump_version_locked()

    def _get_target_language(self):
        with self._lock:
            return self._target_language

    def _publish_caption(
        self,
        source_text,
        translated_text,
        source_language,
        caption_id=None,
        is_partial=False,
    ):
        source_name = _SOURCE_LANGUAGE_CODES.get(source_language, source_language)
        entry = {
            "id": caption_id,
            "source": source_text,
            "translated": translated_text,
            "source_language": source_name,
            "source_code": source_language,
            "is_partial": bool(is_partial),
        }

        with self._lock:
            if caption_id is not None:
                for idx in range(len(self._captions) - 1, -1, -1):
                    existing = self._captions[idx]
                    if existing.get("id") == caption_id:
                        if existing == entry:
                            return
                        self._captions[idx] = entry
                        self._bump_version_locked()
                        return

            if not is_partial and self._captions:
                last = self._captions[-1]
                if (
                    not last.get("is_partial")
                    and last.get("source") == source_text
                    and last.get("translated") == translated_text
                ):
                    return

            self._captions.append(entry)
            self._bump_version_locked()


caption_service = CaptionService()
