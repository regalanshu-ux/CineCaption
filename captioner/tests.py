import importlib.machinery
import importlib.util
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase

from captioner.local_speech import (
    ALLOWED_AUTO_LANGUAGES,
    _is_hallucination,
    _pick_movie_language,
    _to_mono_float32,
)
from captioner.management.commands.run_overlay import _QuietThreadedWSGIServer
from captioner.overlay import _find_app_browser
from captioner.services import (
    CAPTION_LANGUAGES,
    SOURCE_LANGUAGES,
    CaptionService,
    has_aws_credentials,
)
from captioner.srt_generator import (
    SRT_TIME_SHIFT_SECONDS,
    SrtJobManager,
    _decode_video_audio,
    apply_time_shift,
    cues_to_srt,
    format_srt_timestamp,
    split_segment_into_cues,
)
from captioner.speech import (
    AUTO_TRANSCRIBE_LANGUAGES,
    AwsSpeechTranslator,
    _audio_to_pcm16,
    _extract_source_code,
    _is_non_retryable_error,
    _resolve_credentials_resolver,
)


def _load_launcher_module():
    launcher_path = Path(__file__).resolve().parent.parent / "CineCaption.pyw"
    loader = importlib.machinery.SourceFileLoader("cinecaption_launcher", str(launcher_path))
    spec = importlib.util.spec_from_loader("cinecaption_launcher", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class CaptionApiTests(TestCase):
    def setUp(self):
        self.client = Client(enforce_csrf_checks=True)
        self.client.get("/")
        self.csrf_token = self.client.cookies["csrftoken"].value

    def test_start_requires_csrf_token(self):
        response = self.client.post("/api/start/")
        self.assertEqual(response.status_code, 403)

    @patch("captioner.views.caption_service.get_status")
    @patch("captioner.views.caption_service.start")
    def test_start_accepts_local_dashboard_request(self, start, get_status):
        get_status.return_value = {"state": "starting"}

        response = self.client.post(
            "/api/start/",
            data="{}",
            content_type="application/json",
            HTTP_X_CSRFTOKEN=self.csrf_token,
        )

        self.assertEqual(response.status_code, 200)
        start.assert_called_once_with()

    def test_language_endpoint_rejects_unknown_language(self):
        response = self.client.post(
            "/api/language/",
            data=json.dumps({"language": "xx"}),
            content_type="application/json",
            HTTP_X_CSRFTOKEN=self.csrf_token,
        )

        self.assertEqual(response.status_code, 400)

    def test_source_language_endpoint_accepts_supported_and_rejects_unknown(self):
        for code in ("auto", "ru-RU", "nl-NL", "it-IT", "de-DE", "es-ES"):
            self.assertIn(code, SOURCE_LANGUAGES)
            response = self.client.post(
                "/api/source-language/",
                data=json.dumps({"source_language": code}),
                content_type="application/json",
                HTTP_X_CSRFTOKEN=self.csrf_token,
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["source_language"], code)

        bad_response = self.client.post(
            "/api/source-language/",
            data=json.dumps({"source_language": "zz-ZZ"}),
            content_type="application/json",
            HTTP_X_CSRFTOKEN=self.csrf_token,
        )
        self.assertEqual(bad_response.status_code, 400)

    def test_status_endpoint_rejects_invalid_long_poll_params(self):
        response = self.client.get("/api/status/?since=abc")
        self.assertEqual(response.status_code, 400)

        response = self.client.get("/api/status/?since=1&wait=nope")
        self.assertEqual(response.status_code, 400)

    def test_stream_endpoint_emits_initial_sse_payload(self):
        response = self.client.get("/api/stream/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/event-stream")
        first_chunk = next(response.streaming_content).decode("utf-8")
        self.assertTrue(first_chunk.startswith("data: "))
        payload = json.loads(first_chunk.removeprefix("data: ").strip())
        self.assertIn("state", payload)
        self.assertIn("captions", payload)
        self.assertIn("source_language", payload)

    def test_dashboard_and_player_pages_render(self):
        dashboard = self.client.get("/")
        self.assertEqual(dashboard.status_code, 200)
        self.assertContains(dashboard, 'href="/player/"')

        player = self.client.get("/player/")
        self.assertEqual(player.status_code, 200)
        self.assertContains(player, 'id="movie-video"')
        self.assertContains(player, 'id="subtitle-dock"')
        self.assertContains(player, 'id="download-srt"')
        self.assertContains(player, 'id="load-srt-btn"')
        self.assertContains(player, 'id="srt-file-input"')
        self.assertContains(player, 'id="seek-back-btn"')
        self.assertContains(player, 'id="play-pause-btn"')
        self.assertContains(player, 'id="seek-fwd-btn"')
        self.assertContains(player, 'id="stereo-mode"')
        for mode in ("stereo", "mono", "left", "right", "reverse"):
            self.assertContains(player, f'value="{mode}"')
        self.assertIn("csrftoken", player.cookies)


class CaptionServiceTests(TestCase):
    def test_partial_caption_updates_in_place_and_finalizes(self):
        service = CaptionService()
        service._publish_caption(
            "Hallo", "Hello", "de", caption_id="res-1", is_partial=True
        )
        service._publish_caption(
            "Hallo Welt", "Hello world", "de", caption_id="res-1", is_partial=False
        )

        status = service.get_status()
        self.assertEqual(len(status["captions"]), 1)
        caption = status["captions"][0]
        self.assertEqual(caption["id"], "res-1")
        self.assertEqual(caption["translated"], "Hello world")
        self.assertFalse(caption["is_partial"])
        self.assertEqual(caption["source_language"], "German")

    def test_consecutive_identical_final_captions_are_deduplicated(self):
        service = CaptionService()
        service._publish_caption("Gracias", "Thank you", "es", caption_id="r1", is_partial=False)
        service._publish_caption("Gracias", "Thank you", "es", caption_id="r2", is_partial=False)

        self.assertEqual(len(service.get_status()["captions"]), 1)

    def test_wait_for_status_wakes_immediately_on_caption(self):
        service = CaptionService()
        initial_version = service.get_status()["version"]

        def publish_soon():
            time.sleep(0.05)
            service._publish_caption("Ciao", "Hi", "it", caption_id="r1", is_partial=False)

        thread = threading.Thread(target=publish_soon)
        thread.start()
        started = time.monotonic()
        updated = service.wait_for_status(since_version=initial_version, timeout=5.0)
        elapsed = time.monotonic() - started
        thread.join()

        self.assertLess(elapsed, 1.0)
        self.assertGreater(updated["version"], initial_version)
        self.assertEqual(updated["captions"][0]["translated"], "Hi")

    def test_target_languages_include_english_and_requested_languages(self):
        for code in ("en", "ru", "nl", "it", "de", "es"):
            self.assertIn(code, CAPTION_LANGUAGES)

    def test_render_env_disables_live_speaker_capture_cleanly(self):
        service = CaptionService()
        with patch.dict(os.environ, {"RENDER": "true"}, clear=False):
            self.assertFalse(service.get_status()["live_capture_supported"])
            with self.assertRaises(RuntimeError):
                service.start()

    def test_settings_accepts_render_hostname_from_env(self):
        import importlib
        import cinecaption.settings as settings_mod

        with patch.dict(
            os.environ,
            {
                "DJANGO_SECRET_KEY": "prod-secret-for-test",
                "DEBUG": "False",
                "RENDER_EXTERNAL_HOSTNAME": "cinecaption.onrender.com",
            },
            clear=False,
        ):
            importlib.reload(settings_mod)
            self.assertEqual(settings_mod.SECRET_KEY, "prod-secret-for-test")
            self.assertFalse(settings_mod.DEBUG)
            self.assertIn("cinecaption.onrender.com", settings_mod.ALLOWED_HOSTS)
            self.assertIn("https://cinecaption.onrender.com", settings_mod.CSRF_TRUSTED_ORIGINS)

        importlib.reload(settings_mod)


class SpeechPipelineTests(TestCase):
    def test_auto_transcribe_languages_match_requested_five(self):
        codes = AUTO_TRANSCRIBE_LANGUAGES.split(",")
        self.assertEqual(codes, ["ru-RU", "nl-NL", "it-IT", "de-DE", "es-ES"])

    def test_audio_to_pcm16_handles_stereo_and_clipping(self):
        stereo = np.array([[0.5, 0.5], [2.0, 2.0], [-2.0, -2.0]], dtype=np.float32)
        pcm = _audio_to_pcm16(stereo)
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(samples.tolist(), [16383, 32767, -32767])

    def test_extract_source_code_supports_language_id_and_fallback(self):
        r1 = SimpleNamespace(language_code="de-DE", language_identification=None)
        self.assertEqual(_extract_source_code(r1, None), "de")

        r2 = SimpleNamespace(
            language_code=None,
            language_identification=[
                SimpleNamespace(language_code="fr-FR", score=0.2),
                SimpleNamespace(language_code="es-ES", score=0.9),
            ],
        )
        self.assertEqual(_extract_source_code(r2, None), "es")

        r3 = SimpleNamespace(language_code=None, language_identification=None)
        self.assertEqual(_extract_source_code(r3, "ru"), "ru")

    def test_missing_aws_credentials_fail_fast_without_retrying(self):
        class FakeSession:
            def get_credentials(self):
                return None

        with patch.dict(os.environ, {}, clear=True):
            with patch("botocore.session.get_session", return_value=FakeSession()):
                with self.assertRaises(RuntimeError) as ctx:
                    _resolve_credentials_resolver()
                self.assertIn("AWS credentials", str(ctx.exception))
                self.assertTrue(_is_non_retryable_error(ctx.exception))

    def test_translate_text_skips_same_language_and_caches_results(self):
        translator = AwsSpeechTranslator()
        fake_client = MagicMock()
        fake_client.translate_text.return_value = {"TranslatedText": "Thank you"}

        with patch.object(translator, "_get_translate_client", return_value=fake_client):
            self.assertEqual(translator._translate_text("Hello", "en", "en"), "Hello")
            fake_client.translate_text.assert_not_called()

            first = translator._translate_text("Danke", "de", "en")
            second = translator._translate_text("Danke", "de", "en")

        self.assertEqual(first, "Thank you")
        self.assertEqual(second, "Thank you")
        fake_client.translate_text.assert_called_once_with(
            Text="Danke",
            SourceLanguageCode="de",
            TargetLanguageCode="en",
        )


class LauncherTests(TestCase):
    def test_load_dotenv_sets_missing_env_vars_without_overwriting(self):
        launcher = _load_launcher_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                '# comment\nAWS_REGION="eu-central-1"\nTEST_EXISTING_VAR=new\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_EXISTING_VAR": "keep"}, clear=False):
                os.environ.pop("AWS_REGION", None)
                launcher._load_dotenv(env_file)
                self.assertEqual(os.environ.get("AWS_REGION"), "eu-central-1")
                self.assertEqual(os.environ.get("TEST_EXISTING_VAR"), "keep")

    def test_quiet_server_is_threaded_and_daemonized(self):
        self.assertTrue(_QuietThreadedWSGIServer.daemon_threads)
        self.assertTrue(_QuietThreadedWSGIServer.allow_reuse_address)

    def test_find_app_browser_returns_existing_file_or_none(self):
        found = _find_app_browser()
        if found is not None:
            self.assertTrue(Path(found).is_file())


class LocalSpeechTests(TestCase):
    def test_auto_engine_uses_local_when_no_aws_credentials(self):
        class FakeSession:
            def get_credentials(self):
                return None

        with patch.dict(os.environ, {}, clear=True):
            with patch("botocore.session.get_session", return_value=FakeSession()):
                self.assertFalse(has_aws_credentials())
                service = CaptionService()
                self.assertEqual(service.get_status()["active_engine"], "local")

    def test_pick_movie_language_restricts_to_five_movie_languages(self):
        from collections import deque

        probs = [("en", 0.7), ("uk", 0.65), ("ru", 0.55), ("de", 0.1)]
        picked = _pick_movie_language(probs, deque())
        self.assertEqual(picked, "ru")
        self.assertEqual(ALLOWED_AUTO_LANGUAGES, ("ru", "nl", "it", "de", "es"))

    def test_hallucination_filter_blocks_silence_artifacts(self):
        self.assertTrue(_is_hallucination("Thank you for watching.", 0.1))
        self.assertTrue(_is_hallucination("[Music]", 0.1))
        self.assertTrue(_is_hallucination("You", 0.85))
        self.assertFalse(_is_hallucination("Where are we going?", 0.1))

    def test_to_mono_float32_averages_and_clips(self):
        stereo = np.array([[0.5, -0.5], [2.0, 2.0]], dtype=np.float32)
        mono = _to_mono_float32(stereo)
        self.assertEqual(mono.dtype, np.float32)
        self.assertTrue(np.allclose(mono, [0.0, 1.0]))


class SrtGenerationTests(TestCase):
    def setUp(self):
        self.client = Client(enforce_csrf_checks=True)
        self.client.get("/player/")
        self.csrf_token = self.client.cookies["csrftoken"].value

    def test_format_srt_timestamp_and_serialization(self):
        self.assertEqual(format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(62.5), "00:01:02,500")
        srt = cues_to_srt([{"start": 1.25, "end": 3.5, "text": "Hello there."}])
        self.assertEqual(srt, "1\n00:00:01,250 --> 00:00:03,500\nHello there.\n")

    def test_split_segment_into_cues_splits_on_vocal_pause(self):
        words = [
            SimpleNamespace(word=" Wait", start=1.0, end=1.4),
            SimpleNamespace(word=" here.", start=1.45, end=1.8),
            SimpleNamespace(word=" I", start=2.6, end=2.8),
            SimpleNamespace(word=" am", start=2.85, end=3.0),
            SimpleNamespace(word=" back.", start=3.05, end=3.4),
        ]
        segment = SimpleNamespace(
            start=1.0,
            end=3.4,
            text="Wait here. I am back.",
            no_speech_prob=0.05,
            words=words,
        )
        cues = split_segment_into_cues(segment)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0], {"start": 1.0, "end": 1.8, "text": "Wait here."})
        self.assertEqual(cues[1], {"start": 2.6, "end": 3.4, "text": "I am back."})

    def test_srt_job_manager_detects_language_and_produces_srt(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(b"fake-video")
            tmp_path = tmp.name

        fake_model = MagicMock()
        fake_segment = SimpleNamespace(
            start=10.5,
            end=12.2,
            text="Good evening.",
            no_speech_prob=0.05,
            words=[
                SimpleNamespace(word=" Good", start=10.5, end=11.0),
                SimpleNamespace(word=" evening.", start=11.05, end=12.2),
            ],
        )
        fake_model.transcribe.return_value = ([fake_segment], SimpleNamespace(language="de"))

        manager = SrtJobManager(model_name="base")
        with (
            patch("captioner.srt_generator._decode_video_audio", return_value=np.zeros(48000, dtype=np.float32)),
            patch("captioner.srt_generator.LocalSpeechTranslator._load_model", return_value=fake_model),
            patch("captioner.srt_generator.detect_video_language", return_value="de"),
        ):
            job = manager.start_job(tmp_path, "movie.mp4", source_language="auto", target_language="en")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                current = manager.get_job(job["job_id"])
                if current["state"] in ("done", "error"):
                    break
                time.sleep(0.05)

        self.assertEqual(current["state"], "done")
        self.assertEqual(current["detected_language"], "German")
        self.assertEqual(current["cue_count"], 1)
        filename, content = manager.get_srt_download(job["job_id"])
        self.assertEqual(filename, "movie.en.srt")
        self.assertEqual(SRT_TIME_SHIFT_SECONDS, -5.0)
        self.assertIn("00:00:05,500 --> 00:00:07,200\nGood evening.", content)
        self.assertFalse(os.path.exists(tmp_path))

    def test_apply_time_shift_moves_cues_earlier_and_clamps_start(self):
        cues = [
            {"start": 1.0, "end": 3.0, "text": "Drop me"},
            {"start": 4.0, "end": 7.0, "text": "Clamp me"},
            {"start": 12.5, "end": 15.0, "text": "Shift me"},
        ]
        shifted = apply_time_shift(cues, -5.0)
        self.assertEqual(len(shifted), 2)
        self.assertEqual(shifted[0], {"start": 0.0, "end": 2.0, "text": "Clamp me"})
        self.assertEqual(shifted[1], {"start": 7.5, "end": 10.0, "text": "Shift me"})

    def test_srt_endpoints_validate_and_serve_job(self):
        missing = self.client.post(
            "/api/srt/start/",
            data={},
            HTTP_X_CSRFTOKEN=self.csrf_token,
        )
        self.assertEqual(missing.status_code, 400)

        self.assertEqual(self.client.get("/api/srt/status/missing/").status_code, 404)
        self.assertEqual(self.client.get("/api/srt/download/missing/").status_code, 404)

        fake_video = SimpleUploadedFile("clip.mp4", b"video-bytes", content_type="video/mp4")
        with patch(
            "captioner.views.srt_job_manager.start_job",
            return_value={"job_id": "job123", "state": "decoding", "progress": 5},
        ) as start_job:
            resp = self.client.post(
                "/api/srt/start/",
                data={"video": fake_video, "source_language": "auto", "target_language": "en"},
                HTTP_X_CSRFTOKEN=self.csrf_token,
            )
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(resp.json()["job_id"], "job123")
            staged_path = start_job.call_args.kwargs["video_path"]
            if os.path.exists(staged_path):
                os.remove(staged_path)

        with patch(
            "captioner.views.srt_job_manager.get_srt_download",
            return_value=("clip.en.srt", "1\n00:00:00,000 --> 00:00:01,000\nHi\n"),
        ):
            dl = self.client.get("/api/srt/download/job123/")
            self.assertEqual(dl.status_code, 200)
            self.assertIn('filename="clip.en.srt"', dl["Content-Disposition"])
            self.assertIn("00:00:00,000 --> 00:00:01,000", dl.content.decode("utf-8"))

    def test_decode_video_audio_extracts_16khz_mono_float32_from_mp4(self):
        import av

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            mp4_path = tmp.name

        try:
            with av.open(mp4_path, "w") as container:
                stream = container.add_stream("aac", rate=16000)
                frame = av.AudioFrame.from_ndarray(
                    np.zeros((1, 1024), dtype=np.float32),
                    format="fltp",
                    layout="mono",
                )
                frame.sample_rate = 16000
                for _ in range(8):
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                for pkt in stream.encode(None):
                    container.mux(pkt)

            audio = _decode_video_audio(mp4_path)
            self.assertEqual(audio.dtype, np.float32)
            self.assertGreater(len(audio), 4000)
        finally:
            if os.path.exists(mp4_path):
                os.remove(mp4_path)
