import json
import os
import re
import tempfile
from pathlib import Path

from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from .services import CAPTION_LANGUAGES, SOURCE_LANGUAGES, caption_service
from .srt_generator import srt_job_manager

_MAX_WAIT_SECONDS = 25.0


@ensure_csrf_cookie
def dashboard(request):
    response = render(
        request,
        "captioner/index.html",
        {
            "languages": CAPTION_LANGUAGES,
            "source_languages": SOURCE_LANGUAGES,
        },
    )
    response["Cache-Control"] = "no-store"
    return response


@ensure_csrf_cookie
def player(request):
    response = render(
        request,
        "captioner/player.html",
        {
            "languages": CAPTION_LANGUAGES,
            "source_languages": SOURCE_LANGUAGES,
        },
    )
    response["Cache-Control"] = "no-store"
    return response


@require_GET
def status(request):
    since_raw = request.GET.get("since")
    if since_raw is None:
        return JsonResponse(caption_service.get_status())

    try:
        since_version = int(since_raw)
    except ValueError:
        return JsonResponse({"error": "Invalid 'since' version."}, status=400)

    wait_raw = request.GET.get("wait", "15")
    try:
        wait_seconds = min(_MAX_WAIT_SECONDS, max(0.0, float(wait_raw)))
    except ValueError:
        return JsonResponse({"error": "Invalid 'wait' timeout."}, status=400)

    return JsonResponse(
        caption_service.wait_for_status(
            since_version=since_version,
            timeout=wait_seconds,
        )
    )


@require_GET
def stream(request):
    def event_stream():
        current = caption_service.get_status()
        yield f"data: {json.dumps(current)}\n\n"
        last_version = current["version"]
        while True:
            updated = caption_service.wait_for_status(
                since_version=last_version,
                timeout=15.0,
            )
            if updated["version"] != last_version:
                last_version = updated["version"]
                yield f"data: {json.dumps(updated)}\n\n"
            else:
                yield ": keepalive\n\n"

    response = StreamingHttpResponse(
        event_stream(),
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


@require_POST
def start(request):
    try:
        caption_service.start()
    except RuntimeError as error:
        return JsonResponse({"error": str(error)}, status=409)
    return JsonResponse(caption_service.get_status())


@require_POST
def stop(request):
    caption_service.stop()
    return JsonResponse(caption_service.get_status())


def _parse_json_body(request):
    try:
        data = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, JsonResponse({"error": "Invalid JSON request body."}, status=400)
    if not isinstance(data, dict):
        return {}, None
    return data, None


@require_POST
def set_language(request):
    data, error_response = _parse_json_body(request)
    if error_response is not None:
        return error_response

    language = data.get("language")
    try:
        caption_service.set_target_language(language)
    except ValueError as error:
        return JsonResponse({"error": str(error)}, status=400)
    return JsonResponse(caption_service.get_status())


@require_POST
def set_source_language(request):
    data, error_response = _parse_json_body(request)
    if error_response is not None:
        return error_response

    language = data.get("source_language")
    try:
        caption_service.set_source_language(language)
    except ValueError as error:
        return JsonResponse({"error": str(error)}, status=400)
    return JsonResponse(caption_service.get_status())


@require_POST
def srt_start(request):
    uploaded = request.FILES.get("video")
    if uploaded is None:
        return JsonResponse({"error": "Select a video file first."}, status=400)

    source_language = request.POST.get("source_language", "auto")
    target_language = request.POST.get("target_language", "en")
    if source_language not in SOURCE_LANGUAGES:
        return JsonResponse(
            {"error": "Choose one of the available audio source languages."},
            status=400,
        )
    if target_language not in CAPTION_LANGUAGES:
        return JsonResponse(
            {"error": "Choose one of the available caption languages."},
            status=400,
        )

    suffix = Path(uploaded.name or "movie.mp4").suffix or ".mp4"
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        for chunk in uploaded.chunks():
            tmp_file.write(chunk)
        tmp_file.close()
    except Exception as error:
        tmp_file.close()
        try:
            os.remove(tmp_file.name)
        except OSError:
            pass
        return JsonResponse({"error": f"Could not stage video file: {error}"}, status=500)

    job = srt_job_manager.start_job(
        video_path=tmp_file.name,
        original_filename=uploaded.name,
        source_language=source_language,
        target_language=target_language,
    )
    return JsonResponse(job, status=202)


@require_GET
def srt_status(request, job_id):
    job = srt_job_manager.get_job(job_id)
    if job is None:
        return JsonResponse({"error": "SRT job not found."}, status=404)
    return JsonResponse(job)


@require_GET
def srt_download(request, job_id):
    result = srt_job_manager.get_srt_download(job_id)
    if result is None:
        return JsonResponse({"error": "SRT file is not ready yet."}, status=404)
    filename, content = result
    safe_name = re.sub(r'[^A-Za-z0-9._ -]+', "_", filename).strip() or "subtitles.srt"
    response = HttpResponse(content, content_type="text/plain; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    return response
