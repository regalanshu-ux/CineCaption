from django.urls import path

from . import views


urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("player/", views.player, name="player"),
    path("api/status/", views.status, name="status"),
    path("api/stream/", views.stream, name="stream"),
    path("api/start/", views.start, name="start"),
    path("api/stop/", views.stop, name="stop"),
    path("api/language/", views.set_language, name="set_language"),
    path("api/source-language/", views.set_source_language, name="set_source_language"),
    path("api/srt/start/", views.srt_start, name="srt_start"),
    path("api/srt/status/<str:job_id>/", views.srt_status, name="srt_status"),
    path("api/srt/download/<str:job_id>/", views.srt_download, name="srt_download"),
]
