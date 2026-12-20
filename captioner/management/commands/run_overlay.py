import socket
import threading
import urllib.error
import urllib.request

from django.contrib.staticfiles.handlers import StaticFilesHandler
from django.core.management.base import BaseCommand, CommandError
from django.core.servers.basehttp import ThreadedWSGIServer, WSGIRequestHandler
from django.core.wsgi import get_wsgi_application

from captioner.services import caption_service

_HOST = "127.0.0.1"
_PORT = 8765
_SERVER_URL = f"http://{_HOST}:{_PORT}"


class _QuietWSGIRequestHandler(WSGIRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy access logs in windowless desktop mode.
        return


class _QuietThreadedWSGIServer(ThreadedWSGIServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        import sys

        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def _is_server_ready():
    try:
        with urllib.request.urlopen(f"{_SERVER_URL}/api/status/", timeout=1) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class Command(BaseCommand):
    help = "Start the local Django server and always-on-top caption overlay."

    def handle(self, *args, **options):
        from captioner.overlay import run_overlay

        httpd = None
        server_thread = None

        if not _is_server_ready():
            try:
                httpd = _QuietThreadedWSGIServer(
                    (_HOST, _PORT),
                    _QuietWSGIRequestHandler,
                )
            except OSError as error:
                raise CommandError(
                    f"Could not bind {_HOST}:{_PORT} ({error}). Check whether port {_PORT} is already in use."
                ) from error

            app = StaticFilesHandler(get_wsgi_application())
            httpd.set_app(app)
            server_thread = threading.Thread(
                target=httpd.serve_forever,
                name="cinecaption-wsgi-server",
                daemon=True,
            )
            server_thread.start()

            run_overlay(_SERVER_URL, service=caption_service)
        else:
            # Attach to an already running CineCaption server without managing its lifecycle.
            run_overlay(_SERVER_URL)

        if httpd is not None:
            caption_service.stop()
            httpd.shutdown()
            httpd.server_close()
            if server_thread is not None:
                server_thread.join(timeout=2.0)
