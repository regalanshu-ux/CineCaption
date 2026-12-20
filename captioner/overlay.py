import http.client
import json
import os
import shutil
import subprocess
import threading
import time
import tkinter as tk
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.cookiejar import CookieJar
from pathlib import Path

from .services import CAPTION_LANGUAGES, SOURCE_LANGUAGES


def _find_app_browser():
    """Return path to Edge or Chrome for launching the standalone player window."""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


class Overlay:
    def __init__(self, base_url, service=None):
        self.base_url = base_url.rstrip("/")
        self._service = service
        parsed = urllib.parse.urlparse(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)

        self._opener_lock = threading.Lock()
        self._cookie_jar = CookieJar()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._cookie_jar)
        )
        self._csrf_token = ""
        if self._service is None:
            with self._opener.open(self.base_url + "/", timeout=5):
                pass
            self._csrf_token = next(
                (
                    cookie.value
                    for cookie in self._cookie_jar
                    if cookie.name == "csrftoken"
                ),
                "",
            )

        self.root = tk.Tk()
        self.root.title("CineCaption")
        icon_path = Path(__file__).resolve().parent.parent / "cinecaption.ico"
        if icon_path.is_file():
            try:
                self.root.iconbitmap(default=str(icon_path))
            except tk.TclError:
                pass
        self._font_size = 18
        self._show_original = False
        self._last_captions = []
        self._closed = False
        self._poll_conn = None
        self._poll_conn_lock = threading.Lock()
        self._drag_origin = None

        width = 860
        height = 175
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(20, (screen_w - width) // 2)
        pos_y = max(20, screen_h - height - 72)
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")
        self.root.minsize(460, 120)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.90)
        self.root.configure(bg="#0b1120")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.status_var = tk.StringVar(value="Ready")
        self.previous_var = tk.StringVar(value="")
        self.caption_var = tk.StringVar(
            value="Start playback capture when your movie begins."
        )
        self.source_var = tk.StringVar(value=SOURCE_LANGUAGES["auto"])
        self.language_var = tk.StringVar(value=CAPTION_LANGUAGES["en"])

        toolbar = tk.Frame(self.root, bg="#111827")
        toolbar.pack(fill="x", padx=8, pady=(6, 2))

        title_label = tk.Label(
            toolbar,
            text="CineCaption",
            fg="#93c5fd",
            bg="#111827",
            font=("Segoe UI", 10, "bold"),
            cursor="fleur",
        )
        title_label.pack(side="left", padx=(4, 8))
        self._bind_drag(title_label)

        self.start_button = tk.Button(
            toolbar,
            text="Start",
            command=lambda: self.request("/api/start/"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=10,
        )
        self.start_button.pack(side="left", padx=(0, 4))

        self.stop_button = tk.Button(
            toolbar,
            text="Stop",
            command=lambda: self.request("/api/stop/"),
            bg="#374151",
            fg="white",
            activebackground="#4b5563",
            activeforeground="white",
            relief="flat",
            padx=10,
        )
        self.stop_button.pack(side="left", padx=(0, 6))

        self.open_movie_button = tk.Button(
            toolbar,
            text="Open Movie",
            command=self.open_movie_player,
            bg="#0f766e",
            fg="white",
            activebackground="#115e59",
            activeforeground="white",
            relief="flat",
            padx=10,
        )
        self.open_movie_button.pack(side="left", padx=(0, 8))

        tk.Button(
            toolbar,
            text="A+",
            command=lambda: self._adjust_font(2),
            bg="#1f2937",
            fg="#e5e7eb",
            activebackground="#374151",
            activeforeground="white",
            relief="flat",
            padx=6,
        ).pack(side="right", padx=(4, 2))

        tk.Button(
            toolbar,
            text="A-",
            command=lambda: self._adjust_font(-2),
            bg="#1f2937",
            fg="#e5e7eb",
            activebackground="#374151",
            activeforeground="white",
            relief="flat",
            padx=6,
        ).pack(side="right", padx=2)

        self.orig_button = tk.Button(
            toolbar,
            text="Orig",
            command=self._toggle_original,
            bg="#1f2937",
            fg="#9ca3af",
            activebackground="#374151",
            activeforeground="white",
            relief="flat",
            padx=7,
        )
        self.orig_button.pack(side="right", padx=(4, 4))

        self.language_menu = tk.OptionMenu(
            toolbar,
            self.language_var,
            *CAPTION_LANGUAGES.values(),
            command=self.change_language,
        )
        self._style_option_menu(self.language_menu)
        self.language_menu.pack(side="right", padx=(2, 4))

        tk.Label(
            toolbar,
            text="Sub:",
            fg="#9ca3af",
            bg="#111827",
            font=("Segoe UI", 9),
        ).pack(side="right")

        self.source_menu = tk.OptionMenu(
            toolbar,
            self.source_var,
            *SOURCE_LANGUAGES.values(),
            command=self.change_source_language,
        )
        self._style_option_menu(self.source_menu)
        self.source_menu.pack(side="right", padx=(2, 6))

        tk.Label(
            toolbar,
            text="Audio:",
            fg="#9ca3af",
            bg="#111827",
            font=("Segoe UI", 9),
        ).pack(side="right")

        subtitle_frame = tk.Frame(self.root, bg="#0b1120", cursor="fleur")
        subtitle_frame.pack(fill="both", expand=True, padx=14, pady=(2, 2))
        self._bind_drag(subtitle_frame)

        self.previous_label = tk.Label(
            subtitle_frame,
            textvariable=self.previous_var,
            fg="#9ca3af",
            bg="#0b1120",
            font=("Segoe UI", 11),
            wraplength=width - 36,
            justify="center",
            cursor="fleur",
        )
        self.previous_label.pack(fill="x", pady=(2, 0))
        self._bind_drag(self.previous_label)

        self.caption_label = tk.Label(
            subtitle_frame,
            textvariable=self.caption_var,
            fg="#f9fafb",
            bg="#0b1120",
            font=("Segoe UI", self._font_size, "bold"),
            wraplength=width - 36,
            justify="center",
            cursor="fleur",
        )
        self.caption_label.pack(fill="both", expand=True)
        self._bind_drag(self.caption_label)

        self.status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            fg="#9ca3af",
            bg="#0b1120",
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.status_label.pack(fill="x", padx=12, pady=(0, 6))

        self.root.bind("<Configure>", self._on_resize)
        self._listener_thread = threading.Thread(
            target=self._listen_loop,
            name="overlay-status-listener",
            daemon=True,
        )
        self._listener_thread.start()

    @staticmethod
    def _style_option_menu(menu):
        menu.configure(
            bg="#374151",
            fg="white",
            activebackground="#4b5563",
            activeforeground="white",
            highlightthickness=0,
            relief="flat",
            font=("Segoe UI", 9),
        )

    def _bind_drag(self, widget):
        widget.bind("<ButtonPress-1>", self._start_drag)
        widget.bind("<B1-Motion>", self._on_drag)

    def _start_drag(self, event):
        self._drag_origin = (event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y())

    def _on_drag(self, event):
        if self._drag_origin is None:
            return
        start_x, start_y, win_x, win_y = self._drag_origin
        dx = event.x_root - start_x
        dy = event.y_root - start_y
        self.root.geometry(f"+{win_x + dx}+{win_y + dy}")

    def _on_resize(self, event):
        if event.widget is self.root:
            wrap = max(240, event.width - 36)
            self.caption_label.configure(wraplength=wrap)
            self.previous_label.configure(wraplength=wrap)

    def _adjust_font(self, delta):
        self._font_size = max(12, min(32, self._font_size + delta))
        self.caption_label.configure(font=("Segoe UI", self._font_size, "bold"))

    def _toggle_original(self):
        self._show_original = not self._show_original
        if self._show_original:
            self.orig_button.configure(bg="#2563eb", fg="white")
        else:
            self.orig_button.configure(bg="#1f2937", fg="#9ca3af")
        self._render_captions(self._last_captions)

    def open_movie_player(self):
        player_url = f"{self.base_url}/player/"
        browser = _find_app_browser()
        try:
            if browser:
                popen_kwargs = {}
                if os.name == "nt":
                    popen_kwargs["creationflags"] = subprocess.DETACHED_PROCESS
                subprocess.Popen([browser, f"--app={player_url}"], **popen_kwargs)
            else:
                webbrowser.open(player_url)
            # Minimize the floating overlay while using the integrated player window.
            self.root.iconify()
        except Exception as error:
            self.status_var.set(f"Could not open player: {error}")

    def run(self):
        self.root.mainloop()

    def request(self, path, body=None):
        if self._service is not None:
            def run_direct():
                try:
                    if path == "/api/start/":
                        self._service.start()
                    elif path == "/api/stop/":
                        self._service.stop()
                    elif path == "/api/language/" and isinstance(body, dict):
                        self._service.set_target_language(body.get("language"))
                    elif path == "/api/source-language/" and isinstance(body, dict):
                        self._service.set_source_language(body.get("source_language"))
                except Exception as error:
                    self._schedule(lambda e=error: self.status_var.set(str(e)))

            threading.Thread(target=run_direct, daemon=True).start()
            return

        def send():
            try:
                payload = b"{}" if body is None else json.dumps(body).encode("utf-8")
                request = urllib.request.Request(
                    self.base_url + path,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-CSRFToken": self._csrf_token,
                        "Connection": "close",
                    },
                    method="POST",
                )
                with self._opener_lock:
                    with self._opener.open(request, timeout=5) as response:
                        response.read()
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if not self._closed:
                    self._schedule(
                        lambda e=error: self.status_var.set(f"Local server error: {e}")
                    )

        threading.Thread(target=send, daemon=True).start()

    def change_language(self, language):
        language_code = next(
            code for code, name in CAPTION_LANGUAGES.items() if name == language
        )
        self.request("/api/language/", {"language": language_code})

    def change_source_language(self, language):
        language_code = next(
            code for code, name in SOURCE_LANGUAGES.items() if name == language
        )
        self.request("/api/source-language/", {"source_language": language_code})

    def _get_poll_connection(self):
        with self._poll_conn_lock:
            if self._poll_conn is None:
                self._poll_conn = http.client.HTTPConnection(
                    self._host,
                    self._port,
                    timeout=20,
                )
            return self._poll_conn

    def _reset_poll_connection(self):
        with self._poll_conn_lock:
            conn = self._poll_conn
            self._poll_conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _listen_loop(self):
        last_version = None
        if self._service is not None:
            while not self._closed:
                try:
                    status = self._service.wait_for_status(
                        since_version=last_version,
                        timeout=0.5,
                    )
                    if self._closed:
                        break
                    version = status.get("version")
                    if version != last_version:
                        last_version = version
                        self._schedule(lambda s=status: self.update_status(s))
                except Exception:
                    if self._closed:
                        break
                    time.sleep(0.25)
            return

        while not self._closed:
            try:
                path = (
                    "/api/status/"
                    if last_version is None
                    else f"/api/status/?since={last_version}&wait=15"
                )
                conn = self._get_poll_connection()
                conn.request("GET", path, headers={"Connection": "close"})
                response = conn.getresponse()
                raw = response.read()
                self._reset_poll_connection()
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                status = json.loads(raw.decode("utf-8"))
                last_version = status.get("version")
                self._schedule(lambda s=status: self.update_status(s))
            except Exception:
                self._reset_poll_connection()
                if self._closed:
                    break
                self._schedule(
                    lambda: self.status_var.set("Connecting to local caption service…")
                )
                time.sleep(0.5)

    def update_status(self, status):
        state = status["state"]
        error = status.get("error")
        source_name = status.get("source_language_name", SOURCE_LANGUAGES["auto"])
        target_name = status.get("target_language_name", CAPTION_LANGUAGES["en"])
        engine = status.get("active_engine", "local")
        engine_label = "Local" if engine == "local" else "AWS"

        if state == "error":
            self.status_var.set(error or "Error")
        elif state == "loading":
            self.status_var.set("Loading local speech model (first run downloads ~140 MB)…")
        elif state in ("listening", "reconnecting", "starting"):
            self.status_var.set(f"{state.capitalize()} ({engine_label}) · {source_name} → {target_name}")
        else:
            self.status_var.set(state.capitalize())

        is_active = state in ("starting", "loading", "listening", "reconnecting")
        self.start_button.configure(state="disabled" if is_active else "normal")
        self.stop_button.configure(state="normal" if is_active else "disabled")

        self.language_var.set(CAPTION_LANGUAGES[status["target_language"]])
        if status.get("source_language") in SOURCE_LANGUAGES:
            self.source_var.set(SOURCE_LANGUAGES[status["source_language"]])

        captions = status.get("captions", [])
        self._last_captions = captions
        self._render_captions(captions)

    def _render_captions(self, captions):
        if not captions:
            return
        latest = captions[-1]
        self.caption_var.set(latest["translated"])
        self.caption_label.configure(
            fg="#dbeafe" if latest.get("is_partial") else "#f9fafb"
        )

        if self._show_original and latest.get("source"):
            lang = latest.get("source_language", "")
            prefix = f"[{lang}] " if lang else ""
            self.previous_var.set(f"{prefix}{latest['source']}")
        elif len(captions) >= 2 and not captions[-2].get("is_partial"):
            self.previous_var.set(captions[-2]["translated"])
        else:
            self.previous_var.set("")

    def _schedule(self, callback):
        if not self._closed:
            try:
                self.root.after(0, callback)
            except tk.TclError:
                pass

    def close(self):
        self._closed = True
        self._reset_poll_connection()
        if self._service is not None:
            self._service.stop()
        else:
            self.request("/api/stop/")
        self.root.destroy()


def run_overlay(base_url, service=None):
    Overlay(base_url, service=service).run()
