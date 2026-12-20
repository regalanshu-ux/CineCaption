import os
import sys
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
_MUTEX_HANDLE = None


def _acquire_single_instance() -> bool:
    """Prevent duplicate desktop overlay instances on Windows."""
    global _MUTEX_HANDLE
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, "Local\\CineCaption_SingleInstance")
        if not handle:
            return True
        _MUTEX_HANDLE = handle
        already_exists = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
        return not already_exists
    except Exception:
        return True


def _load_dotenv(env_path: Path):
    """Load key=value pairs from a local .env file if present."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    os.chdir(BASE_DIR)
    sys.path.insert(0, str(BASE_DIR))

    if not _acquire_single_instance():
        try:
            from captioner.overlay import _find_app_browser
            import subprocess

            player_url = "http://127.0.0.1:8765/player/"
            browser = _find_app_browser()
            if browser:
                subprocess.Popen(
                    [browser, f"--app={player_url}"],
                    creationflags=subprocess.DETACHED_PROCESS,
                )
            else:
                webbrowser.open(player_url)
        except Exception:
            pass
        return

    _load_dotenv(BASE_DIR / ".env")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "cinecaption.settings")

    try:
        from django.core.management import execute_from_command_line

        execute_from_command_line([str(BASE_DIR / "manage.py"), "run_overlay"])
    except Exception as error:
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("CineCaption Error", str(error))
            root.destroy()
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
