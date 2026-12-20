# CineCaption

CineCaption listens to your Windows PC's default speaker output and displays real-time translated subtitles in an always-on-top desktop overlay, a web dashboard, or the built-in **CineCaption Movie Player** (`http://127.0.0.1:8765/player/`).

Automatic language detection supports **Russian, Dutch, Italian, German, and Spanish** (or you can lock a specific movie audio language for faster recognition and higher accuracy), and captions default to **English**.

### Two Speech Engines (Automatic)
- **Local Offline Engine (Default when no AWS keys are set)**: Uses `faster-whisper` (`base` model cached in `models/`, or set `CINECAPTION_LOCAL_MODEL=small` for higher accuracy) completely free on your laptop CPU/GPU — no AWS account or API keys needed. First start downloads the ~140 MB model once.
- **AWS Cloud Engine (Optional)**: Automatically used if AWS credentials (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` or `~/.aws/credentials`) are configured, using Amazon Transcribe Streaming and Amazon Translate.

## Requirements

- Windows 10/11
- Python 3.12 or newer
- Internet access for the first-time local Whisper model download (or for AWS streaming if using AWS keys)

## Run

Configure AWS credentials in environment variables (or `~/.aws/credentials`), install dependencies, and start the overlay:

```powershell
$env:AWS_ACCESS_KEY_ID = "<your-access-key-id>"
$env:AWS_SECRET_ACCESS_KEY = "<your-secret-access-key>"
$env:AWS_REGION = "us-east-1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python manage.py run_overlay
```

For temporary credentials, also set `$env:AWS_SESSION_TOKEN`. `AWS_REGION` defaults to `us-east-1`.

If launching from the desktop shortcut (`CineCaption.pyw`), set AWS credentials in Windows User Environment Variables, `~/.aws/credentials`, or a local `.env` file in the project root (ignored by git).

The overlay launches bottom-center above other windows. Click **Start** when your movie begins in any external player, or click **Open Movie** to launch the built-in **CineCaption Movie Player** (`http://127.0.0.1:8765/player/`) where you can open or drag-and-drop a video file directly and watch with translated subtitles pinned beneath the video when windowed and overlaid on the lower-center of the video (VLC-style) in fullscreen. Clicking **Download .SRT** analyzes the full video track, detects the spoken language, aligns cues to actual vocal spans and pauses, downloads a complete translated `.srt` subtitle file, and automatically syncs those subtitles to playback (stopping live translation). You can also click **Load .SRT** to sync an existing `.srt` file directly, and control playback with **-10s**, **Play/Pause**, **+10s**, **Stereo** mode (`Stereo`, `Mono`, `Left`, `Right`, `Reverse Stereo`), or keyboard shortcuts (`Space`/`K`, `←`/`J`, `→`/`L`, `↑`/`↓`, `M`, `S`, `F`, `0`–`9`). Optionally pick the movie's **Audio** language (or leave **Auto-detect (RU/NL/IT/DE/ES)**), resize or drag the overlay anywhere on screen, toggle **Orig** to inspect original-language dialogue, or adjust font size with **A-** / **A+**. Closing the overlay stops audio capture and the local Django server.

To use the browser dashboard or built-in movie player directly, run `python manage.py runserver 127.0.0.1:8765` and open <http://127.0.0.1:8765/> or <http://127.0.0.1:8765/player/>. The server is bound to localhost; do not expose it to your network.

## Deploying Movie Player + `.SRT` Generator to Render

A [render.yaml](render.yaml) blueprint is included for hosting `/player/` and full-video **Download .SRT** on Render:

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn cinecaption.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 300`
- **Environment Variables**:
  - `DJANGO_SECRET_KEY`: any random secret string
  - `DEBUG`: `False`
  - `CINECAPTION_LOCAL_MODEL`: `base` (or `tiny` if testing on a low-RAM instance; a 2 GB+ plan is recommended for full movies)

Note: Render's `RENDER` and `RENDER_EXTERNAL_HOSTNAME` variables are detected automatically for `ALLOWED_HOSTS` and `CSRF_TRUSTED_ORIGINS`. Live PC speaker capture (`Start`) only runs locally on Windows; on Render, use **Open Movie** → **Download .SRT** / **Load .SRT**.

## Android Offline App (`android/`)

A standalone Kotlin + Media3 ExoPlayer + `whisper.cpp` Android app lives in [android/](android/) so you can watch movies and generate translated English subtitles **100% offline on your smartphone**:

- **Downloadable APK via GitHub Actions**: Pushing to `main` runs [.github/workflows/build-apk.yml](.github/workflows/build-apk.yml), compiles `whisper.cpp` (`v1.7.4`) for `arm64-v8a` and `armeabi-v7a`, and attaches `CineCaption-offline.apk` under **Actions → Build Android APK → Artifacts**.
- **How it works on your phone**: Pick a video file with **Open Movie** → **Generate English Subtitles (Offline)** to watch with VLC-style subtitles, or tap **Create .SRT Only** to convert any video directly into a downloadable `<movie>.en.srt` English subtitle file without playing it. Downloads `ggml-base.bin` (~142 MB) or `ggml-tiny.bin` (~75 MB) once to phone storage, detects Russian, Dutch, Italian, German, or Spanish audio, and includes `-10s`/`+10s`, `Sync -0.5s`/`+0.5s`, **Stereo Mode** (`Stereo`, `Mono`, `Left`, `Right`, `Reverse Stereo`), **Load .SRT**, and **Save .SRT**.

## Notes

- English is the default subtitle language; Russian, Dutch, Italian, German, Spanish, and French are also selectable.
- Selecting the exact movie audio language instead of **Auto-detect** eliminates initial language-identification delay and improves accuracy for short lines.
- The default audio output device is captured using Windows audio loopback (WASAPI). Make sure the movie is playing through that device.
- Audio is sent to the configured AWS region. Recognition and translation quality vary with dialogue clarity, background music, and overlapping speakers.
