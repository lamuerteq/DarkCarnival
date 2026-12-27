# Dark Carnival Studio

A Windows desktop tracker for the Dota 2 Mystery Shuffle mini-game. Studio 2.0 supports English and Russian game UI. The launcher is in Russian.

[Инструкция на русском](README.ru.md)

![Dark Carnival Studio tracker](docs/studio.png)

## Quick start

Run `DarkCarnival-Studio-500.exe` from [Releases](https://github.com/lamuerteq/DarkCarnival/releases) when available, or build it below. To run from source, use Python 3.10 or later, run `install.bat` and open `DarkCarnival.bat`.

The default highlights 500-value bags and one heart. The other modes show just bags or just the heart. In the two bag modes, numbers 1–3 rank unopened bags with confidence of at least 60%. Click **Запустить трекер** and return to Dota 2 in windowed or borderless mode. The secondary grid and mouse lock are off by default. F8 releases the mouse and toggles pause. Automatic focus pauses resume on the first fresh game frame.

Mid-swap positions are estimates. The tracker commits swaps at the end of each wave. A question mark indicates low confidence. Missing video frames, camera motion and occlusion can lead to incorrect predictions or missing markers. No heart marker appears if no heart is detected or its crate has already been opened.

Launcher preferences use `%APPDATA%\DarkCarnival\studio.json`. The console interface remains available via `python -m darkcarnival.main` and uses its own `config.json`.

On upgrade, the secondary grid is turned off. Re-enable it in Visual settings. The overlay is shown without activating its window and falls back to the grid if it fails. Bindings for F5–F10, Insert and modifier combinations are editable; F8 remains the emergency mouse release. The upper-right panel displays reveal samples, wave progress and processing FPS. After a short gap between waves, picks stay hidden until all waves are confirmed.

The gear opens settings inside the main window. Use the arrows or `Alt+←` / `Alt+→` to navigate between sections, and `Ctrl+S` to save.

Studio checks GitHub for a newer stable release at startup. The packaged EXE downloads updates in the background, checks SHA-256, and replaces itself when you exit. Open **Настройки → Обновления** to change either preference or restart to apply a ready update. The executable must be in a writable folder. Upgrading from 2.0.0 requires one manual download.

![Studio visual settings](docs/studio-settings.png)

<details><summary>In-game overlay demo</summary>

![ESP overlay on a recorded round](docs/esp_demo.gif)

</details>

## Review

Local incident recording is on by default. Turn **Запись ошибок** off before starting to disable it. During an active mini-game the tracker buffers up to eight seconds of the game field without audio. Visible overlays may appear in the crop. Suspected errors save an AVI plus frame metadata under `%APPDATA%\DarkCarnival\replays`. New clips stop once existing videos occupy 512 MiB.

To inspect a clip separately, run `DarkCarnival-Studio-500.exe review "video.mp4"`. Click **Анализировать видео** to process a full recording from the start. Use space to pause and the arrow keys to step. Annotations are local and tied to the video path and version.

## Verification

```powershell
python -m unittest discover -s tests -v
python run_darkcarnival.py --self-test
python -m pip install pyinstaller
python -m PyInstaller --noconfirm DarkCarnival-Studio-500.spec
```

To check one annotated recording, run `python -m darkcarnival.analyzer "video.mp4" --gt "annotations.json" --out out`.

Uses screen pixels only. No game memory reading, injection or automatic clicks. Unofficial software, use at your own risk. MIT license.
