<div align="center">

# DARK CARNIVAL

**See the boxes. Pick the right one.**

Screen-vision tracker and ESP overlay for Dota 2's box mini-game.

[English](README.md) | [Русский](README.ru.md)

![Release](https://img.shields.io/github/v/release/lamuerteq/DarkCarnival?style=flat-square&label=release&color=00ffff&labelColor=0a0a14)
![License](https://img.shields.io/github/license/lamuerteq/DarkCarnival?style=flat-square&label=license&color=ff00ff&labelColor=0a0a14)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-00ffff?style=flat-square&labelColor=0a0a14)
![Tests](https://img.shields.io/github/actions/workflow/status/lamuerteq/DarkCarnival/release.yml?style=flat-square&label=tests&color=00ffff&labelColor=0a0a14)
![Python](https://img.shields.io/badge/python-3.10%2B-ff00ff?style=flat-square&labelColor=0a0a14)

</div>

## Demo

<div align="center">

![Dark Carnival ESP overlay demo](docs/esp_demo.gif)

*ESP overlay preview on a recorded box mini-game: the tracker decoded all 7 shuffle waves and marked the top-3 picks — the heart and two 500-gold bags.*

</div>

## Why Dark Carnival

- **Remembers what's easy to miss** — captures the reveal, watches 7 shuffle waves and shows the top-3 boxes: the heart and two 500-gold bags.
- **Two ways to see the answer** — a compact **Window** grid 4×6 or a transparent **ESP overlay** drawn right on the boxes (or both). Supports **Russian and English** Dota 2 UI.
- **Safe by design** — reads **screen pixels only**: no memory reading, no DLL injection, no auto-clicks, no key sending.
- **Keeps waiting on its own** — ignores other mini-games and random screens; after a game it automatically waits for the next one.

<div align="center">

[**⬇ Download latest release**](https://github.com/lamuerteq/DarkCarnival/releases/latest) · [**Quick Start**](#quick-start) · [**Modes**](#modes) · [**FAQ**](#faq)

</div>

## Why Dark Carnival

| | Feature | What it means for you |
|---|---|---|
| 🛡️ | **No memory reading** | Only screen pixels are captured. Nothing is read from Dota 2 memory; nothing is injected into the game. |
| 📦 | **Single .exe** | One self-contained `DarkCarnival.exe` for Windows x64. Python, OpenCV, Tk and capture backends are already inside — no installs. |
| 🔄 | **Auto-update check** | On every launch it silently checks GitHub Releases for a newer version and shows a notice with a link if one exists. |
| 🪟 | **Window / ESP modes** | Choose a separate 4×6 grid window, an in-game ESP overlay, or both — switch anytime with menu `3`. |

## Modes

### ESP overlay
Markers are drawn directly on the boxes: heart `♥` and `500` gold pills with confidence percentages, numbered top-3 badges, `?` for low confidence, opened boxes crossed out. The overlay follows the camera and hides when no boxes are visible.

### Window mode
A separate dark 4×6 grid window next to the game: top-3 picks with percentages in the header, per-slot confidence bars, opened-box marks and a short stats line.

### Grid 4×6
![Dark Carnival 4×6 grid](docs/screenshot_grid.png)

*Grid 4×6 — confidence strength (green ≥80%, gold ≥60%, red / `?` <60%), picks and opened boxes at a glance.*

## Quick Start

1. **Download** [`DarkCarnival.exe`](https://github.com/lamuerteq/DarkCarnival/releases/latest) and run it. No Python needed.
2. In Dota 2 use **Borderless Window** or **Windowed** mode. Start the mini-game — the tracker waits for the panel and the timer, then picks up the game automatically.
3. Press menu **`1`** to start tracking (you can minimize the console). **`F8`** — release mouse / pause, **`Esc`** in the console or `Ctrl+C` — exit. After a game it keeps waiting for the next one.

**Menu:** `1` Start tracker · `2` Mouse lock on/off · `3` Display mode (Window → ESP → Both) · `0` Exit.

## System Requirements

| | Requirement |
|---|---|
| OS | Windows 10 / 11, x64 |
| Resolution | 16:9: 1280×720, 1440×810, 1920×1080 or other 16:9 (other aspect ratios are not calibrated) |
| Window mode | Dota 2 in **Borderless Window** or **Windowed**; exclusive fullscreen is not supported for ESP |
| Game UI | Russian or English Dota 2 interface |
| Python | Not required for `DarkCarnival.exe` (Python 3.10+ only for running from source) |
| Antivirus / false positives | The exe is unsigned (PyInstaller one-file build), so SmartScreen or AV may warn. Add an exclusion or report a false positive — see [SECURITY.md](SECURITY.md). |

## FAQ

<details>
<summary><b>Antivirus / SmartScreen warns about DarkCarnival.exe — is it a virus?</b></summary>

No. The exe is an unsigned PyInstaller one-file build that uses screen capture and a mouse hook for the optional mouse lock; packers like this often trigger heuristic warnings. Download only from the official [Releases](https://github.com/lamuerteq/DarkCarnival/releases) page and add an exclusion if needed.
</details>

<details>
<summary><b>I don't see the overlay / grid window.</b></summary>

Make sure Dota 2 is in Borderless Window/Windowed mode and is the focused window. Press `3` in the menu to switch display mode (Window → ESP → Both). The ESP overlay is click-through and excluded from screen capture; it appears only while the game is being tracked. Drag the grid window away from the boxes if it covers them.

*For developers: corner calibration lives in `%APPDATA%\DarkCarnival\config.json` (`corners`, `client_w`, `client_h`). New arenas are calibrated automatically when the default grid doesn't see loot.*
</details>

<details>
<summary><b>What is "calibration"? New arena — will it work?</b></summary>

The tracker uses a 4×6 grid tuned for the standard arena. Starting from v1.3.0 it can auto-calibrate a new arena/camera framing when the default grid doesn't see loot. Bursts overlapped by camera panning and continuous camera movement are still a known limitation — such slots are honestly marked with `?`.

*Manual config: `corners` in `config.json` — advanced users only.*
</details>

<details>
<summary><b>How do updates work?</b></summary>

On every launch Dark Carnival silently checks the latest GitHub Release. If a newer version exists, the console shows a yellow notice with a link. Download the new exe from Releases and replace the old one; settings are kept in `%APPDATA%\DarkCarnival\config.json`. Disable with `"check_updates": false` in config.
</details>

<details>
<summary><b>Is it safe? Does it read memory or inject into Dota?</b></summary>

No memory reading, no DLL injection, no auto-clicks, no key sending. The only input-related action is an optional lock of your own mouse during the reveal/shuffle (released with `F8`, max 30 s, watchdog-protected). Everything else is screen-pixel analysis.
</details>

<details>
<summary><b>Why does it sometimes show a "?" or miss slots?</b></summary>

Heroes, banners and effects can cover boxes; then confidence drops and the slot is marked `?` instead of guessing. Under heavy occlusion or unusual HUD zoom the tracker may make mistakes — treat `?` as "check manually".
</details>

<details>
<summary><b>After a game it stops — do I need to press 1 again?</b></summary>

No. Since v1.3.1 the tracker automatically returns to background waiting after every game and continues searching for the next one. `Esc` inside Dota does not stop it; exit with `Esc` when the console/grid is focused, `Ctrl+C`, or closing the grid window.
</details>

## Safety / Transparency

- **Screen capture only.** Dark Carnival reads pixels of the Dota 2 client area while Dota 2 is the foreground window. Alt+Tab pauses analysis and releases the mouse.
- **No memory reading, no injection, no automation.** No process memory access, no DLL injection, no auto-clicks, no synthetic key presses.
- **Mouse lock is optional and bounded.** Only your own mouse is temporarily clipped/hooked during the reveal/shuffle; `F8` releases it immediately, max 30 s, independent watchdog.
- **Runtime.** The update check sends a single anonymous request to GitHub Releases API (User-Agent `DarkCarnival/<version>`); disable it in config if you prefer.
- **Not affiliated with Valve.** Dark Carnival is an unofficial third-party tool; use it at your own risk.

## Known Limitations / Roadmap

**Known limitations**
- Waves overlapped by camera panning and continuous camera movement still need per-frame registration; missed waves are marked `?`, never silently guessed.
- With 4+ persistent obstacles over the field during shuffle, wave decoding may bail out honestly with low confidence.
- Strong HUD zoom (e.g. 0.95) is tolerated by the trigger, but the grid/wave geometry is not calibrated for it.
- The tracker may make mistakes under heavy occlusion or on untested arenas.

**Roadmap**
- Per-frame camera registration for continuously moving camera and pan-overlapped waves.
- Better handling of persistent field obstacles during shuffle.
- More languages / OCR fallback for panel and timer.
- Larger ground-truth dataset for confidence calibration.

## Contributing

Issues and pull requests are welcome — use the issue templates and describe the Dota UI language, resolution, window mode and steps to reproduce. For UI bug reports, a short recording or screenshot helps a lot. Run tests from source: `python -m unittest discover -s tests -v`.

## License

[MIT](LICENSE) © 2026 muerte. Not affiliated with or endorsed by Valve Corporation. Dota 2 is a trademark of Valve.
