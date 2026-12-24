# Dark Carnival — Dota 2 "Mystery Shuffle" crate tracker

**Dark Carnival** helps with the Dota 2 mini-game **"Игра в ящики" / Mystery Shuffle**.
It remembers where the **heart** and the **big 500-value bags** are, tracks the
shuffle and shows which **3 crates** are the best picks.

The game UI is supported in Russian and English. Hints can be shown in a 4×6
grid window and/or directly over the crates in the game (ESP overlay).

![Dark Carnival grid window](docs/screenshot_grid.png)

## Requirements

- Windows 10/11 (64-bit).
- Dota 2 in **windowed** or **borderless** mode (not exclusive fullscreen).
- Nothing else to install: a single `DarkCarnival.exe` is enough — no Python needed.

## Quick start

1. Download **`DarkCarnival.exe`** from
   [Releases](https://github.com/lamuerteq/DarkCarnival/releases/latest).
2. Run `DarkCarnival.exe` and press **`1`** — start the tracker. You can
   minimize the console.
3. Launch Dota 2 and the Mystery Shuffle mini-game. The tracker waits for the
   loot reveal and the start of the shuffle by itself.
4. Pick crates using the hints. After the game the tracker waits for the next one.
5. **F8** — release the mouse and pause (press again to resume).
**Esc** (when the console or grid window is focused) or **Ctrl+C** - exit. Pressing Esc inside Dota does not stop the tracker.
After a game the tracker keeps waiting for the next one automatically.

## Menu

| Item | Action |
|---|---|
| **1** | Start tracker (runs in background) |
| **2** | Mouse lock: on / off |
| **3** | Display: window → over Dota (ESP) → both |
| **0** | Exit |

## Display modes

- **4×6 grid window** — a separate window with all 24 crates. Drag it anywhere;
  its position is saved.
- **Over Dota (ESP)** — transparent hints drawn on the crates: **♥** (heart),
  **500** (big bag), **top-3** pick numbers and **`?`** when unsure. They follow
  the camera and hide when no crates are visible. Works in windowed or borderless
  mode only.
- **Both** — grid window and in-game hints at the same time (default).

## Confidence

Each detected item shows a confidence value and a colored bar:

- **green** — confident;
- **yellow** — medium;
- **red** or **`?`** — better double-check.

Top-3 picks are shown with percentages, e.g. `♥ #7 94%`.

## Updates

On launch the app checks GitHub for a newer version. If one is available, the
console prints a download link.

## Settings

Settings live in `%APPDATA%\DarkCarnival\config.json` and are created
automatically. You don't need to edit the file — the menu is enough. Old settings
from `%APPDATA%\DarkCarnaval` are migrated automatically. To reset everything,
delete the `%APPDATA%\DarkCarnival` folder.

## Troubleshooting

- **Game not detected / tracker won't start** — Dota 2 must be restored (not
  minimized) and focused; use windowed or borderless mode; the game language must
  be Russian or English.
- **Window or hints cover the field** — drag the grid window aside or pick ESP
  in menu item **3**.
- **No in-game hints** — make sure Dota 2 is in windowed or borderless mode, not
  exclusive fullscreen.
- **Alt+Tab** — the tracker pauses and hides itself. Come back to the game; if a
  mini-game was running, press **F8** to resume.
- **Hints disappear for a second** — normal when no crates are visible.

## Good to know

- Uses **screen pixels only**: no game memory reading, no injection, no auto-clicks.
- May make mistakes or miss loot with heavy occlusion, a new arena, a moving
  camera or non-standard scaling. Uncertain crates are marked **`?`**.
- Not official Dota 2 / Valve software. Use at your own risk.

## For developers

Run from source (optional): Python 3.10+, `install.bat`, then `DarkCarnival.bat`
(menu) or `DarkCarnival_fon.bat` (tracker directly). MIT license.
