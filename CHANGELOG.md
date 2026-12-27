# Changelog

All notable changes to Dark Carnival. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow SemVer.

## [Unreleased]

## [2.0.1]

- Added automatic release checks, verified background downloads and installation on exit for the Windows executable, with separate switches and a restart option.

## [2.0.0]

- Dark Carnival Studio: tracker and settings in one window, with navigation history, editable hotkeys and a system tray icon.
- Click-through overlay with adjustable styling, a live preview and a phase and wave HUD. The separate grid is off by default.
- Improved focus handling, frame recovery, camera compensation and calibration. Unconfirmed positions stay hidden.
- Local round statistics, incident clips, and an opt-in model trained on annotated recordings.
- Safe startup and status output on Windows consoles that cannot display Cyrillic.

## [1.3.1] - 2026-12-25

### Added
- Live tracking automatically returns to background waiting after a game (no menu, no pressing `1` again).
- Automatic live-mode restart (after 1 s) if it unexpectedly returns while waiting.

### Changed
- Exit keys clarified: `Esc` exits only when the console/grid window is focused; `Ctrl+C` or closing the grid window also exits.
- Missing/empty/unknown `after_game` value is normalized to `wait`.
- READMEs rewritten in simple words for end users; internal dev files removed from the public repository.

### Fixed
- `Esc` pressed inside Dota no longer stops the live tracker.
- A finished session outside the game stage is replaced automatically in wait mode; trigger resets to IDLE.
- Update-notice console tests pass on non-Cyrillic console encodings.

## [1.3.0] - 2026-12-24

### Added
- Arena auto-calibration (config-first): reveal grid from pedestals + loot piles and field grid from crate lids when the default grid doesn't see loot.
- Reliable auto-activation: panel check every 0.25 s, timer evaluated on every frame in ARMED, capture up to 60 fps in ARMED.
- Anti-retrigger after false starts: 6 s cooldown + fresh timer/panel state requirement.
- Count-constrained loot assignment (top 12 big bags, compact-heart validation, occluded slots stay flagged).

### Fixed
- New-arena replay with moving camera: reveal 24/24, 5/7 waves (GT waves 3–7 exact pairs), slots honestly flagged; no false-start loop.
- Ambiguous reveal slots no longer confidently wrong.

## [1.2.5] - 2026-12-24

### Added
- English `BEGIN` start signal alongside Russian «НАЧАЛИ».
- Zoom-robust panel detection (scales 0.90–1.10 in 0.025 steps) + timer zoom fallback.
- Loot anchor tolerances extended downward/horizontally; compact gold components summed.

### Fixed
- False "crate opened" when a hero stands on an intact crate.
- Heart hijack by large red blobs; hidden/multiple hearts get low confidence.
- Occluded slots get confidence ≤0.3; low-margin/low-quality waves rejected and taint map confidence ≤0.35.

## [1.2.4] - 2026-12-24

### Added
- Confidence indicator in grid window and ESP overlay: percentages, coloured bars (green ≥80%, gold ≥60%, red <60%), top-3 percentages, overall confidence.
- Startup update check against GitHub Releases with a yellow notice and link.
- Performance improvements: Watcher/Session −20…32% CPU, faster BurstDecoder and CrateTracker, overlay redraw cache.

### Fixed
- False game end when the mouse cursor hovered over the timer.
- Short TITLE windows at 30 fps.
- Missed shuffle pair (9,16) in wave 4 at 720p30 and false low-confidence flags.

## [1.2.3] - 2026-12-24

### Added
- English UI support: `MYSTERY SHUFFLE` panel, `SIDESHOW N` timer, `Escape!` end banner.

## [1.2.2] - 2026-12-23

### Fixed
- Auto-start when the mini-game starts early and countdown digits were shown briefly or not at all.

## [1.2.1] - 2026-12-23

### Changed
- Renamed Carnaval → Carnival everywhere (UI, package, scripts, exe, repository, `%APPDATA%\DarkCarnival`).
- Per-user config in `%APPDATA%\DarkCarnival\config.json` with migration from `%APPDATA%\DarkCarnaval` and legacy `config.json`.
- Single-file `DarkCarnival.exe` build.

## [1.2.0] - 2026-12-23

### Added
- ESP overlay over Dota 2 (click-through, topmost, excluded from capture) showing box contents during shuffle, top-3 picks, `?`, opened crosses.
- Three display modes: Window grid 4×6, ESP overlay, Both.
- Crate tracker following camera movement; overlay hides when no crates are visible.
- Dota-only capture while Dota is foreground; Alt+Tab pause/unlock/hide.
- Loot map frozen after 7 waves; end-of-game detection by «Спасайтесь!» / «Escape!».
