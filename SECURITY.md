# Security Policy / Безопасность

## How the app works with your PC
Dark Carnival is a **screen-capture-only** tool:
- reads pixels of the Dota 2 client area while Dota 2 is the foreground window;
- **no process memory reading, no DLL injection, no key presses, no mouse clicks**;
- optionally locks your own mouse during the reveal/shuffle (`F8` releases immediately, max 30 s, watchdog-protected);
- at launch sends one request to the GitHub Releases API to check for updates (disable with `"check_updates": false` or `DC_NO_UPDATE_CHECK=1`).

## Report a vulnerability
Found a security issue (data leak, unsafe behaviour, unexpected network access)?
- **Do not post details in a public issue.** Use GitHub → **Security** → **Report a vulnerability** (Private Vulnerability Reporting), or contact the repository owner via GitHub.
- Include: version, OS, steps to reproduce, potential impact, and a minimal PoC if possible.

We will try to acknowledge and ship a fix in reasonable time; details may be published after the fix.

## Antivirus false positives
`DarkCarnival.exe` is an unsigned PyInstaller one-file build; heuristic warnings (SmartScreen, Defender, third-party AV) are common.
- Download the exe **only** from <https://github.com/lamuerteq/DarkCarnival/releases>.
- If your antivirus blocks the file: check it on VirusTotal, add an exclusion, or report a false positive in an issue (AV name, version, file path — no personal data).
- Build from source: `python -m unittest discover -s tests -v`, then `python run_darkcarnival.py` (Python 3.10+).

## Supported versions
Security fixes are released for the latest version in **Releases**. Please update before reporting.

## Disclosure
Please allow time for a fix before public disclosure. Responsible disclosure is appreciated.
