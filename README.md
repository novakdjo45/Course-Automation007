# Cisco NetAcad Browser Automator

Async Python automation tool built with Playwright (`playwright.async_api`) that attaches to your active Google Chrome session via the Chrome DevTools Protocol (CDP) and automates progressing through Cisco Networking Academy (NetAcad / SkillsForAll) courses.

## Features
- **Zero Re-Authentication**: Connects to your existing Chrome window (`http://localhost:9222`) so you log in manually once and reuse your authenticated session.
- **Iframe & Shadow DOM Traversal**: Scans nested course player iframes and open Shadow DOM trees to classify each screen:
  - **HTML5 Video**: Mutes, sets configurable `playbackRate` (`1.5x` or `2.0x`), plays, and awaits the HTML5 `ended` event (+ `2–4s` buffer).
  - **Reading / Text Modules**: Smoothly scrolls the active content container to trigger scroll completion trackers, waits `3–5s`, and clicks **Next**.
  - **MCQ / Knowledge Checks**: Extracts question prompts, CLI/code blocks, topology alt-text, and options from the DOM, queries **Gemini** (`google-genai`) or an **OpenAI-compatible** endpoint for strict JSON answers, selects radio/checkbox choices, submits, and handles multi-question pagination.
  - **Packet Tracer Labs (`.pka`)**: Logs the module to `manual_labs_todo.txt`, sends a desktop/terminal alert, and pauses until you press `Enter` to resume.
- **Safety & Resilience**: Randomized `1.5–4.0s` human-like delays, exponential retries, live `rich` terminal dashboard, and `Ctrl+C` / `F9` graceful shutdown saving `progress.json`.

---

## 1. Launch Chrome with Remote Debugging

Chrome requires a **separate `--user-data-dir`** when enabling `--remote-debugging-port=9222` (if Chrome is already running with your default profile, close it first or use a dedicated profile directory as shown below).

### Windows (PowerShell)
```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="$env:USERPROFILE\chrome-netacad-profile"
```

### Windows (CMD)
```bat
"C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="%USERPROFILE%\chrome-netacad-profile"
```

> Using `%USERPROFILE%\chrome-netacad-profile` keeps your NetAcad login cookies across sessions so you don't need to re-login every time you relaunch debug Chrome.

---

## 2. Python Environment Setup

```powershell
cd C:\Users\shria\.gemini\antigravity\scratch\netacad-automator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create your `.env` file from `.env.example`:
```powershell
Copy-Item .env.example .env
```

Edit `.env` to set your LLM provider and API key:
- For **Gemini**: set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`
- For **OpenAI-compatible**: set `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `OPENAI_BASE_URL=...`, and `OPENAI_MODEL=...`
- Adjust `VIDEO_PLAYBACK_RATE` (`1.5` or `2.0`) and `SHUTDOWN_HOTKEY` (default `f9`).

---

## 3. Running Your First Test

1. In the debug Chrome window you started in Step 1, log into Cisco NetAcad and open a course lesson tab (a Reading page, Video page, or Knowledge Check).
2. Run the automator:
   ```powershell
   python main.py
   ```
3. Watch the `rich` terminal dashboard for **Current Module**, **Detected Page Type**, **Video Progress / Remaining Time**, **Quiz Question & Chosen Answer**, and **Total Completed Pages**.
4. Press **`Ctrl+C`** in the terminal or **`F9`** globally to stop safely at any time—progress is saved to `progress.json`.

---

## Files Created at Runtime
- `progress.json` — Cumulative count of completed pages, quizzes, videos, readings, and module history.
- `manual_labs_todo.txt` — Deduplicated list of Packet Tracer (`.pka`) lab modules detected during runs.
