"""Main orchestration loop, Rich live status UI, Packet Tracer pause, and progress persistence."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import subprocess
import sys
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from browser_controller import DetectionResult, NetAcadBrowserController, PageType, human_delay
from config import AppConfig, load_config
from quiz_solver import QuizSolver
from video_handler import VideoProgress, format_seconds, handle_video, has_media_player


@dataclass
class ProgressState:
    """Persistent course automation progress saved to progress.json."""

    completed_pages_count: int = 0
    quizzes_answered: int = 0
    videos_completed: int = 0
    readings_completed: int = 0
    manual_labs_logged: int = 0
    last_module: str = ""
    last_url: str = ""
    last_updated: str = ""
    completed_modules: list[dict[str, str]] = field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_progress(path: Path) -> ProgressState:
    """Load saved progress state from JSON if present."""
    if not path.exists():
        return ProgressState()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ProgressState(
            completed_pages_count=int(raw.get("completed_pages_count", 0)),
            quizzes_answered=int(raw.get("quizzes_answered", 0)),
            videos_completed=int(raw.get("videos_completed", 0)),
            readings_completed=int(raw.get("readings_completed", 0)),
            manual_labs_logged=int(raw.get("manual_labs_logged", 0)),
            last_module=str(raw.get("last_module", "")),
            last_url=str(raw.get("last_url", "")),
            last_updated=str(raw.get("last_updated", "")),
            completed_modules=list(raw.get("completed_modules", [])),
        )
    except Exception:
        return ProgressState()


def save_progress(path: Path, state: ProgressState) -> None:
    """Atomically write progress state to JSON."""
    state.last_updated = _utc_now_iso()
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(asdict(state), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def append_manual_lab(path: Path, module_title: str, url: str) -> bool:
    """Append a Packet Tracer lab entry to manual_labs_todo.txt if not already logged."""
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = f"{module_title} | {url}"
    if marker in existing:
        return False
    line = f"[{_utc_now_iso()}] {marker}\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return True


def notify_desktop(title: str, message: str) -> None:
    """Send a best-effort non-blocking Windows notification and terminal bell."""
    sys.stdout.write("\a")
    sys.stdout.flush()
    if sys.platform != "win32":
        return
    safe_title = title.replace("'", "''")
    safe_msg = message.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.BalloonTipTitle = '" + safe_title + "'; "
        "$n.BalloonTipText = '" + safe_msg + "'; "
        "$n.Visible = $true; "
        "$n.ShowBalloonTip(5000); "
        "Start-Sleep -Seconds 6; $n.Dispose()"
    )
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


class StatusDashboard:
    """Rich terminal status panel tracking module, page type, video, quiz, and logs."""

    def __init__(self, hotkey: str) -> None:
        self.console = Console()
        self.hotkey = hotkey.upper() if hotkey else "Ctrl+C"
        self.current_module: str = "Initializing..."
        self.page_type: str = "-"
        self.video_status: str = "-"
        self.quiz_question: str = "-"
        self.quiz_answer: str = "-"
        self.total_completed: int = 0
        self.logs: deque[str] = deque(maxlen=8)

    def add_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        self.logs.append(line)
        try:
            log_file = Path(__file__).resolve().parent / "automator.log"
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass

    def render(self) -> Panel:
        table = Table(box=box.SIMPLE, show_header=False, expand=True)
        table.add_column("Field", style="bold cyan", width=26)
        table.add_column("Value", style="white")

        table.add_row("Current Module", self.current_module)
        table.add_row("Detected Page Type", f"[bold yellow]{self.page_type}[/bold yellow]")
        table.add_row("Video Progress / Remaining", self.video_status)
        table.add_row("Quiz Question", self.quiz_question)
        table.add_row("Chosen Answer", f"[green]{self.quiz_answer}[/green]")
        table.add_row("Total Completed Pages", f"[bold green]{self.total_completed}[/bold green]")
        table.add_row("Stop Controls", f"Ctrl+C or {self.hotkey}")

        log_lines = Text("\n".join(self.logs) if self.logs else "Waiting for events...", style="dim")
        body = Group(
            table,
            Panel(log_lines, title="Activity Log", border_style="blue", padding=(0, 1)),
        )
        return Panel(
            body,
            title="[bold white]Cisco NetAcad Automator[/bold white]",
            border_style="bright_blue",
        )


def _start_hotkey_listener(
    hotkey_name: str,
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
    on_log: Any,
) -> Any:
    """Optionally register a global keyboard hotkey via pynput for graceful shutdown."""
    if not hotkey_name:
        return None
    try:
        from pynput import keyboard

        target_key = getattr(keyboard.Key, hotkey_name.lower(), None)

        def on_press(key: Any) -> None:
            matched = False
            if target_key is not None and key == target_key:
                matched = True
            elif hasattr(key, "char") and key.char and key.char.lower() == hotkey_name.lower():
                matched = True
            if matched and not stop_event.is_set():
                on_log(f"Global hotkey {hotkey_name.upper()} pressed; shutting down...")
                loop.call_soon_threadsafe(stop_event.set)

        listener = keyboard.Listener(on_press=on_press)
        listener.daemon = True
        listener.start()
        return listener
    except Exception:
        return None


async def process_current_page(
    controller: NetAcadBrowserController,
    quiz_solver: QuizSolver,
    config: AppConfig,
    dashboard: StatusDashboard,
    state: ProgressState,
    stop_event: asyncio.Event,
    skip_pka: bool = False,
) -> bool:
    """Detect and complete all components (reading, widgets, video, quiz) on the active page."""
    page = controller.get_active_page()
    detection: DetectionResult = await controller.detect_page_type(page)

    dashboard.current_module = detection.module_title
    dashboard.page_type = detection.page_type.value.upper()
    dashboard.video_status = "-"
    if detection.page_type != PageType.QUIZ:
        dashboard.quiz_question = "-"
        dashboard.quiz_answer = "-"

    dashboard.add_log(
        f"Detected {detection.page_type.value.upper()} on '{detection.module_title}'"
    )

    if detection.page_type == PageType.PACKET_TRACER:
        added = append_manual_lab(config.manual_labs_file, detection.module_title, page.url)
        if added:
            state.manual_labs_logged += 1
        save_progress(config.progress_file, state)
        notify_desktop(
            "NetAcad Packet Tracer Lab",
            f"Manual lab required: {detection.module_title}",
        )
        if skip_pka:
            dashboard.add_log(
                f"Logged Packet Tracer lab '{detection.module_title}' (--skip-pka); advancing."
            )
            moved = await controller.click_next_module(page, stop_event)
            if moved:
                state.completed_pages_count += 1
                state.last_module = detection.module_title
                state.last_url = page.url
                dashboard.total_completed = state.completed_pages_count
                save_progress(config.progress_file, state)
            else:
                stop_event.set()
        return True

    content_frames = [
        f for f in controller.iter_frames(page) if f != page.main_frame
    ] or [detection.frame]
    primary_frame = content_frames[0]

    # 1. Scroll all reading/text/graphic blocks into view to trigger Adapt completion trackers.
    dashboard.add_log("Scrolling page blocks & interacting with tabs/accordions...")
    await controller.scroll_reading_page(page, primary_frame, stop_event)
    widget_clicks = await controller.interact_with_widgets(primary_frame, stop_event)
    if widget_clicks > 0:
        dashboard.add_log(f"Clicked {widget_clicks} interactive widget item(s).")
    state.readings_completed += 1

    if stop_event.is_set():
        return False

    # 2. Play any video / media-view player (seeking to last 5s when configured).
    for frame in content_frames:
        if await has_media_player(frame):
            dashboard.page_type = "VIDEO"

            def on_video_progress(vp: VideoProgress) -> None:
                pct = (vp.current_time / vp.duration * 100.0) if vp.duration > 0 else 0.0
                dashboard.video_status = (
                    f"{format_seconds(vp.current_time)} / {format_seconds(vp.duration)} "
                    f"({pct:.0f}% @ {vp.playback_rate:.1f}x) | "
                    f"Remaining: {format_seconds(vp.remaining_real_seconds)}"
                )

            if await handle_video(
                frame,
                config,
                on_progress=on_video_progress,
                on_log=dashboard.add_log,
                stop_event=stop_event,
            ):
                state.videos_completed += 1
            break

    if stop_event.is_set():
        return False

    # 3. Click any visible quiz/checkpoint-exam Start button, then solve all questions & survey widgets.
    for frame in content_frames:
        if await controller.click_visible_start_button(frame, stop_event):
            dashboard.add_log("Clicked Quiz/Exam 'Start' button.")
            dashboard.page_type = "QUIZ"

        def on_quiz_update(q_text: str, answer_text: str, reasoning: str) -> None:
            short_q = (q_text[:110] + "...") if len(q_text) > 110 else q_text
            short_a = (answer_text[:90] + "...") if len(answer_text) > 90 else answer_text
            dashboard.quiz_question = short_q
            dashboard.quiz_answer = f"{short_a} ({reasoning[:70]})"
            dashboard.add_log(f"Quiz answered: {short_a}")

        survey_acted = await quiz_solver.solve_survey_widgets(
            frame, stop_event=stop_event, on_log=dashboard.add_log
        )
        answered = await quiz_solver.solve_quiz_in_frame(
            frame,
            stop_event=stop_event,
            on_quiz_update=on_quiz_update,
            on_log=dashboard.add_log,
        )
        if survey_acted > 0:
            await quiz_solver._click_active_mcq_submit(frame)
            await human_delay(1.0, 2.0, stop_event)
        if answered > 0 or survey_acted > 0:
            dashboard.page_type = "QUIZ"
            state.quizzes_answered += answered

    if stop_event.is_set():
        return False

    moved = await controller.click_next_module(page, stop_event)
    if not moved:
        dashboard.add_log("No enabled 'Next' button found; course section may be complete.")
        state.completed_pages_count += 1
        state.last_module = detection.module_title
        state.last_url = page.url
        state.completed_modules.append(
            {
                "title": detection.module_title,
                "url": page.url,
                "page_type": detection.page_type.value,
                "completed_at": _utc_now_iso(),
            }
        )
        dashboard.total_completed = state.completed_pages_count
        save_progress(config.progress_file, state)
        stop_event.set()
        return True

    state.completed_pages_count += 1
    state.last_module = detection.module_title
    state.last_url = page.url
    state.completed_modules.append(
        {
            "title": detection.module_title,
            "url": page.url,
            "page_type": detection.page_type.value,
            "completed_at": _utc_now_iso(),
        }
    )
    dashboard.total_completed = state.completed_pages_count
    save_progress(config.progress_file, state)
    return True


async def run_automation(from_module: str | None = None, skip_pka: bool = False) -> None:
    """Initialize CDP connection, Rich UI, hotkey listeners, and main automation loop."""
    config = load_config()
    effective_skip_pka = skip_pka or (not config.pause_on_pka)
    state = load_progress(config.progress_file)
    dashboard = StatusDashboard(config.shutdown_hotkey)
    dashboard.total_completed = state.completed_pages_count

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def handle_sigint(_sig: int, _frame: Any) -> None:
        if not stop_event.is_set():
            dashboard.add_log("Ctrl+C received; saving progress and exiting...")
            loop.call_soon_threadsafe(stop_event.set)

    signal.signal(signal.SIGINT, handle_sigint)
    hotkey_listener = _start_hotkey_listener(
        config.shutdown_hotkey, loop, stop_event, dashboard.add_log
    )

    controller = NetAcadBrowserController(config)
    quiz_solver = QuizSolver(config)

    try:
        dashboard.add_log(f"Connecting to Chrome over CDP at {config.cdp_url}...")
        await controller.connect()
        page = controller.get_active_page()
        dashboard.add_log(f"Attached to tab: {page.url}")

        if from_module:
            dashboard.add_log(f"Jumping to '{from_module}' in Course Outline...")
            jumped = await controller.navigate_to_module(page, from_module, stop_event)
            dashboard.add_log(
                f"Navigation to '{from_module}': {'succeeded' if jumped else 'not found; continuing from current page'}"
            )

        with Live(dashboard.render(), console=dashboard.console, refresh_per_second=4) as live:
            while not stop_event.is_set():
                handled = False
                for attempt in range(1, config.timing.max_retries + 1):
                    if stop_event.is_set():
                        break
                    try:
                        current_page = controller.get_active_page()
                        det = await controller.detect_page_type(current_page)
                        if det.page_type == PageType.PACKET_TRACER and not effective_skip_pka:
                            await process_current_page(
                                controller, quiz_solver, config, dashboard, state, stop_event, skip_pka=False
                            )
                            live.update(dashboard.render())
                            live.stop()
                            dashboard.console.print(
                                Panel(
                                    f"[bold yellow]Packet Tracer / .pka Lab Detected[/bold yellow]\n"
                                    f"Module: [cyan]{det.module_title}[/cyan]\n"
                                    f"Logged to: [green]{config.manual_labs_file}[/green]\n\n"
                                    "Complete or download the lab in Chrome, then press [bold]Enter[/bold] to resume...",
                                    border_style="yellow",
                                )
                            )
                            try:
                                await asyncio.to_thread(input)
                            except EOFError:
                                dashboard.add_log(
                                    "Non-interactive stdin; logged Packet Tracer lab and continuing."
                                )
                            live.start()
                            moved = await controller.click_next_module(current_page, stop_event)
                            if moved:
                                state.completed_pages_count += 1
                                dashboard.total_completed = state.completed_pages_count
                                save_progress(config.progress_file, state)
                            handled = True
                            break

                        handled = await process_current_page(
                            controller,
                            quiz_solver,
                            config,
                            dashboard,
                            state,
                            stop_event,
                            skip_pka=effective_skip_pka,
                        )
                        live.update(dashboard.render())
                        if handled:
                            break
                    except Exception as exc:
                        dashboard.add_log(
                            f"Attempt {attempt}/{config.timing.max_retries} failed: {exc}"
                        )
                        live.update(dashboard.render())
                        if attempt < config.timing.max_retries:
                            await human_delay(
                                config.timing.retry_base_delay * attempt,
                                config.timing.retry_base_delay * attempt + 1.5,
                                stop_event,
                            )

                live.update(dashboard.render())
                if not handled and not stop_event.is_set():
                    dashboard.add_log("Max retries reached on current page; pausing 5s before re-scan.")
                    await human_delay(4.0, 6.0, stop_event)

    finally:
        save_progress(config.progress_file, state)
        if hotkey_listener is not None:
            try:
                hotkey_listener.stop()
            except Exception:
                pass
        await controller.disconnect()
        dashboard.console.print(
            Panel(
                f"Progress saved to [green]{config.progress_file}[/green]\n"
                f"Total completed pages: [bold]{state.completed_pages_count}[/bold] | "
                f"Quizzes answered: [bold]{state.quizzes_answered}[/bold] | "
                f"Videos: [bold]{state.videos_completed}[/bold] | "
                f"Readings: [bold]{state.readings_completed}[/bold]",
                title="Session Summary",
                border_style="green",
            )
        )


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Cisco NetAcad Playwright Automator")
    parser.add_argument(
        "--from-module",
        type=str,
        default=None,
        help="Optional module prefix in Course Outline to jump to before starting (e.g., 'Module 1:').",
    )
    parser.add_argument(
        "--skip-pka",
        action="store_true",
        help="Log Packet Tracer (.pka) labs to manual_labs_todo.txt and advance without pausing.",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run_automation(from_module=args.from_module, skip_pka=args.skip_pka))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
