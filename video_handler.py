"""HTML5 video detection, last-N-seconds seek/playback, and event-driven completion."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable

from playwright.async_api import Error as PlaywrightError, Frame

from browser_controller import human_delay
from config import AppConfig


@dataclass
class VideoProgress:
    """Snapshot of the active HTML5 video's playback state."""

    current_time: float
    duration: float
    playback_rate: float
    remaining_real_seconds: float
    paused: bool
    ended: bool


def format_seconds(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


async def _try_click_play_overlay(frame: Frame) -> bool:
    """Click Video.js / Adapt media poster play buttons (piercing shadow DOM) to mount <video>."""
    try:
        clicked = await frame.evaluate(
            """() => {
                const selectors = [
                    "button.vjs-big-play-button",
                    "button[aria-label^='Play' i]",
                    ".media-poster button",
                    ".vp-play",
                    "[data-testid='play-button']",
                    "button.play"
                ];
                const clickFirst = (root) => {
                    for (const sel of selectors) {
                        for (const btn of root.querySelectorAll(sel)) {
                            const rect = btn.getBoundingClientRect();
                            const style = window.getComputedStyle(btn);
                            if (style.display !== 'none' && style.visibility !== 'hidden' &&
                                rect.width > 0 && rect.height > 0) {
                                btn.scrollIntoView({ block: 'center', behavior: 'instant' });
                                btn.click();
                                return true;
                            }
                        }
                    }
                    for (const el of root.querySelectorAll("*")) {
                        if (el.shadowRoot && clickFirst(el.shadowRoot)) {
                            return true;
                        }
                    }
                    return false;
                };
                return clickFirst(document);
            }"""
        )
        if clicked:
            return True
    except PlaywrightError:
        pass

    for selector in (
        "button.vjs-big-play-button",
        "button[aria-label*='Play' i]",
        ".vp-play",
        "[data-testid='play-button']",
        "button.play",
    ):
        try:
            loc = frame.locator(selector).first
            if await loc.count() > 0 and await loc.is_visible():
                await loc.click(timeout=3000)
                return True
        except PlaywrightError:
            continue
    return False


async def has_media_player(frame: Frame) -> bool:
    """Return True if the frame contains a <video> or unmounted Adapt <media-view>."""
    try:
        return bool(
            await frame.evaluate(
                """() => {
                    const check = (root) => {
                        for (const v of root.querySelectorAll("video")) {
                            const rect = v.getBoundingClientRect();
                            if (rect.width > 20 || rect.height > 20 || v.readyState >= 1 || v.src || v.currentSrc) {
                                return true;
                            }
                        }
                        for (const m of root.querySelectorAll("media-view")) {
                            const rect = m.getBoundingClientRect();
                            if (rect.width > 20 && rect.height > 20) {
                                return true;
                            }
                        }
                        for (const el of root.querySelectorAll("*")) {
                            if (el.shadowRoot && check(el.shadowRoot)) return true;
                        }
                        return false;
                    };
                    return check(document);
                }"""
            )
        )
    except PlaywrightError:
        return False


async def handle_video(
    frame: Frame,
    config: AppConfig,
    on_progress: Callable[[VideoProgress], None] | None = None,
    on_log: Callable[[str], None] | None = None,
    stop_event: asyncio.Event | None = None,
) -> bool:
    """Mount video if needed, mute, optionally seek to last N seconds, and await `ended`."""
    seek_last = config.timing.video_seek_last_seconds
    target_rate = 1.0 if seek_last > 0 else config.timing.video_playback_rate

    # Scroll media-view into view and click poster play button to mount <video>.
    await _try_click_play_overlay(frame)
    await asyncio.sleep(1.0)

    metadata_deadline = (
        asyncio.get_running_loop().time() + config.timing.video_metadata_timeout_s
    )
    metadata_ready = False
    while asyncio.get_running_loop().time() < metadata_deadline:
        if stop_event and stop_event.is_set():
            return False
        if frame.is_detached():
            return False
        try:
            state = await frame.evaluate(
                """() => {
                    const findVideo = (root) => {
                        for (const v of root.querySelectorAll("video")) {
                            if (!v.ended && v.dataset.netacadEnded !== "1") return v;
                        }
                        const any = root.querySelector("video");
                        if (any) return any;
                        for (const el of root.querySelectorAll("*")) {
                            if (el.shadowRoot) {
                                const found = findVideo(el.shadowRoot);
                                if (found) return found;
                            }
                        }
                        return null;
                    };
                    const video = findVideo(document);
                    if (!video) return { found: false };
                    return {
                        found: true,
                        readyState: video.readyState,
                        duration: Number.isFinite(video.duration) ? video.duration : 0,
                        ended: Boolean(video.ended)
                    };
                }"""
            )
            if state.get("found") and (
                state.get("ended")
                or (state.get("readyState", 0) >= 1 and state.get("duration", 0) > 0)
            ):
                metadata_ready = True
                break
        except PlaywrightError:
            return False

        await _try_click_play_overlay(frame)
        await asyncio.sleep(0.6)

    if not metadata_ready:
        if on_log:
            on_log("Video element did not finish loading metadata; skipping video wait.")
        return False

    # Seek to the last N seconds (default 5s) once metadata is ready.
    if seek_last > 0:
        try:
            seek_info = await frame.evaluate(
                """({ seekLast }) => {
                    const findVideo = (root) => {
                        for (const v of root.querySelectorAll("video")) {
                            if (!v.ended && v.dataset.netacadEnded !== "1") return v;
                        }
                        for (const el of root.querySelectorAll("*")) {
                            if (el.shadowRoot) {
                                const found = findVideo(el.shadowRoot);
                                if (found) return found;
                            }
                        }
                        return null;
                    };
                    const v = findVideo(document);
                    if (!v || !Number.isFinite(v.duration) || v.duration <= 0) return null;
                    v.muted = true;
                    const target = Math.max(0, v.duration - seekLast);
                    if (v.currentTime < target - 0.5) {
                        v.currentTime = target;
                    }
                    return { duration: v.duration, seekTo: target };
                }""",
                {"seekLast": seek_last},
            )
            if seek_info and on_log:
                on_log(
                    f"Video seeked to {format_seconds(seek_info['seekTo'])} / "
                    f"{format_seconds(seek_info['duration'])} (last {seek_last:.0f}s)."
                )
        except PlaywrightError:
            pass

    last_current_time = -1.0
    stall_elapsed = 0.0

    while True:
        if stop_event and stop_event.is_set():
            return False
        if frame.is_detached():
            return False

        try:
            result = await frame.evaluate(
                """async ({ playbackRate }) => {
                    const findVideo = (root) => {
                        for (const v of root.querySelectorAll("video")) {
                            if (!v.ended && v.dataset.netacadEnded !== "1") return v;
                        }
                        const any = root.querySelector("video");
                        if (any) return any;
                        for (const el of root.querySelectorAll("*")) {
                            if (el.shadowRoot) {
                                const found = findVideo(el.shadowRoot);
                                if (found) return found;
                            }
                        }
                        return null;
                    };

                    const video = findVideo(document);
                    if (!video) {
                        return { missing: true, ended: false };
                    }

                    video.muted = true;
                    if (video.playbackRate !== playbackRate) {
                        video.playbackRate = playbackRate;
                    }

                    if (video.ended || video.dataset.netacadEnded === "1") {
                        return {
                            missing: false,
                            ended: true,
                            currentTime: video.duration || video.currentTime || 0,
                            duration: video.duration || 0,
                            playbackRate: video.playbackRate || playbackRate,
                            paused: false
                        };
                    }

                    if (video.paused) {
                        try {
                            await video.play();
                        } catch (_) {}
                    }

                    await new Promise((resolve) => {
                        let settled = false;
                        const finish = () => {
                            if (settled) return;
                            settled = true;
                            video.removeEventListener("ended", onEnded);
                            clearTimeout(timer);
                            resolve();
                        };
                        const onEnded = () => {
                            video.dataset.netacadEnded = "1";
                            finish();
                        };
                        if (video.ended) {
                            video.dataset.netacadEnded = "1";
                            finish();
                            return;
                        }
                        video.addEventListener("ended", onEnded, { once: true });
                        const timer = setTimeout(finish, 1500);
                    });

                    return {
                        missing: false,
                        ended: Boolean(video.ended || video.dataset.netacadEnded === "1"),
                        currentTime: Number.isFinite(video.currentTime) ? video.currentTime : 0,
                        duration: Number.isFinite(video.duration) ? video.duration : 0,
                        playbackRate: video.playbackRate || playbackRate,
                        paused: Boolean(video.paused)
                    };
                }""",
                {"playbackRate": target_rate},
            )
        except PlaywrightError:
            return False

        if result.get("missing"):
            return False

        duration = float(result.get("duration") or 0.0)
        current_time = float(result.get("currentTime") or 0.0)
        actual_rate = float(result.get("playbackRate") or target_rate) or 1.0
        ended = bool(result.get("ended"))
        paused = bool(result.get("paused"))
        remaining_real = (
            max(0.0, (duration - current_time) / actual_rate) if duration > 0 else 0.0
        )

        if on_progress:
            on_progress(
                VideoProgress(
                    current_time=current_time,
                    duration=duration,
                    playback_rate=actual_rate,
                    remaining_real_seconds=remaining_real,
                    paused=paused,
                    ended=ended,
                )
            )

        if ended:
            if on_log:
                on_log("Video ended event received; waiting human buffer.")
            await human_delay(
                config.timing.video_end_buffer_min,
                config.timing.video_end_buffer_max,
                stop_event,
            )
            return True

        if paused or abs(current_time - last_current_time) < 0.05:
            stall_elapsed += 1.5
            await _try_click_play_overlay(frame)
            if stall_elapsed >= config.timing.video_stall_timeout_s:
                if on_log:
                    on_log("Video stalled beyond timeout; advancing.")
                return False
        else:
            stall_elapsed = 0.0

        last_current_time = current_time
