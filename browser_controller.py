"""Playwright CDP browser attachment, frame traversal, and page-type detection."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from playwright.async_api import (
    Browser,
    Error as PlaywrightError,
    Frame,
    Locator,
    Page,
    Playwright,
    async_playwright,
)

from config import AppConfig


class PageType(str, Enum):
    """Detected NetAcad page content types."""

    PACKET_TRACER = "packet_tracer"
    QUIZ = "quiz"
    VIDEO = "video"
    READING = "reading"
    UNKNOWN = "unknown"


@dataclass
class DetectionResult:
    """Result of inspecting the current page and all its iframes."""

    page_type: PageType
    frame: Frame
    module_title: str
    details: dict[str, Any] = field(default_factory=dict)


async def human_delay(
    min_s: float,
    max_s: float,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Sleep for a randomized duration, waking early if stop_event is set."""
    duration = random.uniform(min_s, max_s)
    if stop_event is None:
        await asyncio.sleep(duration)
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=duration)
    except asyncio.TimeoutError:
        pass


class NetAcadBrowserController:
    """Manages attaching to an existing Chrome session and driving course navigation."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def connect(self) -> Browser:
        """Attach to an existing Chrome instance via Chrome DevTools Protocol."""
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.connect_over_cdp(
            self.config.cdp_url
        )
        return self._browser

    async def disconnect(self) -> None:
        """Detach Playwright cleanly without closing the user's Chrome session."""
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    def get_all_pages(self) -> list[Page]:
        """Return all open pages across all browser contexts."""
        if self._browser is None:
            raise RuntimeError("Browser is not connected. Call connect() first.")
        pages: list[Page] = []
        for context in self._browser.contexts:
            pages.extend(context.pages)
        return pages

    def get_active_page(self) -> Page:
        """Locate the open Cisco NetAcad tab (or fall back to the most recent web tab)."""
        pages = self.get_all_pages()
        if not pages:
            raise RuntimeError(
                "No open browser tabs found in the connected Chrome session."
            )

        keywords = tuple(k.lower() for k in self.config.target_url_keywords)
        matching = [
            page for page in pages if any(kw in page.url.lower() for kw in keywords)
        ]
        if matching:
            return matching[-1]

        web_pages = [
            page
            for page in pages
            if page.url.startswith(("http://", "https://"))
        ]
        if web_pages:
            return web_pages[-1]

        return pages[-1]

    def iter_frames(self, page: Page) -> list[Frame]:
        """Return all relevant non-detached frames (content frames first, tracking/blank skipped)."""
        ignored_url_parts = (
            "about:blank",
            "doubleclick.net",
            "login-status-iframe",
            "googletagmanager.com",
        )
        seen: set[int] = set()
        frames: list[Frame] = []
        for frame in page.frames:
            if frame.is_detached():
                continue
            url_lower = (frame.url or "").lower()
            if any(part in url_lower for part in ignored_url_parts):
                continue
            fid = id(frame)
            if fid not in seen:
                seen.add(fid)
                frames.append(frame)

        main_frame = page.main_frame
        child_frames = [f for f in frames if f != main_frame]

        def _frame_priority(frame: Frame) -> tuple[int, str]:
            url = (frame.url or "").lower()
            if "authoring-resources" in url or "/adl/content" in url:
                return (0, url)
            if any(v in url for v in ("vimeo", "youtube", "brightcove", "kaltura", "wistia")):
                return (1, url)
            return (2, url)

        child_frames.sort(key=_frame_priority)
        if not main_frame.is_detached() and main_frame not in child_frames:
            child_frames.append(main_frame)
        return child_frames

    async def get_current_module_name(self, page: Page) -> str:
        """Extract the current module or lesson title from the page or frames."""
        for frame in self.iter_frames(page):
            for selector in self.config.selectors.module_title_selectors:
                try:
                    locator = frame.locator(selector).first
                    if await locator.count() > 0 and await locator.is_visible():
                        text = (await locator.inner_text()).strip()
                        if text and len(text) <= 200:
                            return " ".join(text.split())
                except PlaywrightError:
                    continue

        try:
            title = (await page.title()).strip()
            if title:
                return title
        except PlaywrightError:
            pass
        return "Unknown Module"

    async def detect_page_type(self, page: Page) -> DetectionResult:
        """Inspect page and iframes to classify the current screen."""
        module_title = await self.get_current_module_name(page)
        frames = self.iter_frames(page)

        # 1. Explicit .pka Packet Tracer download links take priority.
        for frame in frames:
            pka_info = await self._find_pka_link(frame)
            if pka_info:
                return DetectionResult(
                    page_type=PageType.PACKET_TRACER,
                    frame=frame,
                    module_title=module_title,
                    details=pka_info,
                )

        # 2. Quiz / Knowledge Check / MCQ widgets.
        for frame in frames:
            if await self._has_visible_quiz(frame):
                return DetectionResult(
                    page_type=PageType.QUIZ,
                    frame=frame,
                    module_title=module_title,
                )

        # 3. HTML5 Video player (<video>).
        for frame in frames:
            if await self._has_visible_video(frame):
                return DetectionResult(
                    page_type=PageType.VIDEO,
                    frame=frame,
                    module_title=module_title,
                )

        # 4. Packet Tracer lab prompt fallback: require explicit `.pka` reference
        # inside content frames or "packet tracer" in the active module title itself.
        # Never treat Checkpoint Exams / Quizzes as Packet Tracer labs just for mentioning .pka.
        content_frames = [f for f in frames if f != page.main_frame] or frames
        title_lower = module_title.lower()
        if "packet tracer" in title_lower:
            return DetectionResult(
                page_type=PageType.PACKET_TRACER,
                frame=content_frames[0],
                module_title=module_title,
                details={"reason": "module_title"},
            )
        if "checkpoint exam" not in title_lower and "quiz" not in title_lower:
            for frame in content_frames:
                pka_text = await self._has_pka_text_markers(frame)
                if pka_text:
                    return DetectionResult(
                        page_type=PageType.PACKET_TRACER,
                        frame=frame,
                        module_title=module_title,
                        details={"reason": pka_text},
                    )

        # 5. Default to Reading / Text module in the primary content frame.
        content_frame = content_frames[0] if content_frames else page.main_frame
        return DetectionResult(
            page_type=PageType.READING,
            frame=content_frame,
            module_title=module_title,
        )

    async def _find_pka_link(self, frame: Frame) -> dict[str, str] | None:
        for selector in self.config.selectors.pka_link_selectors:
            try:
                locator = frame.locator(selector).first
                if await locator.count() > 0 and await locator.is_visible():
                    href = await locator.get_attribute("href") or ""
                    text = (await locator.inner_text() or "").strip()
                    return {"href": href, "link_text": text}
            except PlaywrightError:
                continue
        return None

    async def _has_pka_text_markers(self, frame: Frame) -> str | None:
        try:
            matched = await frame.evaluate(
                """() => {
                    const collectText = (root) => {
                        let txt = "";
                        if (root instanceof Document && root.body) {
                            txt += " " + (root.body.innerText || "");
                        } else if (root instanceof ShadowRoot) {
                            txt += " " + (root.textContent || "");
                        }
                        for (const el of root.querySelectorAll("*")) {
                            if (el.shadowRoot) txt += " " + collectText(el.shadowRoot);
                        }
                        return txt;
                    };
                    const bodyText = collectText(document).toLowerCase();
                    if (!bodyText.trim()) return null;
                    if (bodyText.includes(".pka")) {
                        return ".pka";
                    }
                    return null;
                }"""
            )
            return matched
        except PlaywrightError:
            return None

    async def _has_visible_quiz(self, frame: Frame) -> bool:
        try:
            has_inputs = await frame.evaluate(
                """() => {
                    const isVisible = (el) => {
                        if (!el) return false;
                        const style = window.getComputedStyle(el);
                        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
                            return false;
                        }
                        const rect = el.getBoundingClientRect();
                        return (
                            rect.width > 0 &&
                            rect.height > 0 &&
                            rect.right > 0 &&
                            rect.left < window.innerWidth
                        );
                    };

                    const checkRoot = (root) => {
                        const inputs = root.querySelectorAll(
                            "input[type='radio'], input[type='checkbox'], [role='radio'], [role='checkbox']"
                        );
                        let visibleCount = 0;
                        for (const el of inputs) {
                            if (el.classList && el.classList.contains("toggleTheme")) continue;
                            if (el.closest(".theme-appearance, .dayNight")) continue;
                            const target = el.closest("label, .mcq__item, .mcq-item") || el;
                            if (isVisible(el) || isVisible(target)) {
                                visibleCount += 1;
                            }
                        }
                        if (visibleCount >= 2) return true;

                        const all = root.querySelectorAll("*");
                        for (const node of all) {
                            if (node.shadowRoot && checkRoot(node.shadowRoot)) {
                                return true;
                            }
                        }
                        return false;
                    };

                    return checkRoot(document);
                }"""
            )
            if has_inputs:
                return True
        except PlaywrightError:
            pass

        for selector in self.config.selectors.quiz_container_selectors:
            try:
                loc = frame.locator(selector).first
                if await loc.count() > 0 and await loc.is_visible():
                    return True
            except PlaywrightError:
                continue
        return False

    async def _has_visible_video(self, frame: Frame) -> bool:
        try:
            return bool(
                await frame.evaluate(
                    """() => {
                        const findVideo = (root) => {
                            for (const v of root.querySelectorAll("video")) {
                                const rect = v.getBoundingClientRect();
                                const style = window.getComputedStyle(v);
                                if (style.display !== 'none' && style.visibility !== 'hidden' &&
                                    (rect.width > 20 || rect.height > 20 || v.readyState >= 1 || v.src || v.currentSrc)) {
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
                                if (el.shadowRoot && findVideo(el.shadowRoot)) return true;
                            }
                            return false;
                        };
                        return findVideo(document);
                    }"""
                )
            )
        except PlaywrightError:
            return False

    async def interact_with_widgets(
        self,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
    ) -> int:
        """Click unvisited Adapt tabs, accordions, flipcards, hotgraphics, and narratives."""
        if frame.is_detached():
            return 0
        clicked_count = 0
        try:
            clicked_count = int(
                await frame.evaluate(
                    """async () => {
                        const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        const inHorizontalViewport = (el) => {
                            const rect = el.getBoundingClientRect();
                            return rect.width > 0 && rect.height > 0 && rect.right > 0 && rect.left < window.innerWidth;
                        };

                        let count = 0;

                        // Tabs & Accordions (selectors match directly inside each component's shadowRoot)
                        const widgetSelectors = [
                            ".tabs__nav-item-btn",
                            "[role='tab']",
                            ".accordion__item-btn",
                            ".flipcard__item",
                            ".hotgraphic__pin"
                        ];
                        for (const sel of widgetSelectors) {
                            const items = collect(document, sel);
                            for (const item of items) {
                                if (!inHorizontalViewport(item)) continue;
                                const cls = String(item.className || "").toLowerCase();
                                const expanded = (item.getAttribute("aria-expanded") || "").toLowerCase() === "true";
                                if (sel.includes("accordion") && expanded) {
                                    continue;
                                }
                                if (sel.includes("tabs") && (cls.includes("isselected") || cls.includes("is-selected"))) {
                                    continue;
                                }
                                item.scrollIntoView({ block: "center", behavior: "instant" });
                                item.click();
                                count += 1;
                                await sleep(350);

                                // Close hotgraphic popup if opened
                                if (sel.includes("hotgraphic")) {
                                    for (const closeBtn of collect(document, ".hotgraphic-popup__close, button[aria-label*='Close' i]")) {
                                        if (inHorizontalViewport(closeBtn)) {
                                            closeBtn.click();
                                            await sleep(150);
                                        }
                                    }
                                }
                            }
                        }

                        // Narrative slides
                        for (const nar of collect(document, "narrative-view")) {
                            const sr = nar.shadowRoot || nar;
                            const nextArrows = sr.querySelectorAll(".narrative__controls-right, button[aria-label*='Next' i]");
                            const dots = sr.querySelectorAll(".narrative__progress, .narrative__indicators button");
                            const steps = Math.max(dots.length, 0);
                            if (steps > 1 && nextArrows.length > 0) {
                                nar.scrollIntoView({ block: "center", behavior: "instant" });
                                for (let i = 0; i < steps - 1; i++) {
                                    nextArrows[0].click();
                                    count += 1;
                                    await sleep(250);
                                }
                            }
                        }

                        return count;
                    }"""
                )
            )
        except PlaywrightError:
            pass
        if clicked_count > 0:
            await human_delay(0.5, 1.0, stop_event)
        return clicked_count

    async def click_visible_start_button(
        self,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
    ) -> bool:
        """Click an Adapt assessment/quiz .start-button if visible in the viewport."""
        if frame.is_detached():
            return False
        try:
            clicked = bool(
                await frame.evaluate(
                    """() => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        for (const btn of collect(document, ".start-button, button.start")) {
                            const rect = btn.getBoundingClientRect();
                            const style = window.getComputedStyle(btn);
                            if (
                                style.display !== "none" &&
                                style.visibility !== "hidden" &&
                                rect.width > 0 &&
                                rect.height > 0 &&
                                rect.right > 0 &&
                                rect.left < window.innerWidth
                            ) {
                                btn.scrollIntoView({ block: "center", behavior: "instant" });
                                btn.click();
                                return true;
                            }
                        }
                        return false;
                    }"""
                )
            )
        except PlaywrightError:
            return False

        if clicked:
            await human_delay(1.5, 2.5, stop_event)
        return clicked

    async def navigate_to_module(
        self,
        page: Page,
        module_prefix: str,
        stop_event: asyncio.Event | None = None,
    ) -> bool:
        """Expand the target module in the Course Outline sidebar and open its first item."""
        try:
            # Click the first submodule if already expanded; otherwise expand module first.
            for attempt in range(2):
                clicked_sub = await page.main_frame.evaluate(
                    """({ prefix, expandIfHidden }) => {
                        for (const btn of document.querySelectorAll("button.nodeInfoContainer--V7fAp")) {
                            const txt = (btn.innerText || "").trim();
                            if (!txt.includes(prefix)) continue;
                            const container = btn.closest("li") || btn.parentElement?.parentElement;
                            if (!container) continue;
                            const sub = container.querySelector("button.subModuleBtn--lZq5k");
                            if (sub) {
                                const r = sub.getBoundingClientRect();
                                if (r.width > 0 && r.height > 0) {
                                    sub.scrollIntoView({ block: "center", behavior: "instant" });
                                    sub.click();
                                    return "clicked";
                                }
                            }
                            if (expandIfHidden) {
                                btn.scrollIntoView({ block: "center", behavior: "instant" });
                                btn.click();
                                return "expanded";
                            }
                            return "missing";
                        }
                        return "not_found";
                    }""",
                    {"prefix": module_prefix, "expandIfHidden": attempt == 0},
                )
                if clicked_sub == "clicked":
                    await human_delay(2.5, 3.5, stop_event)
                    return True
                if clicked_sub == "not_found":
                    return False
                await human_delay(0.8, 1.2, stop_event)
        except PlaywrightError:
            return False
        return False

    async def scroll_reading_page(
        self,
        page: Page,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Smoothly scroll down the reading module to trigger scroll completion trackers."""
        target_frame = frame if not frame.is_detached() else page.main_frame
        try:
            scroll_info = await target_frame.evaluate(
                """() => {
                    const candidates = [
                        document.scrollingElement,
                        document.documentElement,
                        document.body,
                        ...Array.from(document.querySelectorAll("main, article, .page__inner, .content-container, [class*='scroll']"))
                    ].filter(Boolean);

                    let best = document.scrollingElement || document.documentElement || document.body;
                    let maxScrollable = 0;
                    for (const el of candidates) {
                        const scrollable = (el.scrollHeight || 0) - (el.clientHeight || 0);
                        if (scrollable > maxScrollable) {
                            maxScrollable = scrollable;
                            best = el;
                        }
                    }
                    return {
                        scrollHeight: best ? best.scrollHeight : 0,
                        clientHeight: best ? best.clientHeight : 0,
                        scrollable: maxScrollable
                    };
                }"""
            )
        except PlaywrightError:
            scroll_info = {"scrollHeight": 0, "clientHeight": 0, "scrollable": 0}

        scrollable = int(scroll_info.get("scrollable", 0) or 0)
        if scrollable > 0:
            steps = max(3, min(12, scrollable // 400 + 1))
            for step in range(1, steps + 1):
                if stop_event and stop_event.is_set():
                    return
                fraction = step / steps
                try:
                    await target_frame.evaluate(
                        """(fraction) => {
                            const candidates = [
                                document.scrollingElement,
                                document.documentElement,
                                document.body,
                                ...Array.from(document.querySelectorAll("main, article, .page__inner, .content-container, [class*='scroll']"))
                            ].filter(Boolean);
                            let best = document.scrollingElement || document.documentElement || document.body;
                            let maxScrollable = 0;
                            for (const el of candidates) {
                                const s = (el.scrollHeight || 0) - (el.clientHeight || 0);
                                if (s > maxScrollable) {
                                    maxScrollable = s;
                                    best = el;
                                }
                            }
                            if (best) {
                                best.scrollTo({
                                    top: Math.floor(maxScrollable * fraction),
                                    behavior: "smooth"
                                });
                            }
                        }""",
                        fraction,
                    )
                except PlaywrightError:
                    break
                await human_delay(0.25, 0.45, stop_event)

        # Also scroll every Adapt block-view / component__inner into view so IntersectionObserver fires.
        try:
            await target_frame.evaluate(
                """async () => {
                    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
                    const collect = (root, sel, out = []) => {
                        for (const el of root.querySelectorAll(sel)) out.push(el);
                        for (const n of root.querySelectorAll("*")) {
                            if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                        }
                        return out;
                    };
                    const blocks = collect(document, "block-view, .component__inner");
                    for (const blk of blocks) {
                        const rect = blk.getBoundingClientRect();
                        if (rect.height > 10 && rect.right > 0 && rect.left < window.innerWidth) {
                            blk.scrollIntoView({ block: "center", behavior: "instant" });
                            await sleep(160);
                        }
                    }
                }"""
            )
        except PlaywrightError:
            pass

        await human_delay(
            self.config.timing.reading_wait_min,
            self.config.timing.reading_wait_max,
            stop_event,
        )

    async def find_next_button(self, page: Page) -> Locator | None:
        """Locate an enabled, visible Next/Forward module navigation button."""
        frames = self.iter_frames(page)
        # Prefer top-level shell first for module navigation, then child iframes.
        ordered_frames = (
            [page.main_frame] + [f for f in frames if f != page.main_frame]
            if not page.main_frame.is_detached()
            else frames
        )

        for frame in ordered_frames:
            for selector in self.config.selectors.next_module_selectors:
                try:
                    loc = frame.locator(selector)
                    count = await loc.count()
                    for idx in range(min(count, 5)):
                        candidate = loc.nth(idx)
                        if not await candidate.is_visible():
                            continue
                        if await self._is_disabled(candidate):
                            continue
                        label = (
                            (await candidate.inner_text() or "")
                            + " "
                            + (await candidate.get_attribute("aria-label") or "")
                        ).lower()
                        if "next question" in label or "next item" in label:
                            continue
                        return candidate
                except PlaywrightError:
                    continue
        return None

    async def _is_disabled(self, locator: Locator) -> bool:
        try:
            if await locator.is_disabled():
                return True
            aria_disabled = (await locator.get_attribute("aria-disabled") or "").lower()
            if aria_disabled == "true":
                return True
            classes = (await locator.get_attribute("class") or "").lower()
            if "disabled" in classes or "is-disabled" in classes:
                return True
        except PlaywrightError:
            return True
        return False

    async def click_next_module(
        self,
        page: Page,
        stop_event: asyncio.Event | None = None,
    ) -> bool:
        """Click the module Next/Continue button with human-like delay."""
        next_btn = await self.find_next_button(page)
        if next_btn is None:
            return False

        await human_delay(
            self.config.timing.min_action_delay,
            self.config.timing.max_action_delay,
            stop_event,
        )
        if stop_event and stop_event.is_set():
            return False

        try:
            await next_btn.scroll_into_view_if_needed()
        except PlaywrightError:
            pass

        await next_btn.click(timeout=10000)
        await human_delay(
            self.config.timing.min_action_delay,
            self.config.timing.max_action_delay,
            stop_event,
        )
        return True
