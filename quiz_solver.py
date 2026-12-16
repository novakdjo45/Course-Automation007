"""DOM extraction, LLM-backed MCQ solving, and quiz pagination automation."""

from __future__ import annotations

import asyncio
import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from playwright.async_api import Error as PlaywrightError, Frame, Locator
from pydantic import BaseModel, Field

from browser_controller import human_delay
from config import AppConfig


class QuizSolution(BaseModel):
    """Strict structured JSON schema expected from the LLM."""

    selected_options: list[str] = Field(
        ..., description="Exact option text(s) matching the DOM choices."
    )
    is_multi_select: bool = Field(
        ..., description="True when multiple checkboxes must be selected."
    )
    reasoning: str = Field(
        ..., description="Brief technical explanation for the chosen answer(s)."
    )


@dataclass
class QuizOption:
    """Represents a single selectable answer option extracted from the DOM."""

    index: int
    text: str
    input_type: str  # "radio" or "checkbox"
    selected: bool = False


@dataclass
class QuestionData:
    """Extracted quiz question context ready for LLM inference."""

    question_text: str
    options: list[QuizOption]
    is_multi_select: bool
    code_snippets: list[str] = field(default_factory=list)
    topology_descriptions: list[str] = field(default_factory=list)
    image_bytes: bytes | None = None


SYSTEM_PROMPT = """You are a Cisco Networking Academy (CCNA / Networking / Cybersecurity / IT) expert.
Analyze the multiple-choice question, any CLI/code snippets, and any topology descriptions carefully.
Respond ONLY with valid JSON matching this exact structure:
{
  "selected_options": ["exact option text"],
  "is_multi_select": false,
  "reasoning": "brief explanation"
}
Rules:
1. Every string in "selected_options" MUST copy the exact option text from the provided options list.
2. If the question is single-select (radio), return exactly 1 string in "selected_options" and set "is_multi_select": false.
3. If the question is multi-select (checkboxes or says 'Choose two/three'), return the required number of exact option strings and set "is_multi_select": true.
4. Keep "reasoning" concise (1-2 sentences)."""


def _normalize_text(text: str) -> str:
    """Normalize whitespace and casing for fallback option matching."""
    cleaned = re.sub(r"\s+", " ", text).strip().lower()
    return cleaned.strip(".,;:")


def parse_quiz_solution_json(raw_text: str) -> QuizSolution:
    """Parse raw LLM output (including optional markdown fences) into QuizSolution."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    data = json.loads(text.strip())
    return QuizSolution.model_validate(data)


def match_options(
    chosen_texts: list[str], available_options: list[QuizOption]
) -> list[QuizOption]:
    """Match LLM-selected strings to DOM QuizOption entries accurately."""
    matched: list[QuizOption] = []
    seen_indices: set[int] = set()
    normalized_map = {_normalize_text(opt.text): opt for opt in available_options}
    raw_texts = [opt.text for opt in available_options]

    for target in chosen_texts:
        # 1. Exact match
        exact = next((opt for opt in available_options if opt.text == target), None)
        if exact and exact.index not in seen_indices:
            matched.append(exact)
            seen_indices.add(exact.index)
            continue

        # 2. Normalized whitespace/case match
        norm_target = _normalize_text(target)
        norm_hit = normalized_map.get(norm_target)
        if norm_hit and norm_hit.index not in seen_indices:
            matched.append(norm_hit)
            seen_indices.add(norm_hit.index)
            continue

        # 3. Substring containment match (when one side includes option prefixes like "A. ")
        sub_hit = next(
            (
                opt
                for opt in available_options
                if opt.index not in seen_indices
                and (
                    norm_target in _normalize_text(opt.text)
                    or _normalize_text(opt.text) in norm_target
                )
                and len(norm_target) >= 3
            ),
            None,
        )
        if sub_hit:
            matched.append(sub_hit)
            seen_indices.add(sub_hit.index)
            continue

        # 4. Fuzzy match fallback
        close = difflib.get_close_matches(target, raw_texts, n=1, cutoff=0.6)
        if close:
            fuzzy_hit = next(
                (opt for opt in available_options if opt.text == close[0]), None
            )
            if fuzzy_hit and fuzzy_hit.index not in seen_indices:
                matched.append(fuzzy_hit)
                seen_indices.add(fuzzy_hit.index)

    return matched


class QuizSolver:
    """Extracts quiz questions from DOM/iframes, queries an LLM, and applies answers."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._gemini_client: genai.Client | None = None
        self._openai_client: AsyncOpenAI | None = None

    def _get_gemini_client(self) -> genai.Client:
        if not self.config.llm.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in .env while LLM_PROVIDER=gemini."
            )
        if self._gemini_client is None:
            self._gemini_client = genai.Client(api_key=self.config.llm.gemini_api_key)
        return self._gemini_client

    def _get_openai_client(self) -> AsyncOpenAI:
        if not self.config.llm.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set in .env while LLM_PROVIDER=openai."
            )
        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(
                api_key=self.config.llm.openai_api_key,
                base_url=self.config.llm.openai_base_url,
            )
        return self._openai_client

    def _build_user_prompt(self, question: QuestionData) -> str:
        parts = [f"Question:\n{question.question_text}"]
        if question.code_snippets:
            joined_code = "\n---\n".join(question.code_snippets)
            parts.append(f"CLI / Code Snippets:\n{joined_code}")
        if question.topology_descriptions:
            joined_topo = "\n".join(f"- {t}" for t in question.topology_descriptions)
            parts.append(f"Topology / Visual Context:\n{joined_topo}")
        mode = "Multi-select (checkbox)" if question.is_multi_select else "Single-select (radio)"
        parts.append(f"Selection Type: {mode}")
        options_block = "\n".join(
            f"{idx + 1}. {opt.text}" for idx, opt in enumerate(question.options)
        )
        parts.append(f"Options (copy exact text):\n{options_block}")
        return "\n\n".join(parts)

    async def solve_question_with_llm(self, question: QuestionData) -> QuizSolution:
        """Query the configured LLM with retry and return validated QuizSolution."""
        user_prompt = self._build_user_prompt(question)
        provider = self.config.llm.provider
        last_error: Exception | None = None

        for attempt in range(1, max(self.config.timing.max_retries, 5) + 1):
            try:
                if provider == "gemini":
                    raw = await self._query_gemini(user_prompt, question.image_bytes)
                elif provider == "openai":
                    raw = await self._query_openai(user_prompt)
                else:
                    raise ValueError(
                        f"Unsupported LLM_PROVIDER '{provider}'. Use 'gemini' or 'openai'."
                    )
                solution = parse_quiz_solution_json(raw)
                if not solution.selected_options:
                    raise ValueError("LLM returned an empty selected_options list.")
                return solution
            except Exception as exc:
                last_error = exc
                if attempt < max(self.config.timing.max_retries, 5):
                    backoff = self.config.timing.retry_base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(min(backoff, 15.0))

        raise RuntimeError(f"LLM quiz solving failed after retries: {last_error}")

    async def _query_gemini(
        self, user_prompt: str, image_bytes: bytes | None = None
    ) -> str:
        client = self._get_gemini_client()
        contents: Any = user_prompt
        if image_bytes:
            contents = [
                genai_types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                user_prompt,
            ]
        response = await client.aio.models.generate_content(
            model=self.config.llm.gemini_model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=self.config.llm.temperature,
                max_output_tokens=self.config.llm.max_tokens,
                response_mime_type="application/json",
                response_schema=QuizSolution,
            ),
        )
        return response.text or ""

    async def _query_openai(self, user_prompt: str) -> str:
        client = self._get_openai_client()
        response = await client.chat.completions.create(
            model=self.config.llm.openai_model,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def extract_question_data(self, frame: Frame) -> QuestionData | None:
        """Extract visible question text, code/topology context, and options from DOM."""
        try:
            payload = await frame.evaluate(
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

                    const collectNodes = (root, selector, out = []) => {
                        for (const el of root.querySelectorAll(selector)) {
                            out.push(el);
                        }
                        for (const node of root.querySelectorAll("*")) {
                            if (node.shadowRoot) {
                                collectNodes(node.shadowRoot, selector, out);
                            }
                        }
                        return out;
                    };

                    // Clear stale option indices from previous carousel slides so .first targets active slide.
                    for (const old of collectNodes(document, "[data-netacad-opt-idx]")) {
                        old.removeAttribute("data-netacad-opt-idx");
                    }

                    const cleanElementText = (rootEl) => {
                        if (!rootEl) return "";
                        const clone = rootEl.cloneNode(true);
                        for (const junk of clone.querySelectorAll("style, script, .aria-label")) {
                            junk.remove();
                        }
                        return (clone.innerText || clone.textContent || "").trim().replace(/\\s+/g, " ");
                    };

                    // First check for NetAcad Adapt <mcq-view> / <gmcq-view> web components in horizontal viewport.
                    // Skip ones already submitted/completed so stacked MCQs on one page all get answered.
                    const mcqViews = collectNodes(document, "mcq-view, gmcq-view").filter((v) => {
                        const rect = v.getBoundingClientRect();
                        const style = window.getComputedStyle(v);
                        if (style.display === 'none' || style.visibility === 'hidden') return false;
                        return rect.width > 0 && rect.height > 0 && rect.right > 0 && rect.left < window.innerWidth;
                    });
                    let searchScope = document;
                    let activeMcqView = null;
                    if (mcqViews.length > 0) {
                        const isMcqDone = (v) => {
                            if (v.classList.contains("is-complete") || v.classList.contains("is-submitted")) {
                                return true;
                            }
                            const sr = v.shadowRoot || v;
                            const inner = sr.querySelector(".mcq__inner, .gmcq__inner, .component__inner");
                            if (inner && (inner.classList.contains("is-complete") || inner.classList.contains("is-submitted"))) {
                                return true;
                            }
                            const btns = collectNodes(sr, "button.submit-button, button.buttons-action, button");
                            const hasSelected = collectNodes(sr, "[aria-checked='true'], input:checked").length > 0;
                            let hasActionBtn = false;
                            for (const submitBtn of btns) {
                                const btnText = (submitBtn.innerText || "").trim().toLowerCase();
                                if (!btnText.includes("submit") && !btnText.includes("check") && btnText !== "reset" && !btnText.includes("feedback")) {
                                    continue;
                                }
                                hasActionBtn = true;
                                const btnDis = submitBtn.disabled || submitBtn.classList.contains("is-disabled") ||
                                    (submitBtn.getAttribute("aria-disabled") || "").toLowerCase() === "true";
                                if ((btnDis && hasSelected) || btnText === "reset" || btnText.includes("feedback")) {
                                    return true;
                                }
                            }
                            if (!hasActionBtn && hasSelected) {
                                return true;
                            }
                            return false;
                        };
                        activeMcqView = mcqViews.find((v) => !isMcqDone(v)) || null;
                        if (!activeMcqView) {
                            return null;
                        }
                        activeMcqView.scrollIntoView({ block: "center", behavior: "instant" });
                        searchScope = activeMcqView.shadowRoot || activeMcqView;
                    }

                    const rawInputs = collectNodes(
                        searchScope,
                        "input[type='radio'], input[type='checkbox'], [role='radio'], [role='checkbox']"
                    );

                    const options = [];
                    const optionContainers = [];
                    const seenTexts = new Set();
                    let hasImageOptions = false;

                    for (const inp of rawInputs) {
                        if (inp.classList && inp.classList.contains("toggleTheme")) continue;
                        if (inp.closest(".theme-appearance, .dayNight")) continue;

                        const container =
                            inp.closest(".mcq__item, .gmcq__item, .mcq-item, label, .answer-option, .choice-item, [role='radio'], [role='checkbox']") ||
                            inp.parentElement;
                        if (!container || (!isVisible(inp) && !isVisible(container))) {
                            continue;
                        }

                        const innerTextEl = container.querySelector(".mcq__item-text-inner, .gmcq__item-text-inner") || container;
                        let text = cleanElementText(innerTextEl);
                        if (!text) {
                            const optImg = container.querySelector("img");
                            if (optImg) {
                                text = (optImg.getAttribute("alt") || optImg.getAttribute("aria-label") || optImg.getAttribute("title") || "").trim();
                            }
                        }
                        if (!text) {
                            hasImageOptions = true;
                            text = `Option ${options.length + 1}`;
                        }
                        if (seenTexts.has(text)) continue;
                        seenTexts.add(text);

                        const tagType = (inp.getAttribute("type") || inp.getAttribute("role") || "radio").toLowerCase();
                        const inputType = tagType.includes("checkbox") ? "checkbox" : "radio";
                        const selected = Boolean(
                            inp.checked ||
                            inp.getAttribute("aria-checked") === "true" ||
                            container.getAttribute("aria-checked") === "true"
                        );

                        const idx = options.length;
                        container.setAttribute("data-netacad-opt-idx", String(idx));

                        options.push({
                            index: idx,
                            text,
                            input_type: inputType,
                            selected
                        });
                        optionContainers.push(container);
                    }

                    if (options.length === 0) return null;

                    const promptParts = [];
                    const codeSnippets = [];
                    const topologyDescriptions = [];

                    const extractContextFromRoot = (root) => {
                        const promptSelectors = [
                            ".component__body-inner",
                            ".component__instruction-inner",
                            ".mcq__body",
                            ".mcq__prompt",
                            ".question-stem",
                            ".question-text",
                            ".prompt",
                            "legend",
                            "h1",
                            "h2",
                            "h3",
                            "p"
                        ];
                        for (const sel of promptSelectors) {
                            for (const el of root.querySelectorAll(sel)) {
                                if (!isVisible(el)) continue;
                                if (optionContainers.some((oc) => oc.contains(el) || el.contains(oc))) continue;
                                const txt = cleanElementText(el);
                                if (txt && !promptParts.includes(txt)) {
                                    promptParts.push(txt);
                                }
                            }
                            if (promptParts.length > 0) break;
                        }
                        for (const codeEl of root.querySelectorAll("pre, code, .terminal, .cli-output")) {
                            if (!isVisible(codeEl)) continue;
                            if (optionContainers.some((oc) => oc.contains(codeEl))) continue;
                            const txt = (codeEl.innerText || codeEl.textContent || "").trim();
                            if (txt && !codeSnippets.includes(txt)) {
                                codeSnippets.push(txt);
                            }
                        }
                        for (const imgEl of root.querySelectorAll("img, svg, figure")) {
                            if (!isVisible(imgEl)) continue;
                            const desc = (
                                imgEl.getAttribute("alt") ||
                                imgEl.getAttribute("aria-label") ||
                                imgEl.getAttribute("title") ||
                                ""
                            ).trim();
                            if (desc && !topologyDescriptions.includes(desc)) {
                                topologyDescriptions.push(desc);
                            }
                        }
                    };

                    if (activeMcqView) {
                        const bvList = collectNodes(searchScope, "base-view");
                        for (const bv of bvList) {
                            extractContextFromRoot(bv.shadowRoot || bv);
                        }
                        if (promptParts.length === 0) {
                            extractContextFromRoot(searchScope);
                        }
                    } else {
                        const firstOpt = optionContainers[0];
                        const questionContainer =
                            firstOpt.closest(".mcq__widget, .question-container, .assessment-item, .quiz-question, form, section, article") ||
                            document.body;
                        extractContextFromRoot(questionContainer);
                    }

                    const hasExhibitImage = collectNodes(searchScope, "img").some((img) => {
                        if (!isVisible(img)) return false;
                        const r = img.getBoundingClientRect();
                        return r.width >= 60 && r.height >= 40;
                    });
                    if (hasImageOptions) {
                        topologyDescriptions.push(
                            "Options are graphical images shown in the screenshot, labeled Option 1, Option 2, ... in reading order (left-to-right, top-to-bottom)."
                        );
                    }

                    return {
                        question_text: promptParts.join("\\n") || "Select the correct answer(s).",
                        code_snippets: codeSnippets,
                        topology_descriptions: topologyDescriptions,
                        options: options,
                        is_multi_select: options.some((o) => o.input_type === "checkbox"),
                        has_visuals: hasImageOptions || hasExhibitImage
                    };
                }"""
            )
        except PlaywrightError:
            return None

        if not payload or not payload.get("options"):
            return None

        image_bytes: bytes | None = None
        if payload.get("has_visuals"):
            try:
                image_bytes = await frame.page.screenshot(type="jpeg", quality=80)
            except PlaywrightError:
                image_bytes = None

        return QuestionData(
            question_text=payload["question_text"],
            code_snippets=payload.get("code_snippets", []),
            topology_descriptions=payload.get("topology_descriptions", []),
            options=[QuizOption(**opt) for opt in payload["options"]],
            is_multi_select=bool(payload.get("is_multi_select")),
            image_bytes=image_bytes,
        )

    async def _click_first_enabled(
        self, frame: Frame, selectors: tuple[str, ...]
    ) -> Locator | None:
        for selector in selectors:
            try:
                loc = frame.locator(selector).first
                if await loc.count() == 0 or not await loc.is_visible():
                    continue
                if await loc.is_disabled():
                    continue
                aria_dis = (await loc.get_attribute("aria-disabled") or "").lower()
                if aria_dis == "true":
                    continue
                classes = (await loc.get_attribute("class") or "").lower()
                if "is-disabled" in classes or "disabled" in classes.split():
                    continue
                return loc
            except PlaywrightError:
                continue
        return None

    async def _dismiss_notify_overlay(self, frame: Frame) -> None:
        """Close any Adapt <notify-view> feedback popup that could intercept clicks."""
        try:
            await frame.evaluate(
                """() => {
                    const collect = (root, sel, out = []) => {
                        for (const el of root.querySelectorAll(sel)) out.push(el);
                        for (const n of root.querySelectorAll("*")) {
                            if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                        }
                        return out;
                    };
                    for (const nv of collect(document, "notify-view")) {
                        const sr = nv.shadowRoot || nv;
                        for (const btn of sr.querySelectorAll("button.notify__close-btn, button[aria-label*='Close' i], .notify__btn, button")) {
                            const r = btn.getBoundingClientRect();
                            if (r.width > 0 && r.height > 0) {
                                btn.click();
                            }
                        }
                    }
                }"""
            )
        except PlaywrightError:
            pass

    async def _click_active_mcq_submit(self, frame: Frame) -> bool:
        """Click an enabled Submit/Check button inside the active viewport MCQ or frame."""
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
                        const inViewport = (el) => {
                            const r = el.getBoundingClientRect();
                            const s = window.getComputedStyle(el);
                            return s.display !== "none" && s.visibility !== "hidden" &&
                                r.width > 0 && r.height > 0 && r.right > 0 && r.left < window.innerWidth;
                        };
                        const isEnabled = (btn) => {
                            if (btn.disabled) return false;
                            if ((btn.getAttribute("aria-disabled") || "").toLowerCase() === "true") return false;
                            const cls = String(btn.className || "").toLowerCase();
                            if (cls.includes("is-disabled") || cls.split(/\\s+/).includes("disabled")) return false;
                            return true;
                        };

                        // Prefer Submit button inside an unsubmitted visible <mcq-view> (piercing <buttons-view>.shadowRoot)
                        for (const mv of collect(document, "mcq-view, gmcq-view")) {
                            if (!inViewport(mv)) continue;
                            if (mv.classList.contains("is-complete") || mv.classList.contains("is-submitted")) continue;
                            const sr = mv.shadowRoot || mv;
                            const inner = sr.querySelector(".mcq__inner, .gmcq__inner, .component__inner");
                            if (inner && (inner.classList.contains("is-complete") || inner.classList.contains("is-submitted"))) continue;
                            for (const btn of collect(sr, "button.buttons-action, button.submit-button, button")) {
                                const txt = (btn.innerText || btn.getAttribute("aria-label") || "").trim().toLowerCase();
                                if ((txt.includes("submit") || txt.includes("check")) && isEnabled(btn)) {
                                    btn.scrollIntoView({ block: "center", behavior: "instant" });
                                    btn.click();
                                    return true;
                                }
                            }
                        }

                        // Fallback: frame-level submit button (e.g., Assessment carousel Submit)
                        for (const btn of collect(document, "button.submit-button, button.buttons-action, button, input[type='submit']")) {
                            const txt = (btn.innerText || btn.value || btn.getAttribute("aria-label") || "").trim().toLowerCase();
                            if ((txt === "submit" || txt === "check" || txt.includes("submit answer") || txt.includes("check answer")) &&
                                inViewport(btn) && isEnabled(btn)) {
                                btn.scrollIntoView({ block: "center", behavior: "instant" });
                                btn.click();
                                return true;
                            }
                        }
                        return false;
                    }"""
                )
            )
            if clicked:
                return True
        except PlaywrightError:
            pass

        submit_btn = await self._click_first_enabled(
            frame, self.config.selectors.quiz_submit_selectors
        )
        if submit_btn is not None:
            try:
                await submit_btn.click(timeout=8000)
                return True
            except PlaywrightError:
                return False
        return False

    async def _get_carousel_block_count(self, frame: Frame) -> int:
        try:
            return int(
                await frame.evaluate(
                    """() => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        return collect(document, "button.block-button").length;
                    }"""
                )
            )
        except PlaywrightError:
            return 0

    async def _select_carousel_block(self, frame: Frame, index: int) -> bool:
        try:
            return bool(
                await frame.evaluate(
                    """(idx) => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        const blocks = collect(document, "button.block-button");
                        if (idx >= 0 && idx < blocks.length) {
                            blocks[idx].scrollIntoView({ block: "center", behavior: "instant" });
                            blocks[idx].click();
                            return true;
                        }
                        return false;
                    }""",
                    index,
                )
            )
        except PlaywrightError:
            return False

    async def _solve_object_matching_if_present(
        self,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
        on_quiz_update: Callable[[str, str, str], None] | None = None,
    ) -> int:
        """Solve Adapt objectmatching (category <-> option) widgets if visible in viewport."""
        try:
            data = await frame.evaluate(
                """() => {
                    const collect = (root, sel, out = []) => {
                        for (const el of root.querySelectorAll(sel)) out.push(el);
                        for (const n of root.querySelectorAll("*")) {
                            if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                        }
                        return out;
                    };
                    const inViewport = (el) => {
                        const r = el.getBoundingClientRect();
                        const s = window.getComputedStyle(el);
                        return s.display !== "none" && s.visibility !== "hidden" &&
                            r.width > 0 && r.height > 0 && r.right > 0 && r.left < window.innerWidth;
                    };
                    const cats = collect(document, ".objectmatching-category-item").filter(inViewport);
                    const opts = collect(document, ".objectmatching-option-item").filter(inViewport);
                    if (cats.length === 0 || opts.length === 0) return null;
                    cats.forEach((el, i) => el.setAttribute("data-netacad-cat-idx", String(i)));
                    opts.forEach((el, i) => el.setAttribute("data-netacad-mopt-idx", String(i)));
                    return {
                        categories: cats.map((el, i) => ({ index: i, text: (el.innerText || "").trim().replace(/\\s+/g, " ") })),
                        options: opts.map((el, i) => ({ index: i, text: (el.innerText || "").trim().replace(/\\s+/g, " ") }))
                    };
                }"""
            )
        except PlaywrightError:
            return 0

        if not data:
            return 0

        cats = data["categories"]
        opts = data["options"]
        # Query LLM using each category as a separate MCQ over the available options.
        answered_pairs = 0
        opt_objs = [
            QuizOption(index=o["index"], text=o["text"], input_type="radio")
            for o in opts
        ]
        for cat in cats:
            if stop_event and stop_event.is_set():
                break
            q = QuestionData(
                question_text=f"Match the correct term/option to this description:\n{cat['text']}",
                options=opt_objs,
                is_multi_select=False,
            )
            try:
                sol = await self.solve_question_with_llm(q)
                matched = match_options(sol.selected_options, opt_objs)
                if matched:
                    chosen = matched[0]
                    await frame.evaluate(
                        """({ cIdx, oIdx }) => {
                            const collect = (root, sel, out = []) => {
                                for (const el of root.querySelectorAll(sel)) out.push(el);
                                for (const n of root.querySelectorAll("*")) {
                                    if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                                }
                                return out;
                            };
                            const c = collect(document, `[data-netacad-cat-idx='${cIdx}']`)[0];
                            const o = collect(document, `[data-netacad-mopt-idx='${oIdx}']`)[0];
                            if (c && o) {
                                c.click();
                                o.click();
                            }
                        }""",
                        {"cIdx": cat["index"], "oIdx": chosen.index},
                    )
                    answered_pairs += 1
                    if on_quiz_update:
                        on_quiz_update(cat["text"], chosen.text, sol.reasoning)
                    await human_delay(0.4, 0.8, stop_event)
            except Exception:
                continue
        return 1 if answered_pairs > 0 else 0

    async def solve_survey_widgets(
        self,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> int:
        """Complete Adapt <likert-view> and <surveyrating-view> survey widgets if present."""
        if frame.is_detached():
            return 0
        try:
            acted = int(
                await frame.evaluate(
                    """() => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        let count = 0;

                        // 1. Likert matrix rows (pick 'Quite a bit' / 2nd option per row if none checked)
                        for (const lk of collect(document, "likert-view")) {
                            if (lk.classList.contains("is-complete") || lk.classList.contains("is-submitted")) continue;
                            const sr = lk.shadowRoot || lk;
                            const rows = sr.querySelectorAll("tr, .likert__item, .likert-item, [role='radiogroup']");
                            if (rows.length > 0) {
                                for (const row of rows) {
                                    const radios = Array.from(row.querySelectorAll("button[role='radio'], [role='radio'], input[type='radio']"));
                                    if (radios.length === 0) continue;
                                    const anyChecked = radios.some(r => r.checked || r.getAttribute("aria-checked") === "true");
                                    if (!anyChecked) {
                                        const pick = radios.find(r => (r.getAttribute("value") || r.getAttribute("aria-label") || "").toLowerCase().includes("quite")) || radios[Math.min(1, radios.length - 1)];
                                        pick.scrollIntoView({ block: "center", behavior: "instant" });
                                        pick.click();
                                        count += 1;
                                    }
                                }
                            } else {
                                // Fallback: chunk flat buttons in groups of 6
                                const btns = Array.from(sr.querySelectorAll("button[role='radio']"));
                                for (let i = 0; i < btns.length; i += 6) {
                                    const group = btns.slice(i, i + 6);
                                    const anyChecked = group.some(b => b.getAttribute("aria-checked") === "true");
                                    if (!anyChecked && group.length > 1) {
                                        group[1].scrollIntoView({ block: "center", behavior: "instant" });
                                        group[1].click();
                                        count += 1;
                                    }
                                }
                            }
                        }

                        // 2. Survey rating 0-10 scale (pick '8' or '9')
                        for (const sv of collect(document, "surveyrating-view")) {
                            if (sv.classList.contains("is-complete") || sv.classList.contains("is-submitted")) continue;
                            const sr = sv.shadowRoot || sv;
                            const items = Array.from(sr.querySelectorAll("[role='radio'], input[type='radio']"));
                            const anyChecked = items.some(r => r.checked || r.getAttribute("aria-checked") === "true");
                            if (!anyChecked && items.length > 0) {
                                const pick = items.find(r => (r.innerText || r.textContent || "").trim() === "9")
                                    || items[Math.max(0, items.length - 2)];
                                const clickable = pick.querySelector("label, input") || pick;
                                clickable.scrollIntoView({ block: "center", behavior: "instant" });
                                clickable.click();
                                count += 1;
                            }
                        }

                        return count;
                    }"""
                )
            )
        except PlaywrightError:
            return 0

        if acted > 0:
            if on_log:
                on_log(f"Completed {acted} survey rating/likert selection(s).")
            await human_delay(0.8, 1.5, stop_event)
        return acted

    async def _get_active_carousel_index(self, frame: Frame) -> int:
        try:
            return int(
                await frame.evaluate(
                    """() => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        const blocks = collect(document, "button.block-button");
                        return blocks.findIndex((b) => String(b.className || "").includes("active-block"));
                    }"""
                )
            )
        except PlaywrightError:
            return -1

    async def _is_carousel_widget_ready(self, frame: Frame) -> bool:
        """Return True once the slid-in assessment block has rendered an MCQ or matching widget."""
        try:
            return bool(
                await frame.evaluate(
                    """() => {
                        const collect = (root, sel, out = []) => {
                            for (const el of root.querySelectorAll(sel)) out.push(el);
                            for (const n of root.querySelectorAll("*")) {
                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                            }
                            return out;
                        };
                        const inView = (el) => {
                            const r = el.getBoundingClientRect();
                            const s = window.getComputedStyle(el);
                            return s.display !== "none" && s.visibility !== "hidden" &&
                                r.width > 0 && r.height > 0 && r.right > 20 && r.left < window.innerWidth - 20;
                        };
                        if (collect(document, ".objectmatching-category-item").some(inView)) {
                            return true;
                        }
                        for (const mv of collect(document, "mcq-view, gmcq-view")) {
                            if (!inView(mv)) continue;
                            const sr = mv.shadowRoot || mv;
                            if (collect(sr, "input[type='radio'], input[type='checkbox'], [role='radio'], [role='checkbox']").length > 0) {
                                return true;
                            }
                        }
                        return false;
                    }"""
                )
            )
        except PlaywrightError:
            return False

    async def _wait_for_carousel_advance(
        self,
        frame: Frame,
        prev_count: int,
        visited_blocks: set[int],
        stop_event: asyncio.Event | None = None,
        timeout_s: float = 10.0,
    ) -> tuple[int, int]:
        """Poll until the assessment carousel advances and the new slide widget is rendered in viewport."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        advanced = False
        while asyncio.get_running_loop().time() < deadline:
            if (stop_event and stop_event.is_set()) or frame.is_detached():
                break
            new_active = await self._get_active_carousel_index(frame)
            new_count = await self._get_carousel_block_count(frame)
            if (new_active >= 0 and new_active not in visited_blocks) or new_count > prev_count:
                advanced = True
            if advanced and await self._is_carousel_widget_ready(frame):
                return new_active, new_count
            await asyncio.sleep(0.35)
        return (
            await self._get_active_carousel_index(frame),
            await self._get_carousel_block_count(frame),
        )

    async def solve_quiz_in_frame(
        self,
        frame: Frame,
        stop_event: asyncio.Event | None = None,
        on_quiz_update: Callable[[str, str, str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> int:
        """Solve inline MCQs, fixed carousels, and adaptive Quizzes / Checkpoint Exams."""
        questions_answered = 0
        block_count = await self._get_carousel_block_count(frame)

        # Case 1: Assessment carousel (dynamic adaptive Q1->Q2->... or fixed Q1..Qn strip)
        if block_count > 0:
            visited_blocks: set[int] = set()
            answered_signatures: set[str] = set()
            start_active = await self._get_active_carousel_index(frame)
            if start_active > 0:
                # Resume mid-exam without re-scanning earlier answered slides first.
                visited_blocks.update(range(start_active))

            for _ in range(120):
                if (stop_event and stop_event.is_set()) or frame.is_detached():
                    break

                active_idx = await self._get_active_carousel_index(frame)
                if active_idx >= 0:
                    visited_blocks.add(active_idx)

                matched_count = await self._solve_object_matching_if_present(
                    frame, stop_event, on_quiz_update
                )
                if matched_count > 0:
                    questions_answered += matched_count
                    await human_delay(0.3, 0.6, stop_event)
                    await self._click_active_mcq_submit(frame)
                    new_active, new_count = await self._wait_for_carousel_advance(
                        frame, block_count, visited_blocks, stop_event
                    )
                    if new_active >= 0 and new_active not in visited_blocks:
                        block_count = max(block_count, new_count)
                        continue
                    if new_count > block_count:
                        block_count = new_count
                        await self._select_carousel_block(frame, new_count - 1)
                        await human_delay(0.3, 0.6, stop_event)
                        continue

                question = await self.extract_question_data(frame)
                if question is not None:
                    sig = f"{question.question_text}|{'|'.join(o.text for o in question.options)}"
                    if sig not in answered_signatures:
                        answered_signatures.add(sig)
                        solution = await self.solve_question_with_llm(question)
                        matched = match_options(solution.selected_options, question.options)
                        if not matched:
                            matched = [question.options[0]]
                        if not question.is_multi_select and len(matched) > 1:
                            matched = [matched[0]]

                        chosen_summary = "; ".join(opt.text for opt in matched)
                        if on_quiz_update:
                            on_quiz_update(
                                question.question_text, chosen_summary, solution.reasoning
                            )

                        for opt in matched:
                            if stop_event and stop_event.is_set():
                                return questions_answered
                            if opt.selected:
                                continue
                            target = frame.locator(f"[data-netacad-opt-idx='{opt.index}']").first
                            try:
                                await target.scroll_into_view_if_needed()
                                await human_delay(0.2, 0.45, stop_event)
                                await target.click(timeout=5000)
                            except PlaywrightError:
                                if on_log:
                                    on_log(f"Option click fallback ({opt.text}): using JS click")
                                await frame.evaluate(
                                    """(optIdx) => {
                                        const collect = (root, sel, out = []) => {
                                            for (const el of root.querySelectorAll(sel)) out.push(el);
                                            for (const n of root.querySelectorAll("*")) {
                                                if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                                            }
                                            return out;
                                        };
                                        const el = collect(document, `[data-netacad-opt-idx='${optIdx}']`)[0];
                                        if (el) {
                                            el.scrollIntoView({ block: 'center', behavior: 'instant' });
                                            const lbl = el.querySelector('label, input') || el;
                                            lbl.click();
                                        }
                                    }""",
                                    opt.index,
                                )

                        await human_delay(0.25, 0.5, stop_event)
                        await self._click_active_mcq_submit(frame)
                        questions_answered += 1
                        new_active, new_count = await self._wait_for_carousel_advance(
                            frame, block_count, visited_blocks, stop_event
                        )
                        if new_active >= 0 and new_active not in visited_blocks:
                            block_count = max(block_count, new_count)
                            continue
                        if new_count > block_count:
                            block_count = new_count
                            await self._select_carousel_block(frame, new_count - 1)
                            await human_delay(0.3, 0.6, stop_event)
                            continue

                # If current slide was already done/answered, check any unvisited block-button.
                block_count = await self._get_carousel_block_count(frame)
                next_unvisited = next(
                    (i for i in range(block_count) if i not in visited_blocks), None
                )
                if next_unvisited is not None:
                    await self._select_carousel_block(frame, next_unvisited)
                    await human_delay(0.4, 0.7, stop_event)
                    continue

                # All blocks visited/answered: click overall/next Submit and check if adaptive exam appends Q(n+1).
                if await self._click_active_mcq_submit(frame):
                    new_active, new_count = await self._wait_for_carousel_advance(
                        frame, block_count, visited_blocks, stop_event
                    )
                    appended = new_count > block_count
                    moved_new = new_active >= 0 and new_active not in visited_blocks
                    if appended or moved_new:
                        block_count = max(block_count, new_count)
                        if appended and not moved_new:
                            await self._select_carousel_block(frame, new_count - 1)
                        continue
                    if on_log:
                        on_log("Submitted assessment/quiz answers.")
                    await human_delay(1.0, 1.8, stop_event)
                break

            return questions_answered

        # Case 2: Stacked inline MCQs or paginated non-carousel quizzes
        previous_signature = ""
        for _ in range(50):
            if stop_event and stop_event.is_set():
                break
            if frame.is_detached():
                break

            question = await self.extract_question_data(frame)
            if question is None:
                break

            signature = f"{question.question_text}|{'|'.join(o.text for o in question.options)}"
            if signature == previous_signature:
                break
            previous_signature = signature

            solution = await self.solve_question_with_llm(question)
            matched = match_options(solution.selected_options, question.options)
            if not matched:
                if on_log:
                    on_log(
                        f"Could not match LLM answer {solution.selected_options} to DOM options; falling back to first option."
                    )
                matched = [question.options[0]]

            if not question.is_multi_select and len(matched) > 1:
                matched = [matched[0]]

            chosen_summary = "; ".join(opt.text for opt in matched)
            if on_quiz_update:
                on_quiz_update(question.question_text, chosen_summary, solution.reasoning)

            for opt in matched:
                if stop_event and stop_event.is_set():
                    return questions_answered
                if opt.selected:
                    continue
                target = frame.locator(f"[data-netacad-opt-idx='{opt.index}']").first
                try:
                    await self._dismiss_notify_overlay(frame)
                    await target.scroll_into_view_if_needed()
                    await human_delay(
                        self.config.timing.min_action_delay,
                        self.config.timing.max_action_delay,
                        stop_event,
                    )
                    await target.click(timeout=5000)
                except PlaywrightError:
                    if on_log:
                        on_log(f"Option click fallback ({opt.text}): using JS click")
                    await frame.evaluate(
                        """(optIdx) => {
                            const collect = (root, sel, out = []) => {
                                for (const el of root.querySelectorAll(sel)) out.push(el);
                                for (const n of root.querySelectorAll("*")) {
                                    if (n.shadowRoot) collect(n.shadowRoot, sel, out);
                                }
                                return out;
                            };
                            const el = collect(document, `[data-netacad-opt-idx='${optIdx}']`)[0];
                            if (el) {
                                el.scrollIntoView({ block: 'center', behavior: 'instant' });
                                const lbl = el.querySelector('label, input') || el;
                                lbl.click();
                            }
                        }""",
                        opt.index,
                    )

            await human_delay(
                self.config.timing.min_action_delay,
                self.config.timing.max_action_delay,
                stop_event,
            )
            await self._click_active_mcq_submit(frame)
            await asyncio.sleep(0.5)
            await self._dismiss_notify_overlay(frame)
            questions_answered += 1

            await human_delay(
                self.config.timing.min_action_delay,
                self.config.timing.max_action_delay,
                stop_event,
            )

            next_q_btn = await self._click_first_enabled(
                frame, self.config.selectors.quiz_next_question_selectors
            )
            if next_q_btn is not None:
                try:
                    await next_q_btn.click(timeout=8000)
                    await human_delay(
                        self.config.timing.min_action_delay,
                        self.config.timing.max_action_delay,
                        stop_event,
                    )
                    continue
                except PlaywrightError:
                    break
            # Continue loop so any remaining stacked <mcq-view> on the same page are solved.

        return questions_answered
