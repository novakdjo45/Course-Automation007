"""Centralized configuration, environment loading, and DOM selectors."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class TimingConfig:
    """Delays, timeouts, and retry settings."""

    min_action_delay: float = 1.5
    max_action_delay: float = 4.0
    reading_wait_min: float = 3.0
    reading_wait_max: float = 5.0
    video_end_buffer_min: float = 2.0
    video_end_buffer_max: float = 4.0
    video_playback_rate: float = field(
        default_factory=lambda: _get_float_env("VIDEO_PLAYBACK_RATE", 1.5)
    )
    video_seek_last_seconds: float = field(
        default_factory=lambda: _get_float_env("VIDEO_SEEK_LAST_SECONDS", 5.0)
    )
    video_metadata_timeout_s: float = 20.0
    video_stall_timeout_s: float = 45.0
    max_retries: int = field(default_factory=lambda: _get_int_env("MAX_RETRIES", 3))
    retry_base_delay: float = 2.0
    page_transition_timeout_s: float = 15.0


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider credentials and model settings."""

    provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).strip()
        or "https://api.openai.com/v1"
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        or "gpt-4o-mini"
    )
    temperature: float = 0.1
    max_tokens: int = 1024


@dataclass(frozen=True)
class SelectorConfig:
    """Prioritized selectors for NetAcad / SkillsForAll course players."""

    module_title_selectors: tuple[str, ...] = (
        "[data-testid='module-title']",
        ".course-header__title",
        ".page-title",
        ".module-title",
        ".breadcrumb li:last-child",
        "h1",
        "h2",
    )

    next_module_selectors: tuple[str, ...] = (
        "button[class*='moduleNavBtn'][class*='next']",
        "button[class*='next--']",
        "button[aria-label*='Next' i]",
        "a[aria-label*='Next' i]",
        "button[data-testid*='next' i]",
        "button.page-nav__next",
        "button.next-btn",
        "button:has-text('Next')",
        "a:has-text('Next')",
        "button:has-text('Continue')",
        "[role='button'][aria-label*='Next' i]",
        "button[title*='Next' i]",
        ".navigation-next",
    )

    pka_link_selectors: tuple[str, ...] = (
        "a[href$='.pka' i]",
        "a[href*='.pka?' i]",
        "a[href*='.pka' i]",
        "a[download$='.pka' i]",
        "button:has-text('.pka')",
    )

    pka_text_markers: tuple[str, ...] = (
        "packet tracer",
        ".pka",
        "download and complete",
        "packet tracer activity",
    )

    quiz_container_selectors: tuple[str, ...] = (
        ".mcq__widget",
        ".question-container",
        "[data-testid*='quiz' i]",
        "[data-testid*='question' i]",
        ".assessment-item",
        ".quiz-question",
        "form:has(input[type='radio'])",
        "form:has(input[type='checkbox'])",
        "[role='radiogroup']",
    )

    quiz_question_selectors: tuple[str, ...] = (
        ".mcq__body",
        ".mcq__prompt",
        ".question-stem",
        ".question-text",
        ".prompt",
        "legend",
        "h3",
        "h2",
        "p",
    )

    quiz_option_selectors: tuple[str, ...] = (
        ".mcq__item",
        ".mcq-item",
        "label.option",
        "label:has(input[type='radio'])",
        "label:has(input[type='checkbox'])",
        "[role='radio']",
        "[role='checkbox']",
        ".answer-option",
        ".choice-item",
    )

    quiz_submit_selectors: tuple[str, ...] = (
        "button.submit-button",
        "button:has-text('Check')",
        "button:has-text('Submit')",
        "button:has-text('Check Answer')",
        "button:has-text('Submit Answer')",
        "button[aria-label*='Check' i]",
        "button[aria-label*='Submit' i]",
        "button.buttons-action",
        "input[type='submit']",
    )

    quiz_next_question_selectors: tuple[str, ...] = (
        "button:has-text('Next Question')",
        "button:has-text('Next Item')",
        "button[aria-label*='Next Question' i]",
        "button.article__btn-arrow.is-right",
        ".quiz-next-btn",
    )


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    cdp_url: str = field(
        default_factory=lambda: os.getenv("CDP_URL", "http://localhost:9222").strip()
        or "http://localhost:9222"
    )
    target_url_keywords: tuple[str, ...] = (
        "netacad.com",
        "skillsforall.com",
        "cisco.com",
    )
    shutdown_hotkey: str = field(
        default_factory=lambda: os.getenv("SHUTDOWN_HOTKEY", "f9").strip().lower()
    )
    pause_on_pka: bool = field(
        default_factory=lambda: os.getenv("PAUSE_ON_PKA", "true").strip().lower()
        not in ("0", "false", "no")
    )
    progress_file: Path = PROJECT_ROOT / "progress.json"
    manual_labs_file: Path = PROJECT_ROOT / "manual_labs_todo.txt"
    timing: TimingConfig = field(default_factory=TimingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    selectors: SelectorConfig = field(default_factory=SelectorConfig)


def load_config() -> AppConfig:
    """Create and return a fresh AppConfig loaded from environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return AppConfig()
