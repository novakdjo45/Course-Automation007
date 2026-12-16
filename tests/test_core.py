"""Unit tests for config loading, quiz JSON parsing, option matching, and progress state."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config import load_config
from main import ProgressState, append_manual_lab, load_progress, save_progress
from quiz_solver import QuizOption, match_options, parse_quiz_solution_json


class TestNetAcadCore(unittest.TestCase):
    def test_parse_quiz_solution_clean_and_fenced(self) -> None:
        raw_clean = '{"selected_options": ["255.255.255.0"], "is_multi_select": false, "reasoning": "Standard /24 mask."}'
        sol1 = parse_quiz_solution_json(raw_clean)
        self.assertEqual(sol1.selected_options, ["255.255.255.0"])
        self.assertFalse(sol1.is_multi_select)

        raw_fenced = """```json
        {
          "selected_options": ["SSH", "HTTPS"],
          "is_multi_select": true,
          "reasoning": "Both encrypt traffic."
        }
        ```"""
        sol2 = parse_quiz_solution_json(raw_fenced)
        self.assertEqual(sol2.selected_options, ["SSH", "HTTPS"])
        self.assertTrue(sol2.is_multi_select)

    def test_match_options_exact_normalized_and_fuzzy(self) -> None:
        options = [
            QuizOption(index=0, text="192.168.1.1 /24", input_type="radio"),
            QuizOption(index=1, text="10.0.0.1 /8", input_type="radio"),
            QuizOption(index=2, text="Use show ip interface brief", input_type="radio"),
        ]
        exact = match_options(["10.0.0.1 /8"], options)
        self.assertEqual([o.index for o in exact], [1])

        norm = match_options(["  192.168.1.1   /24. "], options)
        self.assertEqual([o.index for o in norm], [0])

        fuzzy = match_options(["Use show ip int brief"], options)
        self.assertEqual([o.index for o in fuzzy], [2])

    def test_progress_and_manual_labs_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prog_path = tmp_dir / "progress.json"
            labs_path = tmp_dir / "manual_labs_todo.txt"

            state = ProgressState(
                completed_pages_count=3,
                quizzes_answered=2,
                videos_completed=1,
                last_module="1.2.3 Ethernet Switching",
            )
            save_progress(prog_path, state)
            loaded = load_progress(prog_path)
            self.assertEqual(loaded.completed_pages_count, 3)
            self.assertEqual(loaded.quizzes_answered, 2)
            self.assertEqual(loaded.last_module, "1.2.3 Ethernet Switching")

            self.assertTrue(append_manual_lab(labs_path, "Lab 1", "https://netacad.com/lab1"))
            self.assertFalse(append_manual_lab(labs_path, "Lab 1", "https://netacad.com/lab1"))
            self.assertTrue(append_manual_lab(labs_path, "Lab 2", "https://netacad.com/lab2"))
            lines = labs_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_config_loads_defaults(self) -> None:
        cfg = load_config()
        self.assertTrue(cfg.cdp_url.startswith("http"))
        self.assertGreaterEqual(cfg.timing.min_action_delay, 1.0)
        self.assertIn(cfg.llm.provider, ("gemini", "openai"))


if __name__ == "__main__":
    unittest.main()
