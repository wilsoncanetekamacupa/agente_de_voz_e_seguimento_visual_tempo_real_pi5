"""Testes para configuração centralizada (TOML + variáveis de ambiente)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agente_olhos.config import load_config


class TestConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = load_config(Path("/nonexistent/config.toml"))
            self.assertEqual(cfg.server.port, 8765)
            self.assertEqual(cfg.server.ws_url, "ws://localhost:8765")
            self.assertEqual(cfg.vision.mode, "hybrid")
            self.assertEqual(cfg.llm.model, "llama3.2:3b")
            self.assertEqual(cfg.ui.default_theme, "minion")

    def test_toml_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "config.toml"
            toml_path.write_text(
                '[server]\nport = 9001\n[ui]\ndefault_theme = "cyber"\n[vision]\nmirror = false\n',
                encoding="utf-8",
            )
            env = {
                "AGENTE_PORT": "9123",
                "AGENTE_OLLAMA_MODEL": "llama3.1:8b",
            }
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config(toml_path)
                self.assertEqual(cfg.server.port, 9123)
                self.assertEqual(cfg.server.ws_url, "ws://localhost:9123")
                self.assertEqual(cfg.ui.default_theme, "cyber")
                self.assertFalse(cfg.vision.mirror)
                self.assertEqual(cfg.llm.model, "llama3.1:8b")

    def test_example_config_contains_latency_tuning(self) -> None:
        example = Path(__file__).resolve().parent.parent / "config.example.toml"
        with patch.dict(os.environ, {}, clear=True):
            cfg = load_config(example)

        self.assertEqual(cfg.voice.whisper_beam_size, 1)
        self.assertEqual(cfg.voice.whisper_threads, 2)
        self.assertEqual(cfg.voice.silence_seconds, 0.65)
        self.assertEqual(cfg.llm.keep_alive, "30m")
        self.assertEqual(cfg.llm.num_ctx, 2048)
        self.assertEqual(cfg.llm.num_predict, 96)


if __name__ == "__main__":
    unittest.main()
