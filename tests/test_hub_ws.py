"""Testes de integração HTTP + WebSocket do EyesHub."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from agente_olhos.config import AppConfig
from agente_olhos.hub import EyesHub
from agente_olhos.ws_transport import connect_ws


class TestHubIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        cfg = AppConfig()
        cfg.server.host = "127.0.0.1"
        cfg.server.port = 0  # porta efémera livre
        cfg.llm.memory_path = str(Path(self._tmp.name) / "memoria.json")
        self.hub = EyesHub(config=cfg)
        await self.hub.start()
        self.base_http = f"http://127.0.0.1:{self.hub.port}"
        self.base_ws = f"ws://127.0.0.1:{self.hub.port}"

    async def asyncTearDown(self) -> None:
        await self.hub.stop()
        self._tmp.cleanup()

    async def test_http_endpoints(self) -> None:
        def _get(path: str) -> tuple[int, str]:
            with urlopen(f"{self.base_http}{path}", timeout=3) as resp:
                return resp.status, resp.read().decode("utf-8")

        status_html, html = await asyncio.to_thread(_get, "/")
        self.assertEqual(status_html, 200)
        self.assertIn("eyesCanvas", html)

        status_health, health_raw = await asyncio.to_thread(_get, "/health")
        self.assertEqual(status_health, 200)
        health = json.loads(health_raw)
        self.assertEqual(health["status"], "ok")

        def _post_state() -> dict:
            req = Request(
                f"{self.base_http}/api/state",
                data=json.dumps({"estado": "feliz", "fala": "Olá!"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3) as resp:
                return json.loads(resp.read().decode("utf-8"))

        res = await asyncio.to_thread(_post_state)
        self.assertTrue(res["ok"])
        self.assertEqual(self.hub.state.estado, "feliz")

    async def test_ws_snapshot_broadcast_and_large_frame(self) -> None:
        async with connect_ws(self.base_ws) as viewer:
            snap = json.loads(await asyncio.wait_for(viewer.recv(), timeout=2.0))
            self.assertEqual(snap["type"], "snapshot")
            self.assertEqual(snap["estado"], "espera")

            # Consume telemetry update when viewer connected
            tel = json.loads(await asyncio.wait_for(viewer.recv(), timeout=2.0))
            self.assertEqual(tel["type"], "telemetry")

            async with connect_ws(self.base_ws) as sender:
                # Sender receives snapshot + telemetry
                _ = await asyncio.wait_for(sender.recv(), timeout=2.0)
                _ = await asyncio.wait_for(sender.recv(), timeout=2.0)
                # Viewer receives telemetry for sender joining
                _ = await asyncio.wait_for(viewer.recv(), timeout=2.0)

                # Ping/pong direto
                await sender.send(json.dumps({"type": "ping"}))
                pong = json.loads(await asyncio.wait_for(sender.recv(), timeout=2.0))
                self.assertEqual(pong["type"], "pong")

                # Mensagem grande (>126 bytes para testar header estendido RFC 6455)
                long_speech = "Olá " * 70
                await sender.send(
                    json.dumps({"type": "state", "estado": "falando", "fala": long_speech})
                )

                received = json.loads(await asyncio.wait_for(viewer.recv(), timeout=2.0))
                self.assertEqual(received["estado"], "falando")
                self.assertTrue(received["fala"].startswith("Olá"))

    async def test_restart_resets_session_history_and_eye_state(self) -> None:
        self.hub.ollama.memory.set_history(
            [{"role": "user", "content": "pergunta antes do reinício"}]
        )
        self.hub.state.estado = "falando"

        await self.hub.stop()
        await self.hub.start()

        self.assertEqual(self.hub.ollama.get_history(), [])
        self.assertEqual(self.hub.state.estado, "espera")

    async def test_stop_cancels_pending_websocket_chat(self) -> None:
        async def pending_chat(_question: str) -> dict[str, Any]:
            if not _question:
                raise AssertionError("A pergunta de teste não pode estar vazia")
            await asyncio.Future()
            return {"ok": True}

        with patch.object(self.hub, "_process_chat_question", pending_chat):
            self.hub._schedule_chat_question("pergunta pendente")
            await asyncio.sleep(0)
            self.assertEqual(len(self.hub._chat_tasks), 1)

            await self.hub.stop()

        self.assertEqual(self.hub._chat_tasks, set())


if __name__ == "__main__":
    unittest.main()
