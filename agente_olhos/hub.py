"""Hub central WebSocket + HTTP para coordenação de estado, UI e chat."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from agente_olhos.config import AppConfig, PROJECT_ROOT, load_config
from agente_olhos.llm import OllamaClient
from agente_olhos.protocol import EyeState, normalize_and_apply
from agente_olhos.ws_transport import (
    DualServer,
    WebSocketClosed,
    WebSocketPeer,
    guess_static_file,
)


logger = logging.getLogger("agente_olhos.hub")


class EyesHub:
    """Gere ligações WebSocket, estado partilhado, servidor HTTP e ponte de chat."""

    def __init__(
        self,
        config: AppConfig | None = None,
        static_root: Path | None = None,
    ) -> None:
        self.config = config or load_config()
        self.static_root = static_root or PROJECT_ROOT
        self.state = EyeState(tema=self.config.ui.default_theme)
        self.clients: set[WebSocketPeer] = set()
        self.ollama = OllamaClient(self.config.llm)
        self._chat_lock = asyncio.Lock()
        self._chat_tasks: set[asyncio.Task[dict[str, Any]]] = set()
        self._server: DualServer | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None

    @property
    def port(self) -> int:
        if self._server is not None:
            return self._server.bound_port
        return self.config.server.port

    async def start(self) -> None:
        self.state = EyeState(tema=self.config.ui.default_theme)
        self.ollama.clear_history()
        self._server = DualServer(
            self.config.server.host,
            self.config.server.port,
            ws_handler=self._handle_ws,
            http_handler=self._handle_http,
            max_payload=self.config.server.max_payload_bytes,
        )
        await self._server.start()
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info(
            "Servidor ativo em http://%s:%s (HTTP + WebSocket)",
            self.config.server.host,
            self.port,
        )

    async def stop(self) -> None:
        chat_tasks = list(self._chat_tasks)
        for task in chat_tasks:
            task.cancel()
        if chat_tasks:
            await asyncio.gather(*chat_tasks, return_exceptions=True)
        self._chat_tasks.clear()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        for client in list(self.clients):
            await client.close()
        self.clients.clear()
        if self._server is not None:
            await self._server.stop()
            self._server = None

    def _schedule_chat_question(self, pergunta: str) -> None:
        task = asyncio.create_task(self._process_chat_question(pergunta))
        self._chat_tasks.add(task)

        def _discard_task(done_task: asyncio.Task[dict[str, Any]]) -> None:
            self._chat_tasks.discard(done_task)
            if done_task.cancelled():
                return
            error = done_task.exception()
            if error is not None:
                logger.error(
                    "Erro não tratado numa tarefa de chat",
                    exc_info=(type(error), error, error.__traceback__),
                )

        task.add_done_callback(_discard_task)

    async def broadcast(
        self, payload: dict[str, Any], *, exclude: WebSocketPeer | None = None
    ) -> None:
        if not self.clients:
            return
        text = json.dumps(payload, ensure_ascii=False)
        stale: list[WebSocketPeer] = []

        async def _send_one(peer: WebSocketPeer) -> None:
            try:
                await peer.send(text)
            except (WebSocketClosed, OSError):
                stale.append(peer)

        targets = [c for c in list(self.clients) if c is not exclude]
        if targets:
            await asyncio.gather(*(_send_one(c) for c in targets))

        for peer in stale:
            self.clients.discard(peer)
        self.state.clientes_ativos = len(self.clients)

    async def _broadcast_telemetry(self) -> None:
        await self.broadcast(
            {
                "type": "telemetry",
                "clientes_ativos": len(self.clients),
                "ts": round(time.time(), 3),
            }
        )

    async def _heartbeat_loop(self) -> None:
        interval = max(5.0, self.config.server.heartbeat_interval)
        while True:
            await asyncio.sleep(interval)
            for peer in list(self.clients):
                if peer.closed:
                    self.clients.discard(peer)
                else:
                    await peer.ping()
            self.state.clientes_ativos = len(self.clients)

    async def _process_chat_question(self, pergunta: str) -> dict[str, Any]:
        async with self._chat_lock:
            self.ollama.memory.load()
            pergunta_limpa = self.ollama.memory.apply_corrections(pergunta)

            local_intent = self.ollama.memory.try_handle_intent(pergunta_limpa)
            if local_intent is not None:
                resposta = local_intent["fala"]
                s_update = normalize_and_apply(
                    self.state,
                    {
                        "type": "state",
                        "estado": local_intent.get("estado", "feliz"),
                        "fala": resposta,
                        "tema": local_intent.get("tema"),
                        "origem": "web",
                    },
                )
                if s_update:
                    await self.broadcast(s_update)
                await asyncio.sleep(min(4.0, max(1.4, len(resposta) * 0.045)))
                e_update = normalize_and_apply(
                    self.state,
                    {
                        "type": "state",
                        "estado": "espera",
                        "fala": resposta,
                        "piscar": True,
                        "origem": "web",
                    },
                )
                if e_update:
                    await self.broadcast(e_update)
                return {"ok": True, "resposta": resposta}

            p_update = normalize_and_apply(
                self.state,
                {
                    "type": "state",
                    "estado": "pensando",
                    "fala": pergunta_limpa,
                    "origem": "web",
                },
            )
            if p_update:
                await self.broadcast(p_update)

            try:
                resposta = await asyncio.to_thread(self.ollama.chat, pergunta_limpa)
                if not resposta:
                    resposta = "Não obtive resposta do modelo."
                s_update = normalize_and_apply(
                    self.state,
                    {
                        "type": "state",
                        "estado": "falando",
                        "fala": resposta,
                        "origem": "web",
                    },
                )
                if s_update:
                    await self.broadcast(s_update)

                # Mantém estado falando proporcional ao tamanho da resposta
                duracao = min(6.0, max(1.6, len(resposta) * 0.045))
                await asyncio.sleep(duracao)

                e_update = normalize_and_apply(
                    self.state,
                    {
                        "type": "state",
                        "estado": "espera",
                        "fala": resposta,
                        "piscar": True,
                        "origem": "web",
                    },
                )
                if e_update:
                    await self.broadcast(e_update)

                return {"ok": True, "resposta": resposta}
            except Exception as exc:
                msg = f"Erro ao consultar Ollama: {exc}"
                err_update = normalize_and_apply(
                    self.state,
                    {
                        "type": "state",
                        "estado": "erro",
                        "fala": "Não consegui contactar o modelo local.",
                        "origem": "web",
                    },
                )
                if err_update:
                    await self.broadcast(err_update)
                return {"ok": False, "error": msg}

    async def _handle_ws(self, peer: WebSocketPeer) -> None:
        self.clients.add(peer)
        self.state.clientes_ativos = len(self.clients)
        logger.info("Cliente WebSocket ligado. Total: %d", self.state.clientes_ativos)

        try:
            await peer.send(json.dumps(self.state.to_snapshot(), ensure_ascii=False))
            await self._broadcast_telemetry()

            async for message in peer:
                try:
                    raw = json.loads(message)
                except json.JSONDecodeError:
                    continue

                if not isinstance(raw, dict):
                    continue

                if raw.get("type") == "ping":
                    await peer.send(json.dumps({"type": "pong", "ts": round(time.time(), 3)}))
                    continue

                if raw.get("type") == "clear_history":
                    self.ollama.clear_history()
                    await peer.send(
                        json.dumps({"type": "info", "fala": "Histórico limpo."})
                    )
                    continue

                if raw.get("type") == "chat" and isinstance(raw.get("pergunta"), str):
                    pergunta = raw["pergunta"].strip()
                    if pergunta:
                        self._schedule_chat_question(pergunta)
                    continue

                normalized = normalize_and_apply(self.state, raw)
                if normalized is not None:
                    await self.broadcast(normalized, exclude=peer)
        except WebSocketClosed:
            pass
        finally:
            self.clients.discard(peer)
            self.state.clientes_ativos = len(self.clients)
            logger.info("Cliente WebSocket desligado. Total: %d", self.state.clientes_ativos)
            await self._broadcast_telemetry()

    async def _handle_http(
        self, method: str, path: str, _headers: dict[str, str], body: bytes
    ) -> tuple[int, str, bytes]:
        if method == "GET":
            static = guess_static_file(self.static_root, path)
            if static is not None:
                file_path, ctype = static
                return 200, ctype, file_path.read_bytes()

            if path == "/health":
                payload = {
                    "status": "ok",
                    "clientes_ativos": len(self.clients),
                    "estado": self.state.estado,
                    "tema": self.state.tema,
                    "ts": round(time.time(), 3),
                }
                return (
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                )

            if path == "/api/state":
                return (
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(self.state.to_snapshot(), ensure_ascii=False).encode("utf-8"),
                )

            if path == "/api/memory":
                self.ollama.memory.load()
                return (
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(self.ollama.memory.summary(), ensure_ascii=False).encode("utf-8"),
                )

            return 404, "application/json; charset=utf-8", b'{"error":"Not found"}'

        if method == "POST":
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return 400, "application/json; charset=utf-8", b'{"error":"JSON invalido"}'

            if path in ("/api/state", "/api/command"):
                normalized = normalize_and_apply(self.state, data)
                if normalized is None:
                    return 400, "application/json; charset=utf-8", b'{"error":"Payload vazio ou invalido"}'
                await self.broadcast(normalized)
                return (
                    200,
                    "application/json; charset=utf-8",
                    json.dumps({"ok": True, "state": normalized}, ensure_ascii=False).encode("utf-8"),
                )

            if path == "/api/chat":
                pergunta = str(data.get("pergunta", "")).strip()
                if not pergunta:
                    return 400, "application/json; charset=utf-8", b'{"error":"Campo pergunta obrigatorio"}'
                result = await self._process_chat_question(pergunta)
                status = 200 if result.get("ok") else 503
                return (
                    status,
                    "application/json; charset=utf-8",
                    json.dumps(result, ensure_ascii=False).encode("utf-8"),
                )

            if path == "/api/chat/clear":
                self.ollama.clear_history()
                return 200, "application/json; charset=utf-8", b'{"ok":true}'

            if path == "/api/memory/reset":
                self.ollama.memory.reset_all()
                self.ollama.clear_history()
                return 200, "application/json; charset=utf-8", b'{"ok":true}'

            return 404, "application/json; charset=utf-8", b'{"error":"Not found"}'

        return 405, "application/json; charset=utf-8", b'{"error":"Method not allowed"}'


async def serve_forever(config: AppConfig | None = None) -> None:
    hub = EyesHub(config=config)
    await hub.start()
    try:
        await asyncio.Future()
    finally:
        await hub.stop()
