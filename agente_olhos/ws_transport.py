"""Transporte HTTP + WebSocket RFC 6455 em Python puro (stdlib asyncio).

Permite que o servidor sirva a interface web, endpoints REST e WebSockets na mesma
porta sem dependências externas obrigatórias, mantendo compatibilidade total com
clientes WebSocket padrão.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONT = 0x0
OP_TEXT = 0x1
OP_BIN = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA


class WebSocketClosed(Exception):
    """Exceção lançada quando a ligação WebSocket é encerrada."""


def _build_frame(opcode: int, payload: bytes, mask: bool = False) -> bytes:
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00

    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if mask:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked

    return bytes(header) + payload


async def _read_frame(
    reader: asyncio.StreamReader, max_payload: int = 1_048_576
) -> tuple[bool, int, bytes]:
    try:
        head = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
        raise WebSocketClosed("Ligação terminada") from exc

    b1, b2 = head[0], head[1]
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F

    if length == 126:
        ext = await reader.readexactly(2)
        (length,) = struct.unpack("!H", ext)
    elif length == 127:
        ext = await reader.readexactly(8)
        (length,) = struct.unpack("!Q", ext)

    if length > max_payload:
        raise WebSocketClosed(f"Payload excede limite ({length} > {max_payload})")

    mask_key = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length else b""

    if masked and payload:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

    return fin, opcode, payload


class WebSocketPeer:
    """Representa uma ligação WebSocket ativa (lado servidor ou cliente)."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        is_client: bool = False,
        max_payload: int = 1_048_576,
    ) -> None:
        self.reader = reader
        self.writer = writer
        self.is_client = is_client
        self.max_payload = max_payload
        self._write_lock = asyncio.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or self.writer.is_closing()

    async def send(self, text: str) -> None:
        if self.closed:
            raise WebSocketClosed("Socket fechado")
        frame = _build_frame(OP_TEXT, text.encode("utf-8"), mask=self.is_client)
        async with self._write_lock:
            try:
                self.writer.write(frame)
                await self.writer.drain()
            except (ConnectionError, OSError) as exc:
                self._closed = True
                raise WebSocketClosed("Falha ao enviar") from exc

    async def ping(self, data: bytes = b"ping") -> None:
        if self.closed:
            return
        frame = _build_frame(OP_PING, data[:125], mask=self.is_client)
        async with self._write_lock:
            try:
                self.writer.write(frame)
                await self.writer.drain()
            except (ConnectionError, OSError):
                self._closed = True

    async def _send_pong(self, data: bytes) -> None:
        if self.closed:
            return
        frame = _build_frame(OP_PONG, data[:125], mask=self.is_client)
        async with self._write_lock:
            try:
                self.writer.write(frame)
                await self.writer.drain()
            except (ConnectionError, OSError):
                self._closed = True

    async def recv(self) -> str:
        """Lê a próxima mensagem de texto completa, respondendo a pings automaticamente."""
        fragments: list[bytes] = []
        assembling = False

        while True:
            try:
                fin, opcode, payload = await _read_frame(self.reader, self.max_payload)
            except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
                self._closed = True
                raise WebSocketClosed("Ligação interrompida") from exc

            if opcode == OP_PING:
                await self._send_pong(payload)
                continue
            if opcode == OP_PONG:
                continue
            if opcode == OP_CLOSE:
                await self.close()
                raise WebSocketClosed("Frame CLOSE recebido")

            if opcode in (OP_TEXT, OP_BIN):
                if fin:
                    return payload.decode("utf-8", errors="replace")
                fragments = [payload]
                assembling = True
            elif opcode == OP_CONT and assembling:
                fragments.append(payload)
                if fin:
                    full = b"".join(fragments)
                    return full.decode("utf-8", errors="replace")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            frame = _build_frame(OP_CLOSE, b"", mask=self.is_client)
            self.writer.write(frame)
            await self.writer.drain()
        except Exception:
            pass
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass

    def __aiter__(self) -> WebSocketPeer:
        return self

    async def __anext__(self) -> str:
        try:
            return await self.recv()
        except WebSocketClosed as exc:
            raise StopAsyncIteration from exc


class WSClient:
    """Context manager assíncrono para ligar clientes a um servidor WebSocket."""

    def __init__(self, uri: str, timeout: float = 10.0) -> None:
        self.uri = uri
        self.timeout = timeout
        self._peer: WebSocketPeer | None = None

    async def __aenter__(self) -> WebSocketPeer:
        parsed = urlparse(self.uri)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_ctx = True if parsed.scheme == "wss" else None
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx),
            timeout=self.timeout,
        )

        sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = f"{host}:{port}"
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {sec_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()

        raw_headers = await asyncio.wait_for(
            reader.readuntil(b"\r\n\r\n"), timeout=self.timeout
        )
        header_text = raw_headers.decode("latin-1")
        status_line = header_text.splitlines()[0]
        if "101" not in status_line:
            writer.close()
            raise ConnectionError(f"Handshake WebSocket falhou: {status_line}")

        expected_accept = base64.b64encode(
            hashlib.sha1((sec_key + WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in header_text:
            writer.close()
            raise ConnectionError("Sec-WebSocket-Accept inválido")

        self._peer = WebSocketPeer(reader, writer, is_client=True)
        return self._peer

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._peer is not None:
            await self._peer.close()


def connect_ws(uri: str, timeout: float = 10.0) -> WSClient:
    return WSClient(uri, timeout=timeout)


HttpHandler = Callable[[str, str, dict[str, str], bytes], Awaitable[tuple[int, str, bytes]]]
WsHandler = Callable[[WebSocketPeer], Awaitable[None]]


async def read_http_request(
    reader: asyncio.StreamReader, max_body: int = 1_048_576
) -> tuple[str, str, dict[str, str], bytes] | None:
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError, OSError):
        return None

    text = raw_head.decode("latin-1")
    lines = text.split("\r\n")
    if not lines or " " not in lines[0]:
        return None

    parts = lines[0].split(" ", 2)
    method = parts[0].upper()
    path = parts[1].split("?", 1)[0]

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    content_len = int(headers.get("content-length", "0") or "0")
    body = b""
    if content_len > 0:
        if content_len > max_body:
            return None
        body = await reader.readexactly(content_len)

    return method, path, headers, body


def _http_response(status: int, content_type: str, body: bytes) -> bytes:
    reasons = {
        200: "OK",
        204: "No Content",
        400: "Bad Request",
        404: "Not Found",
        405: "Method Not Allowed",
        500: "Internal Server Error",
        503: "Service Unavailable",
    }
    reason = reasons.get(status, "OK")
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "\r\n"
    )
    return head.encode("ascii") + body


class DualServer:
    """Servidor único HTTP + WebSocket na mesma porta TCP."""

    def __init__(
        self,
        host: str,
        port: int,
        ws_handler: WsHandler,
        http_handler: HttpHandler,
        max_payload: int = 1_048_576,
    ) -> None:
        self.host = host
        self.port = port
        self.ws_handler = ws_handler
        self.http_handler = http_handler
        self.max_payload = max_payload
        self._server: asyncio.Server | None = None

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_connection, self.host, self.port
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        req = await read_http_request(reader, max_body=self.max_payload)
        if req is None:
            writer.close()
            return

        method, path, headers, body = req
        upgrade = headers.get("upgrade", "").lower()

        if method == "GET" and upgrade == "websocket":
            sec_key = headers.get("sec-websocket-key", "")
            if not sec_key:
                writer.write(_http_response(400, "text/plain", b"Missing Sec-WebSocket-Key"))
                await writer.drain()
                writer.close()
                return

            accept = base64.b64encode(
                hashlib.sha1((sec_key + WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n"
                "\r\n"
            )
            writer.write(handshake.encode("ascii"))
            await writer.drain()

            peer = WebSocketPeer(
                reader, writer, is_client=False, max_payload=self.max_payload
            )
            try:
                await self.ws_handler(peer)
            finally:
                await peer.close()
            return

        if method == "OPTIONS":
            writer.write(_http_response(204, "text/plain", b""))
            await writer.drain()
            writer.close()
            return

        try:
            status, content_type, resp_body = await self.http_handler(
                method, path, headers, body
            )
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            status, content_type, resp_body = 500, "application/json; charset=utf-8", err

        try:
            writer.write(_http_response(status, content_type, resp_body))
            await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()


def guess_static_file(root: Path, req_path: str) -> tuple[Path, str] | None:
    if req_path in ("/", "/index.html"):
        p = root / "index.html"
        if p.is_file():
            return p, "text/html; charset=utf-8"
    if req_path == "/favicon.svg":
        p = root / "web" / "favicon.svg"
        if p.is_file():
            return p, "image/svg+xml"
    return None
