"""Cliente Ollama com memória persistente, contexto dinâmico e streaming limpo."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from typing import Any

import requests

from agente_olhos.config import LLMConfig
from agente_olhos.memory import AssistantMemory


_MD_CLEAN_RE = re.compile(r"[*_`#~<>|]+")
_MEM_TAG_RE = re.compile(r"\[\s*MEMORIA\s*:[^\]]*\]", re.IGNORECASE)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def sanitize_for_speech(text: str) -> str:
    """Remove etiquetas internas, markdown, emojis e espaços excessivos para leitura natural."""
    cleaned = _MEM_TAG_RE.sub("", text)
    cleaned = _MD_CLEAN_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def split_complete_sentences(buffer: str, min_chars: int = 12) -> tuple[list[str], str]:
    """Extrai frases completas de um buffer de streaming e devolve (frases, resto)."""
    if not buffer:
        return [], ""

    parts = _SENTENCE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer

    ready: list[str] = []
    carry = ""
    for candidate in parts[:-1]:
        piece = f"{carry} {candidate}".strip() if carry else candidate.strip()
        if not piece:
            continue
        if len(piece) < min_chars:
            carry = piece
        else:
            ready.append(piece)
            carry = ""

    tail = parts[-1]
    remainder = f"{carry} {tail}".strip() if carry else tail
    return ready, remainder


class OllamaClient:
    """Cliente para /api/chat do Ollama com memória persistente e aprendizagem automática."""

    def __init__(
        self,
        config: LLMConfig,
        memory: AssistantMemory | None = None,
    ) -> None:
        self.config = config
        self.memory = memory or AssistantMemory(config.memory_path)
        self._lock = threading.Lock()
        self._session_generation = 0

    @property
    def base_url(self) -> str:
        url = self.config.ollama_url.rstrip("/")
        if url.endswith("/api/generate"):
            return url[: -len("/api/generate")]
        if url.endswith("/api/chat"):
            return url[: -len("/api/chat")]
        return url

    def clear_history(self) -> None:
        with self._lock:
            self._session_generation += 1
            self.memory.clear_history()

    def get_history(self) -> list[dict[str, str]]:
        max_msgs = max(0, self.config.max_history_turns * 2)
        with self._lock:
            hist = self.memory.get_history()
            return hist[-max_msgs:] if max_msgs else []

    def _build_messages(self, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        sys_parts: list[str] = []
        if self.config.system_prompt.strip():
            sys_parts.append(self.config.system_prompt.strip())
        ctx_block = self.memory.build_context_block()
        if ctx_block:
            sys_parts.append(ctx_block)
        if sys_parts:
            messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

        messages.extend(self.get_history())
        messages.append({"role": "user", "content": user_text})
        return messages

    def _record_turn(
        self,
        user_text: str,
        assistant_text: str,
        session_generation: int,
    ) -> None:
        max_msgs = max(0, self.config.max_history_turns * 2)
        with self._lock:
            if session_generation != self._session_generation:
                return
            if max_msgs == 0:
                self.memory.clear_history()
                return
            hist = self.memory.get_history()
            hist.append({"role": "user", "content": user_text})
            hist.append({"role": "assistant", "content": assistant_text})
            if len(hist) > max_msgs:
                hist = hist[-max_msgs:]
            self.memory.set_history(hist)

    def _payload(self, user_text: str, stream: bool) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "messages": self._build_messages(user_text),
            "stream": stream,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_predict": self.config.num_predict,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "repeat_penalty": self.config.repeat_penalty,
                "num_ctx": self.config.num_ctx,
            },
        }

    def health_check(self, timeout: float = 2.0) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def chat_stream(
        self,
        user_text: str,
        stop_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Transmite a resposta sem expor ao utilizador etiquetas internas [MEMORIA: ...]."""
        url = f"{self.base_url}/api/chat"
        collected_raw: list[str] = []
        hold_buf = ""
        stopped = False
        with self._lock:
            session_generation = self._session_generation

        with requests.post(
            url,
            json=self._payload(user_text, stream=True),
            stream=True,
            timeout=self.config.timeout,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                delta = chunk.get("message", {}).get("content", "")
                if delta:
                    collected_raw.append(delta)
                    hold_buf += delta
                    if "[" in hold_buf:
                        idx = hold_buf.index("[")
                        if idx > 0:
                            yield hold_buf[:idx]
                            hold_buf = hold_buf[idx:]
                        if "]" in hold_buf:
                            end_idx = hold_buf.index("]") + 1
                            block = hold_buf[:end_idx]
                            hold_buf = hold_buf[end_idx:]
                            if not _MEM_TAG_RE.match(block):
                                yield block
                    else:
                        yield hold_buf
                        hold_buf = ""
                if chunk.get("done"):
                    break

        if hold_buf and not stopped:
            cleaned_tail = sanitize_for_speech(hold_buf)
            if cleaned_tail:
                yield cleaned_tail

        full_raw = "".join(collected_raw)
        clean_full = sanitize_for_speech(full_raw)
        if clean_full and not stopped:
            self._record_turn(user_text, clean_full, session_generation)

    def chat(self, user_text: str) -> str:
        """Obtém uma resposta completa do Ollama e guarda o turno na sessão atual."""
        url = f"{self.base_url}/api/chat"
        with self._lock:
            session_generation = self._session_generation
        resp = requests.post(
            url,
            json=self._payload(user_text, stream=False),
            timeout=self.config.timeout,
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        cleaned = sanitize_for_speech(raw)
        if cleaned:
            self._record_turn(user_text, cleaned, session_generation)
        return cleaned
