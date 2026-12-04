"""Memória persistente e motor de aprendizagem do assistente pessoal."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from agente_olhos.config import PROJECT_ROOT


_WEEKDAYS_PT = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)

_MEM_TAG_RE = re.compile(r"\[\s*MEMORIA\s*:\s*([^\]]+)\]", re.IGNORECASE)
_NAME_RE = re.compile(
    r"^(?:o\s+meu\s+nome\s+[eé]|chamo[- ]me|podes\s+chamar[- ]me)\s+([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ\s'-]{1,40})[.!?]*$",
    re.IGNORECASE,
)
_LEARN_RE = re.compile(
    r"^(?:lembra[- ]te\s+(?:de\s+)?que|aprende\s+que|guarda\s+que|anota\s+que)\s+(.+)$",
    re.IGNORECASE,
)
_ADD_TASK_RE = re.compile(
    r"^(?:adiciona(?:r)?\s+(?:uma\s+)?tarefa(?:\s+de)?|nova\s+tarefa|lembra[- ]me\s+de)\s+(.+)$",
    re.IGNORECASE,
)
_DONE_TASK_RE = re.compile(
    r"^(?:concluir|conclui|marcar\s+como\s+feita|terminei|fiz)\s+(?:a\s+)?tarefa\s+(.+)$",
    re.IGNORECASE,
)
_CORRECTION_RE = re.compile(
    r"^(?:quando\s+(?:eu\s+)?disser\s+(.+?)\s+quero\s+dizer\s+(.+)|corrige\s+(.+?)\s+para\s+(.+))$",
    re.IGNORECASE,
)
_REMOVE_FACT_RE = re.compile(r"^(?:remove|apaga|esquece)\s+(?:o\s+)?facto\s+(.+)$", re.IGNORECASE)


class AssistantMemory:
    """Armazena dados pessoais persistentes e mantém o histórico apenas na sessão."""

    def __init__(self, path: str | Path | None = None, max_facts: int = 60) -> None:
        self.path = Path(path) if path else (PROJECT_ROOT / "data" / "memoria.json")
        self.max_facts = max_facts
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "user_name": "",
            "facts": [],
            "tasks": [],
            "corrections": {},
        }
        self._history: list[dict[str, str]] = []
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.path.is_file():
                return
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if not isinstance(loaded, dict):
                return

            if isinstance(loaded.get("user_name"), str):
                self._data["user_name"] = loaded["user_name"].strip()
            if isinstance(loaded.get("facts"), list):
                self._data["facts"] = [str(f).strip() for f in loaded["facts"] if str(f).strip()]
            if isinstance(loaded.get("tasks"), list):
                self._data["tasks"] = [t for t in loaded["tasks"] if isinstance(t, dict)]
            if isinstance(loaded.get("corrections"), dict):
                self._data["corrections"] = {
                    str(k).strip(): str(v).strip()
                    for k, v in loaded["corrections"].items()
                    if str(k).strip() and str(v).strip()
                }
    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)

    @property
    def user_name(self) -> str:
        with self._lock:
            return str(self._data["user_name"])

    def set_user_name(self, name: str) -> str:
        clean = " ".join(part.capitalize() for part in name.strip().split())
        with self._lock:
            self._data["user_name"] = clean
            self.save()
        return clean

    def add_fact(self, fact: str) -> bool:
        clean = re.sub(r"\s+", " ", fact).strip(" .")
        if len(clean) < 3:
            return False
        with self._lock:
            existing_lower = {f.lower() for f in self._data["facts"]}
            if clean.lower() in existing_lower:
                return False
            self._data["facts"].append(clean)
            if len(self._data["facts"]) > self.max_facts:
                self._data["facts"] = self._data["facts"][-self.max_facts :]
            self.save()
            return True

    def list_facts(self) -> list[str]:
        with self._lock:
            return list(self._data["facts"])

    def remove_fact(self, fact: str) -> bool:
        target = re.sub(r"\s+", " ", fact).strip(" .")
        if not target:
            return False
        with self._lock:
            facts = self._data["facts"]
            match = next((item for item in facts if item.casefold() == target.casefold()), None)
            if match is None:
                return False
            facts.remove(match)
            self.save()
            return True

    def add_task(self, text: str) -> dict[str, Any]:
        clean = re.sub(r"\s+", " ", text).strip(" .")
        with self._lock:
            next_id = max((int(t.get("id", 0)) for t in self._data["tasks"]), default=0) + 1
            task = {
                "id": next_id,
                "texto": clean,
                "done": False,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            self._data["tasks"].append(task)
            self.save()
            return dict(task)

    def pending_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(t) for t in self._data["tasks"] if not t.get("done")]

    def complete_task(self, query: str) -> dict[str, Any] | None:
        q = query.strip().lower()
        with self._lock:
            for task in self._data["tasks"]:
                if task.get("done"):
                    continue
                if q.isdigit() and int(q) == int(task.get("id", -1)):
                    task["done"] = True
                    self.save()
                    return dict(task)
                if q and q in str(task.get("texto", "")).lower():
                    task["done"] = True
                    self.save()
                    return dict(task)
        return None

    def clear_tasks(self) -> None:
        with self._lock:
            self._data["tasks"] = []
            self.save()

    def add_correction(self, wrong: str, right: str) -> None:
        w = wrong.strip().strip("\"'")
        r = right.strip().strip("\"'")
        if not w or not r:
            return
        with self._lock:
            self._data["corrections"][w] = r
            self.save()

    def apply_corrections(self, text: str) -> str:
        with self._lock:
            items = list(self._data["corrections"].items())
        result = text
        for wrong, right in items:
            pattern = re.compile(rf"\b{re.escape(wrong)}\b", re.IGNORECASE)
            result = pattern.sub(right, result)
        return result

    def get_history(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(m) for m in self._history]

    def set_history(self, messages: list[dict[str, str]]) -> None:
        with self._lock:
            self._history = [
                {"role": str(m["role"]), "content": str(m["content"])} for m in messages
            ]

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def reset_all(self) -> None:
        with self._lock:
            self._data = {
                "user_name": "",
                "facts": [],
                "tasks": [],
                "corrections": {},
            }
            self._history.clear()
            self.save()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "user_name": self._data["user_name"],
                "facts_count": len(self._data["facts"]),
                "facts": list(self._data["facts"]),
                "pending_tasks": [dict(t) for t in self._data["tasks"] if not t.get("done")],
                "corrections": dict(self._data["corrections"]),
                "history_turns": len(self._history) // 2,
            }

    def build_whisper_prompt(self) -> str:
        parts = [
            "Conversa em português claro com um assistente pessoal inteligente.",
            "Perguntas diretas sobre tecnologia, tarefas, horas, rotina e projetos.",
        ]
        with self._lock:
            if self._data["user_name"]:
                parts.append(f"Utilizador: {self._data['user_name']}.")
            vocab = list(self._data["corrections"].values())[:15]
            if vocab:
                parts.append("Termos frequentes: " + ", ".join(vocab) + ".")
        return " ".join(parts)

    def build_context_block(self, now: datetime | None = None) -> str:
        dt = now or datetime.now()
        weekday = _WEEKDAYS_PT[dt.weekday()]
        lines = [f"Data e hora atual: {weekday}, {dt.strftime('%d/%m/%Y às %H:%M')}."]

        with self._lock:
            if self._data["user_name"]:
                lines.append(f"Nome do utilizador: {self._data['user_name']}.")
            if self._data["facts"]:
                recent_facts = self._data["facts"][-15:]
                lines.append("Factos aprendidos sobre o utilizador:")
                for f in recent_facts:
                    lines.append(f"- {f}")
            pending = [t for t in self._data["tasks"] if not t.get("done")]
            if pending:
                lines.append("Tarefas pendentes do utilizador:")
                for t in pending[:8]:
                    lines.append(f"- [{t['id']}] {t['texto']}")

        return "\n".join(lines)

    def extract_and_store_from_reply(self, reply: str) -> tuple[str, list[str]]:
        """Extrai etiquetas [MEMORIA: ...] da resposta do LLM, guarda-as e limpa o texto."""
        learned: list[str] = []
        for match in _MEM_TAG_RE.finditer(reply):
            fact = match.group(1).strip()
            if self.add_fact(fact):
                learned.append(fact)
        cleaned = _MEM_TAG_RE.sub("", reply)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned, learned

    def try_handle_intent(self, text: str) -> dict[str, Any] | None:
        """Executa intenções diretas de assistente pessoal sem depender de alucinação do LLM."""
        clean = text.strip()
        low = clean.lower().rstrip("?!.")

        if low in ("que horas são", "que horas sao", "diz-me as horas", "horas"):
            now = datetime.now()
            return {"fala": f"São {now.strftime('%H horas e %M minutos')}.", "estado": "feliz"}

        if low in ("que dia é hoje", "que dia e hoje", "data de hoje"):
            now = datetime.now()
            weekday = _WEEKDAYS_PT[now.weekday()]
            return {"fala": f"Hoje é {weekday}, dia {now.strftime('%d/%m/%Y')}.", "estado": "feliz"}

        if any(p in low for p in ("limpar conversa", "limpar histórico", "esquecer conversa")):
            self.clear_history()
            return {"fala": "Memória da conversa limpa.", "estado": "feliz"}

        if low in ("limpar toda a memória", "apagar memória", "esquecer tudo"):
            self.reset_all()
            return {"fala": "Toda a minha memória pessoal foi reiniciada.", "estado": "espera"}

        for theme in ("minion", "cyber", "oled"):
            if f"tema {theme}" in low or f"modo {theme}" in low:
                return {"tema": theme, "fala": f"Tema alterado para {theme}.", "estado": "feliz"}

        m_name = _NAME_RE.match(clean)
        if m_name:
            nome = self.set_user_name(m_name.group(1))
            return {"fala": f"Prazer, {nome}! Vou lembrar-me do teu nome.", "estado": "feliz"}

        m_corr = _CORRECTION_RE.match(clean)
        if m_corr:
            wrong = (m_corr.group(1) or m_corr.group(3) or "").strip()
            right = (m_corr.group(2) or m_corr.group(4) or "").strip()
            if wrong and right:
                self.add_correction(wrong, right)
                return {
                    "fala": f"Aprendido! Sempre que disseres {wrong}, vou entender {right}.",
                    "estado": "feliz",
                }

        m_remove_fact = _REMOVE_FACT_RE.match(clean)
        if m_remove_fact:
            fact = m_remove_fact.group(1).strip()
            if self.remove_fact(fact):
                return {"fala": "Facto removido da memória.", "estado": "feliz"}
            return {"fala": "Não encontrei esse facto na memória.", "estado": "espera"}

        m_learn = _LEARN_RE.match(clean)
        if m_learn:
            fact = m_learn.group(1).strip()
            self.add_fact(fact)
            return {"fala": f"Anotado! Vou lembrar-me de que {fact}.", "estado": "feliz"}

        m_task = _ADD_TASK_RE.match(clean)
        if m_task:
            task_text = m_task.group(1).strip()
            task = self.add_task(task_text)
            return {"fala": f"Tarefa {task['id']} adicionada: {task['texto']}.", "estado": "feliz"}

        if any(
            p in low
            for p in (
                "quais são as minhas tarefas",
                "quais sao as minhas tarefas",
                "o que tenho para fazer",
                "minhas tarefas",
                "listar tarefas",
            )
        ):
            pending = self.pending_tasks()
            if not pending:
                return {"fala": "Não tens tarefas pendentes neste momento.", "estado": "espera"}
            items = "; ".join(f"{t['id']}: {t['texto']}" for t in pending[:5])
            return {"fala": f"Tens {len(pending)} tarefas pendentes: {items}.", "estado": "falando"}

        m_done = _DONE_TASK_RE.match(clean)
        if m_done:
            completed = self.complete_task(m_done.group(1))
            if completed:
                return {"fala": f"Tarefa concluída: {completed['texto']}.", "estado": "feliz"}
            return {"fala": "Não encontrei essa tarefa pendente.", "estado": "espera"}

        if any(
            p in low
            for p in (
                "o que sabes sobre mim",
                "mostra a tua memória",
                "o que aprendeste",
                "resumo da memória",
            )
        ):
            facts = self.list_facts()
            name = self.user_name
            if not name and not facts:
                return {
                    "fala": "Ainda estou a conhecer-te. Podes dizer-me o teu nome ou pedir para eu aprender algo.",
                    "estado": "espera",
                }
            parts = []
            if name:
                parts.append(f"Chamas-te {name}.")
            if facts:
                parts.append("Sei que " + "; ".join(facts[-4:]) + ".")
            return {"fala": " ".join(parts), "estado": "feliz"}

        return None
