"""Testes para memória persistente, tarefas, correções de voz e aprendizagem."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agente_olhos.memory import AssistantMemory


class TestAssistantMemory(unittest.TestCase):
    def test_persistence_facts_tasks_and_corrections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_file = Path(tmp) / "memoria.json"
            mem = AssistantMemory(mem_file)

            r_name = mem.try_handle_intent("O meu nome é Wilson")
            self.assertIsNotNone(r_name)
            self.assertEqual(mem.user_name, "Wilson")

            r_learn = mem.try_handle_intent("Lembra-te que eu trabalho no Raspberry Pi 5")
            self.assertIsNotNone(r_learn)
            self.assertIn("eu trabalho no Raspberry Pi 5", mem.list_facts())

            r_corr = mem.try_handle_intent("Quando eu disser cama cupa quero dizer Kamacupa")
            self.assertIsNotNone(r_corr)
            self.assertEqual(
                mem.apply_corrections("Olá cama cupa tudo bem"),
                "Olá Kamacupa tudo bem",
            )

            r_task = mem.try_handle_intent("Lembra-me de comprar café")
            self.assertIsNotNone(r_task)
            self.assertEqual(len(mem.pending_tasks()), 1)

            r_list = mem.try_handle_intent("Quais são as minhas tarefas?")
            self.assertIsNotNone(r_list)
            assert r_list is not None
            self.assertIn("comprar café", r_list["fala"])

            r_done = mem.try_handle_intent("Concluir tarefa café")
            self.assertIsNotNone(r_done)
            self.assertEqual(len(mem.pending_tasks()), 0)

            # Recarrega de disco noutra instância
            mem2 = AssistantMemory(mem_file)
            self.assertEqual(mem2.user_name, "Wilson")
            self.assertIn("eu trabalho no Raspberry Pi 5", mem2.list_facts())
            self.assertIn("Kamacupa", mem2.build_whisper_prompt())

    def test_extract_memory_tags_from_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = AssistantMemory(Path(tmp) / "memoria.json")
            clean, learned = mem.extract_and_store_from_reply(
                "Combinado! Vou lembrar-me disso. [MEMORIA: Prefere café sem açúcar]"
            )
            self.assertEqual(clean, "Combinado! Vou lembrar-me disso.")
            self.assertEqual(learned, ["Prefere café sem açúcar"])
            self.assertIn("Prefere café sem açúcar", mem.list_facts())

    def test_session_history_is_not_loaded_or_saved_with_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memoria.json"
            path.write_text(
                json.dumps(
                    {
                        "facts": ["Prefere café"],
                        "history": [{"role": "user", "content": "pergunta antiga"}],
                    }
                ),
                encoding="utf-8",
            )

            memory = AssistantMemory(path)
            self.assertEqual(memory.get_history(), [])
            self.assertEqual(memory.list_facts(), ["Prefere café"])
            memory.set_history([{"role": "user", "content": "turno desta sessão"}])
            self.assertEqual(memory.get_history()[0]["content"], "turno desta sessão")
            memory.add_fact("Usa Linux")

            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("history", saved)
            reloaded = AssistantMemory(path)
            self.assertEqual(reloaded.get_history(), [])
            self.assertIn("Usa Linux", reloaded.list_facts())

    def test_user_can_explicitly_remove_a_fact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            memory = AssistantMemory(Path(tmp) / "memoria.json")
            memory.add_fact("Prefere café")

            result = memory.try_handle_intent("Apaga o facto Prefere café")

            self.assertIsNotNone(result)
            self.assertEqual(memory.list_facts(), [])

    def test_time_and_date_intents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = AssistantMemory(Path(tmp) / "memoria.json")
            r_hora = mem.try_handle_intent("Que horas são?")
            r_dia = mem.try_handle_intent("Que dia é hoje?")
            self.assertIsNotNone(r_hora)
            self.assertIsNotNone(r_dia)
            assert r_hora is not None and r_dia is not None
            self.assertIn("horas", r_hora["fala"])
            self.assertIn("Hoje é", r_dia["fala"])


if __name__ == "__main__":
    unittest.main()
