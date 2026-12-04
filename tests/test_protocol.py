"""Testes para o protocolo e máquina de estados dos olhos."""

from __future__ import annotations

import unittest

from agente_olhos.protocol import EyeState, normalize_and_apply


class TestProtocol(unittest.TestCase):
    def test_clamping_and_state_update(self) -> None:
        state = EyeState()
        out = normalize_and_apply(
            state,
            {
                "type": "look",
                "x": 2.5,
                "y": -9.0,
                "nivel": 1.8,
                "estado": "FALANDO",
                "tema": "CYBER",
                "fala": "  Olá mundo!  ",
                "piscar": True,
                "origem": "usb",
            },
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out["x"], 1.0)
        self.assertEqual(out["y"], -1.0)
        self.assertEqual(out["nivel"], 1.0)
        self.assertEqual(out["estado"], "falando")
        self.assertEqual(out["tema"], "cyber")
        self.assertEqual(out["fala"], "Olá mundo!")
        self.assertTrue(out["piscar"])
        self.assertEqual(state.estado, "falando")
        self.assertEqual(state.tema, "cyber")

    def test_rejects_invalid_values_and_nan(self) -> None:
        state = EyeState()
        out = normalize_and_apply(
            state,
            {
                "x": float("nan"),
                "y": True,
                "estado": "invalido",
                "tema": "desconhecido",
            },
        )
        self.assertIsNone(out)
        self.assertEqual(state.estado, "espera")
        self.assertEqual(state.tema, "minion")

    def test_snapshot(self) -> None:
        state = EyeState(estado="ouvindo", tema="oled", x=0.25, y=-0.5)
        snap = state.to_snapshot()
        self.assertEqual(snap["type"], "snapshot")
        self.assertEqual(snap["estado"], "ouvindo")
        self.assertEqual(snap["tema"], "oled")
        self.assertEqual(snap["x"], 0.25)


if __name__ == "__main__":
    unittest.main()
