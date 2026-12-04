"""Testes para o pipeline de visão computacional e filtro One-Euro."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from agente_olhos.config import VisionConfig
from agente_olhos.vision import (
    OneEuroFilter,
    VisualTracker,
    draw_preview_overlay,
    find_haar_cascade_path,
)


class TestVision(unittest.TestCase):
    def test_one_euro_smooths_jitter_and_tracks_step(self) -> None:
        flt = OneEuroFilter(min_cutoff=1.0, beta=0.5)
        vals = [flt.filter(0.0 + (0.02 if i % 2 else -0.02), i * 0.04) for i in range(15)]
        self.assertLess(max(abs(v) for v in vals[2:]), 0.018)

        stepped = [flt.filter(0.8, 0.6 + i * 0.04) for i in range(15)]
        self.assertGreater(stepped[-1], 0.7)

    def test_haar_cascade_discovery(self) -> None:
        path = find_haar_cascade_path()
        self.assertIsNotNone(path)

    def test_motion_tracking_and_idle_return(self) -> None:
        cfg = VisionConfig(
            mode="motion",
            mirror=False,
            use_one_euro=False,
            smoothing_alpha=0.6,
            deadband=0.0,
            target_lost_timeout=1.0,
        )
        tracker = VisualTracker(cfg)

        bg = np.zeros((240, 320, 3), dtype=np.uint8)
        res0 = tracker.process_frame(bg, now=0.0)
        self.assertFalse(res0.detected)

        # Desenha um objeto branco em movimento no quadrante direito inferior
        moving = bg.copy()
        cv2.circle(moving, (255, 190), 28, (255, 255, 255), -1)
        res1 = tracker.process_frame(moving, now=0.05)
        self.assertTrue(res1.detected)
        self.assertEqual(res1.method, "motion")
        self.assertGreater(res1.x, 0.2)
        self.assertGreater(res1.y, 0.2)

        overlay = draw_preview_overlay(moving, res1, cfg)
        self.assertEqual(overlay.shape, moving.shape)

        # Sem movimento após target_lost_timeout, deve regressar suavemente para o centro
        for step in range(1, 15):
            res_idle = tracker.process_frame(bg, now=1.2 + step * 0.05)
        self.assertEqual(res_idle.method, "idle")
        self.assertLess(abs(res_idle.x), 0.05)
        self.assertLess(abs(res_idle.y), 0.05)


if __name__ == "__main__":
    unittest.main()
