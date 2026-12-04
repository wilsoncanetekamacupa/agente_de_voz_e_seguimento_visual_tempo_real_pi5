"""Testes para VAD adaptativo, pre-roll, normalização áudio, frases e Ollama."""

from __future__ import annotations

import io
import json
import threading
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from agente_olhos.config import LLMConfig, VoiceConfig
from agente_olhos.benchmark_ollama import measure_response
from agente_olhos.llm import OllamaClient, sanitize_for_speech, split_complete_sentences
from agente_olhos.voice import (
    AdaptiveNoiseFloor,
    collect_speech_from_chunks,
    compute_rms_int16,
    handle_local_voice_command,
    load_whisper_model,
    preprocess_audio_for_whisper,
    record_speech_wav,
    transcribe_wav,
    _get_piper_voice,
)


def _tone_chunk(amplitude: int, samples: int = 2400) -> bytes:
    arr = np.full(samples, amplitude, dtype=np.int16)
    return arr.tobytes()


class TestVoiceAndLLM(unittest.TestCase):
    def test_sanitize_and_sentence_splitting(self) -> None:
        raw = "**Olá!** Tudo bem? 😊 [MEMORIA: Gosta de música] Como posso ajudar"
        clean = sanitize_for_speech(raw)
        self.assertEqual(clean, "Olá! Tudo bem? Como posso ajudar")

        ready, rem = split_complete_sentences("Sim. Esta é uma frase completa! E outra", min_chars=8)
        self.assertEqual(ready, ["Sim. Esta é uma frase completa!"])
        self.assertEqual(rem, "E outra")

    def test_audio_normalization_and_single_word_transcription(self) -> None:
        quiet = np.array([0.02, -0.02, 0.04, -0.04], dtype=np.float32)
        norm = preprocess_audio_for_whisper(quiet, normalize=True)
        self.assertGreater(float(np.max(np.abs(norm))), 0.4)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(_tone_chunk(800, 1600))

        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([SimpleNamespace(text="Horas?")], None)
        text = transcribe_wav(fake_model, wav_path, "pt", beam_size=3, initial_prompt="Teste")
        self.assertEqual(text, "Horas?")

    def test_whisper_uses_configured_cpu_parameters(self) -> None:
        whisper_factory = MagicMock(return_value=object())
        config = VoiceConfig(
            whisper_model="tiny",
            whisper_compute_type="int8",
            whisper_threads=2,
        )

        with patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=whisper_factory)}):
            load_whisper_model(config)

        whisper_factory.assert_called_once_with(
            "tiny",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
        )

    def test_piper_voice_is_loaded_once_and_reused(self) -> None:
        piper_voice_class = MagicMock()
        voice = object()
        piper_voice_class.load.return_value = voice
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "voice.onnx"
            model_path.touch()
            with patch.dict(
                "sys.modules",
                {"piper_tts": SimpleNamespace(PiperVoice=piper_voice_class)},
            ):
                first = _get_piper_voice(str(model_path))
                second = _get_piper_voice(str(model_path))

        self.assertIs(first, voice)
        self.assertIs(second, voice)
        piper_voice_class.load.assert_called_once_with(str(model_path.resolve()))

    def test_vad_preroll_and_silence_cutoff(self) -> None:
        nf = AdaptiveNoiseFloor(min_rms=500.0, multiplier=2.5, enabled=True)
        chunks = [
            _tone_chunk(80),
            _tone_chunk(90),
            _tone_chunk(2500),
            _tone_chunk(2600),
            _tone_chunk(2400),
            _tone_chunk(50),
            _tone_chunk(50),
            _tone_chunk(3000),
        ]
        pcm = collect_speech_from_chunks(
            chunks,
            sample_rate=16000,
            block_duration=0.15,
            silence_seconds=0.30,
            preroll_seconds=0.30,
            min_speech_seconds=0.30,
            noise_floor=nf,
        )
        self.assertIsNotNone(pcm)
        assert pcm is not None
        self.assertEqual(len(pcm), 7 * 2400 * 2)
        self.assertGreater(compute_rms_int16(_tone_chunk(2000)), 1900.0)

    def test_vad_ignores_pure_noise(self) -> None:
        nf = AdaptiveNoiseFloor(min_rms=500.0, enabled=True)
        chunks = [_tone_chunk(100) for _ in range(8)]
        pcm = collect_speech_from_chunks(chunks, noise_floor=nf)
        self.assertIsNone(pcm)

    def test_normal_arecord_termination_is_not_reported_as_microphone_failure(self) -> None:
        process = MagicMock()
        process.stdout = io.BytesIO(_tone_chunk(0, samples=2400) * 3)
        process.poll.return_value = None
        process.wait.return_value = -15
        config = VoiceConfig()

        with patch("subprocess.Popen", return_value=process):
            wav_path = record_speech_wav(config)

        self.assertIsNone(wav_path)
        process.terminate.assert_called_once()

    def test_ollama_history_memory_and_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = LLMConfig(max_history_turns=2, memory_path=str(Path(tmp) / "mem.json"))
            client = OllamaClient(cfg)

            stream_lines = [
                json.dumps({"message": {"content": "Olá! "}, "done": False}),
                json.dumps({"message": {"content": "Estou pronto. [MEMORIA: Usa o agente de manhã]"}, "done": True}),
            ]
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.iter_lines.return_value = iter(stream_lines)

            with patch("requests.post", return_value=mock_resp) as post_mock:
                deltas = list(client.chat_stream("Bom dia"))
                spoken = "".join(deltas).strip()
                self.assertEqual(spoken, "Olá! Estou pronto.")
                self.assertTrue(post_mock.called)

            self.assertNotIn("Usa o agente de manhã", client.memory.list_facts())

            history = client.get_history()
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["content"], "Bom dia")
            self.assertEqual(history[1]["content"], "Olá! Estou pronto.")

            cmd = handle_local_voice_command("Por favor mudar para modo cyber", client)
            self.assertIsNotNone(cmd)
            assert cmd is not None
            self.assertEqual(cmd["tema"], "cyber")

            clear_cmd = handle_local_voice_command("limpar conversa", client)
            self.assertIsNotNone(clear_cmd)
            self.assertEqual(client.get_history(), [])

    def test_in_flight_response_cannot_restore_history_after_clear(self) -> None:
        cfg = LLMConfig()
        client = OllamaClient(cfg)
        request_started = threading.Event()
        release_response = threading.Event()
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"content": "Resposta antiga."}}

        def delayed_post(*args: object, **kwargs: object) -> MagicMock:
            if not args and not kwargs:
                raise AssertionError("A chamada simulada precisa de argumentos")
            request_started.set()
            if not release_response.wait(timeout=2.0):
                raise TimeoutError("Resposta simulada não foi libertada")
            return mock_response

        with patch("requests.post", side_effect=delayed_post):
            worker = threading.Thread(target=client.chat, args=("pergunta antiga",))
            worker.start()
            self.assertTrue(request_started.wait(timeout=1.0))
            client.clear_history()
            release_response.set()
            worker.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(client.get_history(), [])

    def test_ollama_benchmark_measures_first_token_and_warm_metrics(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.return_value = iter(
            [
                json.dumps({"message": {"content": "Olá"}, "done": False}),
                json.dumps(
                    {
                        "message": {"content": ""},
                        "done": True,
                        "eval_count": 10,
                        "eval_duration": 1_000_000_000,
                        "load_duration": 500_000_000,
                    }
                ),
            ]
        )

        with patch("agente_olhos.benchmark_ollama.requests.post", return_value=response):
            metrics = measure_response(
                "http://localhost:11434",
                "llama3.2:1b",
                keep_alive="30m",
                num_ctx=2048,
                num_predict=96,
                timeout=10.0,
            )

        self.assertGreaterEqual(metrics["total_s"], metrics["first_token_s"])
        self.assertEqual(metrics["tokens_per_second"], 10.0)
        self.assertEqual(metrics["load_s"], 0.5)


if __name__ == "__main__":
    unittest.main()
