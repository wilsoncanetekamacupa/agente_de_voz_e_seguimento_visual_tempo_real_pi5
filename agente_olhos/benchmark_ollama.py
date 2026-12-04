"""Benchmark local de latência fria e aquecida para modelos Ollama."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

import requests


PROMPT = "Em português, explica em duas frases para que serve um Raspberry Pi."


def measure_response(
    base_url: str,
    model: str,
    *,
    keep_alive: str,
    num_ctx: int,
    num_predict: int,
    timeout: float,
) -> dict[str, float]:
    started = time.perf_counter()
    first_token_at: float | None = None
    eval_count = 0
    eval_duration_ns = 0
    load_duration_ns = 0

    with requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.0,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        },
        stream=True,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            chunk: dict[str, Any] = json.loads(line)
            content = chunk.get("message", {}).get("content", "")
            if content and first_token_at is None:
                first_token_at = time.perf_counter()
            if chunk.get("done"):
                eval_count = int(chunk.get("eval_count", 0))
                eval_duration_ns = int(chunk.get("eval_duration", 0))
                load_duration_ns = int(chunk.get("load_duration", 0))

    finished = time.perf_counter()
    return {
        "first_token_s": (first_token_at or finished) - started,
        "total_s": finished - started,
        "tokens_per_second": (
            eval_count / (eval_duration_ns / 1_000_000_000)
            if eval_duration_ns > 0
            else 0.0
        ),
        "load_s": load_duration_ns / 1_000_000_000,
    }


def benchmark_model(
    base_url: str,
    model: str,
    *,
    runs: int,
    keep_alive: str,
    num_ctx: int,
    num_predict: int,
    timeout: float,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    args = {
        "keep_alive": keep_alive,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "timeout": timeout,
    }
    first_run = measure_response(base_url, model, **args)
    warmed_runs = [measure_response(base_url, model, **args) for _ in range(runs)]
    return first_run, warmed_runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--models", nargs="+", default=["llama3.2:3b", "llama3.2:1b"])
    parser.add_argument("--runs", type=int, default=3, help="Repetições aquecidas por modelo")
    parser.add_argument("--keep-alive", default="30m")
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--num-predict", type=int, default=96)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs tem de ser pelo menos 1")

    try:
        for model in args.models:
            cold, warmed = benchmark_model(
                args.url,
                model,
                runs=args.runs,
                keep_alive=args.keep_alive,
                num_ctx=args.num_ctx,
                num_predict=args.num_predict,
                timeout=args.timeout,
            )
            print(
                f"{model}: primeira execução {cold['total_s']:.2f}s "
                f"(carga do modelo {cold['load_s']:.2f}s); "
                f"primeiro token aquecido mediano "
                f"{statistics.median(run['first_token_s'] for run in warmed):.2f}s; "
                f"resposta aquecida mediana "
                f"{statistics.median(run['total_s'] for run in warmed):.2f}s; "
                f"geração mediana "
                f"{statistics.median(run['tokens_per_second'] for run in warmed):.1f} tokens/s"
            )
    except (requests.RequestException, json.JSONDecodeError) as exc:
        print(f"Falha no benchmark Ollama: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
