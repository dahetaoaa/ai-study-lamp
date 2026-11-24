"""Generate controlled before/after TTS fixtures using the real adapter (one GPU model).

Stop the project stack first to avoid loading a second 2B model on the GPU.
Run: backend/.venv/bin/python tools/check_tts_quality.py --model models/VoxCPM2 --output DATA_DIR
The output directory must be new. No downloading, no changes to model dependencies.
"""
import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import Settings
from app.voice.tts import TTS


async def main(args):
    import torch

    args.output.mkdir(parents=True, exist_ok=False)
    settings = Settings(_env_file=None, tts_provider="voxcpm2", tts_model=str(args.model.resolve()), tts_speed=1)
    fixed = TTS(settings, SimpleNamespace())
    await asyncio.to_thread(fixed._ensure_voxcpm2)
    old = TTS(settings.model_copy(update={"tts_ref_audio": None}), SimpleNamespace())
    old.model = fixed.model  # only the old unanchored synthesis path, never a second GPU model
    sample = "这道题你的思路其实已经对了一大半，问题出在移项的时候忘记变号了。你看，等号右边是负3x，移到左边应该变成正3x，和原来的2x合在一起就是5x。"
    mixed = "这里不能选B。She has lived here since last year，需要用现在完成时。我们先看主语，再检查助动词。"
    cases = [
        ("before_design", old, 1., sample, 42),
        ("fixed_native", fixed, 1., sample, 42),
        ("fixed_110", fixed, 1.1, sample, 42),
        ("fixed_repeat", fixed, 1.1, sample, 84),
        ("fixed_english", fixed, 1.1, mixed, 42),
    ]
    results = []
    for name, tts, speed, text, seed in cases:
        tts.settings.tts_speed = speed
        started, first, parts, arrivals = time.perf_counter(), None, [], []
        # Test-only seed isolates the speed comparison; production uses the fixed reference,
        # not a global RNG reset (which could interfere with concurrent inference).
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            async for pcm in tts.stream(text):
                first = first if first is not None else time.perf_counter() - started
                parts.append(pcm)
                arrivals.append((time.perf_counter() - started, len(pcm)))
        elapsed = time.perf_counter() - started
        pcm = b"".join(parts)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
        assert len(samples) and np.isfinite(samples).all() and np.max(np.abs(samples)) > .001
        with wave.open(str(args.output / f"{name}.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(tts.sample_rate)
            wav.writeframes(pcm)
        result = {"name": name, "text": text, "speed": speed, "seed": seed,
                  "sample_rate": tts.sample_rate, "duration_s": len(samples) / tts.sample_rate,
                  "generation_s": elapsed, "first_packet_s": first, "packets": len(parts),
                  "peak": float(np.max(np.abs(samples))), "rms": float(np.sqrt(np.mean(samples ** 2))),
                  "clipping_fraction": float(np.mean(np.abs(samples) >= .999)), "arrivals": arrivals}
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "arrivals"}, ensure_ascii=False), flush=True)
    ratio = results[1]["duration_s"] / results[2]["duration_s"]
    assert abs(ratio - 1.1) < .025, f"Unexpected speed ratio: {ratio}"
    (args.output / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Voice fixtures passed; native/fast duration ratio: {ratio:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must point to an existing local VoxCPM2 directory")
    asyncio.run(main(args))
