import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

EVAL_DIR = Path("/home/ubur/dahetao/tools/tts_eval")
DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_DIR = EVAL_DIR / "audio" / "kokoro_82m"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()

    t_load0 = time.perf_counter()
    # Kokoro-82M-v1.1-zh 中文专用版 + 英文回调支持中英混读
    en_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M-v1.1-zh", device=device)
    def en_callable(text):
        return en_pipe.g2p(text)[0]
    pipeline = KPipeline(
        lang_code="z",
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        device=device,
        en_callable=en_callable,
    )
    load_s = time.perf_counter() - t_load0

    # Warmup
    for _ in pipeline("你好，我们开始学习吧。", voice="zf_001"):
        pass

    records = []
    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = []
        for _, _, audio in pipeline(text, voice="zf_001", speed=1.0):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        wav = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
        sr = 24000
        dur = len(wav) / sr
        out_path = OUT_DIR / f"{sid}.wav"
        sf.write(out_path, wav, sr)
        records.append({
            "id": sid,
            "file": f"audio/kokoro_82m/{sid}.wav",
            "duration_s": round(dur, 2),
            "gen_time_s": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
        })
        print(f"[kokoro_82m] {sid}: dur={dur:.2f}s gen={elapsed:.3f}s rtf={elapsed/dur:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    result = {
        "key": "kokoro_82m",
        "name": "Kokoro-82M-v1.1-zh",
        "org": "hexgrad",
        "params": "82M",
        "license": "Apache-2.0",
        "sample_rate": 24000,
        "streaming": "按分句流式",
        "voice_info": "内置中文女声 zf_001（项目已有接口）",
        "device": device,
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "极致轻量，CPU 也能实时跑，显存占用极低；但韵律偏平、长句停顿与中英混读表现一般。",
        "samples": records,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
