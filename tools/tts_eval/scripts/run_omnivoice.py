import json
import time
from pathlib import Path

import soundfile as sf
import torch
from omnivoice import OmniVoice

EVAL_DIR = Path("/home/ubur/dahetao/tools/tts_eval")
DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_DIR = EVAL_DIR / "audio" / "omnivoice"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    torch.cuda.reset_peak_memory_stats()
    model_path = str(EVAL_DIR / "models" / "OmniVoice")

    t_load0 = time.perf_counter()
    model = OmniVoice.from_pretrained(model_path, device_map="cuda:0", dtype=torch.bfloat16)
    load_s = time.perf_counter() - t_load0

    ref_audio = DATA["ref_audio"]
    ref_text = DATA["ref_text"]
    prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)

    # Warmup
    _ = model.generate(text="你好，我们开始学习吧。", voice_clone_prompt=prompt)

    records = []
    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        audios = model.generate(
            text=text,
            voice_clone_prompt=prompt,
            speed=1.0,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        wav = audios[0]
        sr = model.sampling_rate
        dur = len(wav) / sr
        out_path = OUT_DIR / f"{sid}.wav"
        sf.write(out_path, wav, sr)
        records.append({
            "id": sid,
            "file": f"audio/omnivoice/{sid}.wav",
            "duration_s": round(dur, 2),
            "gen_time_s": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
        })
        print(f"[omnivoice] {sid}: dur={dur:.2f}s gen={elapsed:.3f}s rtf={elapsed/dur:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    result = {
        "key": "omnivoice",
        "name": "OmniVoice (Qwen3-0.6B)",
        "org": "k2-fsa",
        "params": "0.6B (Diffusion LM)",
        "license": "Apache-2.0",
        "sample_rate": int(model.sampling_rate),
        "streaming": "整句/分块超快生成（RTF极低）",
        "voice_info": "统一参考女声零样本克隆（也支持 Voice Design）",
        "device": "cuda",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "2026年基于 Qwen3-0.6B 的非自回归扩散语言模型 TTS，生成极快且支持600+语言与中英混读。",
        "samples": records,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
