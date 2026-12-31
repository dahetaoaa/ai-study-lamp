import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

EVAL_DIR = Path("/home/ubur/dahetao/tools/tts_eval")
DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_CLONE = EVAL_DIR / "audio" / "voxcpm2_clone"
OUT_DESIGN = EVAL_DIR / "audio" / "voxcpm2_design"
OUT_CLONE.mkdir(parents=True, exist_ok=True)
OUT_DESIGN.mkdir(parents=True, exist_ok=True)


def main():
    torch.cuda.reset_peak_memory_stats()
    model_path = str(EVAL_DIR / "models" / "VoxCPM2")

    t_load0 = time.perf_counter()
    model = VoxCPM.from_pretrained(model_path, load_denoiser=False, local_files_only=True, optimize=False)
    load_s = time.perf_counter() - t_load0

    sr = int(model.tts_model.sample_rate)
    ref_audio = DATA["ref_audio"]
    ref_text = DATA["ref_text"]

    # Warmup
    _ = model.generate(
        text="你好，我们开始学习吧。",
        prompt_wav_path=ref_audio,
        prompt_text=ref_text,
        cfg_value=2.0,
        inference_timesteps=10,
    )

    clone_records = []
    design_records = []
    voice_desc = "(温柔清晰的年轻女老师，语调平实自然，语速适中，吐字清楚，耐心讲解)"

    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]

        # Mode 1: 统一参考音续写克隆（高保真连贯）
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav_c = model.generate(
            text=text,
            prompt_wav_path=ref_audio,
            prompt_text=ref_text,
            cfg_value=2.0,
            inference_timesteps=10,
        )
        torch.cuda.synchronize()
        t_c = time.perf_counter() - t0
        wav_c = np.asarray(wav_c, dtype=np.float32).reshape(-1)
        dur_c = len(wav_c) / sr
        sf.write(OUT_CLONE / f"{sid}.wav", wav_c, sr)
        clone_records.append({
            "id": sid,
            "file": f"audio/voxcpm2_clone/{sid}.wav",
            "duration_s": round(dur_c, 2),
            "gen_time_s": round(t_c, 3),
            "rtf": round(t_c / max(dur_c, 1e-6), 4),
        })
        print(f"[voxcpm2_clone]  {sid}: dur={dur_c:.2f}s gen={t_c:.3f}s rtf={t_c/dur_c:.4f}")

        # Mode 2: 原生 Voice Design（无需参考音频，用自然语言描述女老师音色与语气）
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav_d = model.generate(
            text=voice_desc + text,
            cfg_value=2.0,
            inference_timesteps=10,
        )
        torch.cuda.synchronize()
        t_d = time.perf_counter() - t0
        wav_d = np.asarray(wav_d, dtype=np.float32).reshape(-1)
        dur_d = len(wav_d) / sr
        sf.write(OUT_DESIGN / f"{sid}.wav", wav_d, sr)
        design_records.append({
            "id": sid,
            "file": f"audio/voxcpm2_design/{sid}.wav",
            "duration_s": round(dur_d, 2),
            "gen_time_s": round(t_d, 3),
            "rtf": round(t_d / max(dur_d, 1e-6), 4),
        })
        print(f"[voxcpm2_design] {sid}: dur={dur_d:.2f}s gen={t_d:.3f}s rtf={t_d/dur_d:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    meta_clone = {
        "key": "voxcpm2_clone",
        "name": "VoxCPM2 (2B · 音色克隆 48kHz)",
        "org": "OpenBMB / 面壁智能",
        "params": "2B (Tokenizer-free Diffusion AR)",
        "license": "Apache-2.0",
        "sample_rate": sr,
        "streaming": "支持原生实时流式（Nano-VLLM 加速 RTF ~0.13）",
        "voice_info": "统一参考女声 Ultimate Cloning",
        "device": "cuda",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "2026年热门中文端到端无离散Tokenizer模型，48kHz高采样率直出，气息连贯度和上下文韵律表现突出。",
        "samples": clone_records,
    }
    meta_design = {
        "key": "voxcpm2_design",
        "name": "VoxCPM2 (2B · 自然语言捏声线 48kHz)",
        "org": "OpenBMB / 面壁智能",
        "params": "2B (Voice Design)",
        "license": "Apache-2.0",
        "sample_rate": sr,
        "streaming": "支持原生实时流式",
        "voice_info": f"Voice Design 提示词：{voice_desc}",
        "device": "cuda",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "同一 VoxCPM2 权重，无需参考音频，直接通过中文描述定制「温柔清晰女老师」语气与音色。",
        "samples": design_records,
    }
    (OUT_CLONE / "meta.json").write_text(json.dumps(meta_clone, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DESIGN / "meta.json").write_text(json.dumps(meta_design, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
