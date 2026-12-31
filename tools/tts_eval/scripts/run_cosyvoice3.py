import json
import sys
import time
import types
from pathlib import Path

sys.modules.setdefault("pyworld", types.ModuleType("pyworld"))

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _sf_load(uri, *args, **kwargs):
    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


def _sf_save(uri, src, sample_rate, *args, **kwargs):
    arr = src.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr.T
    sf.write(str(uri), arr, sample_rate)


torchaudio.load = _sf_load
torchaudio.save = _sf_save

EVAL_DIR = Path("/home/ubur/dahetao/tools/tts_eval")
COSY_DIR = EVAL_DIR / "repos" / "CosyVoice"
sys.path.insert(0, str(COSY_DIR))
sys.path.insert(0, str(COSY_DIR / "third_party" / "Matcha-TTS"))

from cosyvoice.cli.cosyvoice import AutoModel

DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_DIR = EVAL_DIR / "audio" / "cosyvoice3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    torch.cuda.reset_peak_memory_stats()
    model_dir = str(EVAL_DIR / "models" / "Fun-CosyVoice3-0.5B-2512")

    t_load0 = time.perf_counter()
    cosyvoice = AutoModel(model_dir=model_dir, fp16=False)
    load_s = time.perf_counter() - t_load0

    ref_audio = DATA["ref_audio"]
    prompt_text = "You are a helpful assistant.<|endofprompt|>" + DATA["ref_text"]

    # Warmup
    for _ in cosyvoice.inference_zero_shot("你好，我们开始学习吧。", prompt_text, ref_audio, stream=False):
        pass

    records = []
    sr = cosyvoice.sample_rate
    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks = []
        for out in cosyvoice.inference_zero_shot(text, prompt_text, ref_audio, stream=False):
            wav_t = out["tts_speech"].detach().cpu().numpy().reshape(-1)
            chunks.append(wav_t)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        wav = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
        dur = len(wav) / sr
        out_path = OUT_DIR / f"{sid}.wav"
        sf.write(out_path, wav, sr)
        records.append({
            "id": sid,
            "file": f"audio/cosyvoice3/{sid}.wav",
            "duration_s": round(dur, 2),
            "gen_time_s": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
        })
        print(f"[cosyvoice3] {sid}: dur={dur:.2f}s gen={elapsed:.3f}s rtf={elapsed/dur:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    result = {
        "key": "cosyvoice3",
        "name": "Fun-CosyVoice3-0.5B-2512",
        "org": "FunAudioLLM / 阿里通义",
        "params": "0.5B",
        "license": "Apache-2.0",
        "sample_rate": int(sr),
        "streaming": "双向流式（文本流入+音频流出，首包约150ms）",
        "voice_info": "统一参考女声零样本克隆（支持指令控语气与方言）",
        "device": "cuda (fp32/bf16 default)",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "阿里通义主力流式TTS，支持双向流式输入，能直接对接LLM流式文字而无需按逗号硬切句。",
        "samples": records,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
