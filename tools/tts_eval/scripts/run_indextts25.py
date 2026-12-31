import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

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

from indextts.infer_v2_5 import IndexTTS2
from indextts.utils.front import TextNormalizer


def _load_wetext(self):
    if self.zh_normalizer is not None and self.en_normalizer is not None:
        return
    from wetext import Normalizer
    self.zh_normalizer = Normalizer(remove_erhua=False, lang="zh", operator="tn")
    self.en_normalizer = Normalizer(lang="en", operator="tn")


TextNormalizer.load = _load_wetext

EVAL_DIR = Path("/home/ubur/dahetao/tools/tts_eval")
DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_DIR = EVAL_DIR / "audio" / "indextts25"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    torch.cuda.reset_peak_memory_stats()
    model_dir = str(EVAL_DIR / "models" / "IndexTTS-2.5")
    cfg_path = str(EVAL_DIR / "models" / "IndexTTS-2.5" / "config.yaml")

    t_load0 = time.perf_counter()
    tts = IndexTTS2(
        cfg_path=cfg_path,
        model_dir=model_dir,
        use_bf16=True,
        use_cuda_kernel=False,
    )
    load_s = time.perf_counter() - t_load0

    ref_audio = DATA["ref_audio"]
    tmp = OUT_DIR / "_warmup.wav"
    tts.infer(spk_audio_prompt=ref_audio, text="你好，我们开始学习吧。", lang="ZH", output_path=str(tmp))
    tmp.unlink(missing_ok=True)

    records = []
    sr_out = 22050
    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]
        out_path = OUT_DIR / f"{sid}.wav"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tts.infer(
            spk_audio_prompt=ref_audio,
            text=text,
            lang="ZH",
            output_path=str(out_path),
            duration_factor=1.0,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        info = sf.info(str(out_path))
        dur = info.duration
        sr_out = info.samplerate
        records.append({
            "id": sid,
            "file": f"audio/indextts25/{sid}.wav",
            "duration_s": round(dur, 2),
            "gen_time_s": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
        })
        print(f"[indextts25] {sid}: dur={dur:.2f}s gen={elapsed:.3f}s rtf={elapsed/dur:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    result = {
        "key": "indextts25",
        "name": "IndexTTS-2.5 (0.8B)",
        "org": "Bilibili IndexTeam",
        "params": "0.8B GPT + Flow + BigVGAN",
        "license": "Bilibili Model License（非 Apache-2.0，商用需核对协议）",
        "sample_rate": int(sr_out),
        "streaming": "整句合成（官方无原生流式首包，长文按句拼接）",
        "voice_info": "统一参考女声零样本克隆（支持情感向量与拼音纠错）",
        "device": "cuda (bf16)",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "B站2026新版，中文断句节奏与中英混读口碑高；但显存占用偏大且无原生流式，商用需留意协议。",
        "samples": records,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
