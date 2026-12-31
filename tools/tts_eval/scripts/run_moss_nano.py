import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForCausalLM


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
REPO_DIR = EVAL_DIR / "repos" / "MOSS-TTS-Nano"
sys.path.insert(0, str(REPO_DIR))

DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_DIR = EVAL_DIR / "audio" / "moss_tts_nano"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ckpt = str(EVAL_DIR / "models" / "MOSS-TTS-Nano")
    tok_path = str(EVAL_DIR / "models" / "MOSS-Audio-Tokenizer-Nano")
    ref_audio = DATA["ref_audio"]

    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True)
    model.to(device=device, dtype=dtype)
    model._set_attention_implementation("sdpa")
    model.eval()
    load_s = time.perf_counter() - t_load0

    # Warmup
    tmp_wav = OUT_DIR / "_warmup.wav"
    torch.manual_seed(42)
    model.inference(
        text="你好，我们开始学习吧。",
        output_audio_path=str(tmp_wav),
        mode="voice_clone",
        prompt_audio_path=ref_audio,
        audio_tokenizer_type="moss-audio-tokenizer-nano",
        audio_tokenizer_pretrained_name_or_path=tok_path,
        device=device,
        max_new_frames=250,
        do_sample=True,
        use_kv_cache=True,
        text_temperature=1.0,
        text_top_p=1.0,
        text_top_k=50,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=25,
        audio_repetition_penalty=1.2,
    )
    tmp_wav.unlink(missing_ok=True)

    records = []
    sr_out = 24000
    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]
        out_path = OUT_DIR / f"{sid}.wav"
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.inference(
            text=text,
            output_audio_path=str(out_path),
            mode="voice_clone",
            prompt_audio_path=ref_audio,
            audio_tokenizer_type="moss-audio-tokenizer-nano",
            audio_tokenizer_pretrained_name_or_path=tok_path,
            device=device,
            max_new_frames=600,
            voice_clone_max_text_tokens=120,
            do_sample=True,
            use_kv_cache=True,
            text_temperature=1.0,
            text_top_p=1.0,
            text_top_k=50,
            audio_temperature=0.8,
            audio_top_p=0.95,
            audio_top_k=25,
            audio_repetition_penalty=1.2,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        info = sf.info(str(out_path))
        dur = info.duration
        sr_out = info.samplerate
        records.append({
            "id": sid,
            "file": f"audio/moss_tts_nano/{sid}.wav",
            "duration_s": round(dur, 2),
            "gen_time_s": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
        })
        print(f"[moss_tts_nano] {sid}: dur={dur:.2f}s gen={elapsed:.3f}s rtf={elapsed/dur:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device.type == "cuda" else 0.0
    result = {
        "key": "moss_tts_nano",
        "name": "MOSS-TTS-Nano (0.1B)",
        "org": "OpenMOSS / MOSI.AI",
        "params": "0.1B (100M)",
        "license": "Apache-2.0",
        "sample_rate": sr_out,
        "streaming": "支持低延迟流式（可纯 CPU 实时）",
        "voice_info": "统一参考女声零样本克隆",
        "device": str(device),
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "2026年4月发布的超轻量100M多语言TTS，显存极小，可放CPU运行彻底释放4090D显存。",
        "samples": records,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
