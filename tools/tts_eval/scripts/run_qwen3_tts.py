import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/home/ubur/dahetao")
sys.path.insert(0, str(ROOT / "backend"))

from faster_qwen3_tts import FasterQwen3TTS
from app.voice.normalizer import SentenceSplitter, normalize_tts, speech_instruct
from app.voice.tempo import Tempo

EVAL_DIR = ROOT / "tools" / "tts_eval"
DATA = json.loads((EVAL_DIR / "texts.json").read_text(encoding="utf-8"))
OUT_CUR = EVAL_DIR / "audio" / "qwen3_tts_current"
OUT_WHOLE = EVAL_DIR / "audio" / "qwen3_tts_whole"
OUT_CUR.mkdir(parents=True, exist_ok=True)
OUT_WHOLE.mkdir(parents=True, exist_ok=True)


def run_streaming_chunks(model, text, chunk_size=4, speed=1.2):
    """复现当前线上逻辑：SentenceSplitter 按逗号切短句 + chunk_size=4 + libsonic 1.2x"""
    splitter = SentenceSplitter()
    segs = splitter.feed(text)
    tail = splitter.finish()
    if tail:
        segs.append(tail)

    all_pcm = bytearray()
    sr = 24000
    for seg in segs:
        seg_norm = normalize_tts(seg)
        if not seg_norm:
            continue
        tempo = Tempo(speed) if speed != 1.0 else None
        try:
            for audio, sr_out, _ in model.generate_custom_voice_streaming(
                text=seg_norm,
                speaker="Vivian",
                language="Auto",
                chunk_size=chunk_size,
                instruct=speech_instruct(seg_norm),
            ):
                sr = sr_out
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                data = np.asarray(audio, dtype=np.float32).reshape(-1)
                pcm = (np.clip(data, -1, 1) * 32767).astype("<i2").tobytes()
                if tempo:
                    out = tempo.feed(pcm)
                    if out:
                        all_pcm.extend(out)
                else:
                    all_pcm.extend(pcm)
            if tempo:
                t_out = tempo.finish()
                if t_out:
                    all_pcm.extend(t_out)
        finally:
            if tempo:
                tempo.close()
    wav = np.frombuffer(bytes(all_pcm), dtype="<i2").astype(np.float32) / 32767.0
    return wav, sr, len(segs)


def run_whole(model, text):
    """同模型对照：整段一次性生成、不按逗号切碎、1.0x 原速"""
    text_norm = normalize_tts(text)
    chunks = []
    sr = 24000
    for audio, sr_out, _ in model.generate_custom_voice_streaming(
        text=text_norm,
        speaker="Vivian",
        language="Auto",
        chunk_size=12,
        instruct=speech_instruct(text_norm),
    ):
        sr = sr_out
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    wav = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
    return wav, sr


def main():
    torch.cuda.reset_peak_memory_stats()
    model_path = str(ROOT / "models" / "Qwen3-TTS-12Hz-1.7B-CustomVoice")
    t_load0 = time.perf_counter()
    model = FasterQwen3TTS.from_pretrained(model_path)
    load_s = time.perf_counter() - t_load0

    # Warmup
    for _ in model.generate_custom_voice_streaming(
        text="你好，我们开始学习吧。",
        speaker="Vivian",
        language="Auto",
        chunk_size=4,
        instruct=speech_instruct("你好"),
    ):
        pass

    cur_records = []
    whole_records = []
    sr_out = 24000

    for sample in DATA["samples"]:
        sid = sample["id"]
        text = sample["text"]

        # 1. 线上现状：逗号切碎 + chunk=4 + 1.2x
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav_cur, sr_out, n_segs = run_streaming_chunks(model, text, chunk_size=4, speed=1.2)
        torch.cuda.synchronize()
        t_cur = time.perf_counter() - t0
        dur_cur = len(wav_cur) / sr_out
        sf.write(OUT_CUR / f"{sid}.wav", wav_cur, sr_out)
        cur_records.append({
            "id": sid,
            "file": f"audio/qwen3_tts_current/{sid}.wav",
            "duration_s": round(dur_cur, 2),
            "gen_time_s": round(t_cur, 3),
            "rtf": round(t_cur / max(dur_cur, 1e-6), 4),
            "segments": n_segs,
        })
        print(f"[qwen3_tts_current] {sid}: segs={n_segs} dur={dur_cur:.2f}s gen={t_cur:.3f}s rtf={t_cur/dur_cur:.4f}")

        # 2. 同模型整段 1.0x 对照
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav_w, sr_out = run_whole(model, text)
        torch.cuda.synchronize()
        t_w = time.perf_counter() - t0
        dur_w = len(wav_w) / sr_out
        sf.write(OUT_WHOLE / f"{sid}.wav", wav_w, sr_out)
        whole_records.append({
            "id": sid,
            "file": f"audio/qwen3_tts_whole/{sid}.wav",
            "duration_s": round(dur_w, 2),
            "gen_time_s": round(t_w, 3),
            "rtf": round(t_w / max(dur_w, 1e-6), 4),
        })
        print(f"[qwen3_tts_whole]   {sid}: dur={dur_w:.2f}s gen={t_w:.3f}s rtf={t_w/dur_w:.4f}")

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    meta_cur = {
        "key": "qwen3_tts_current",
        "name": "【当前线上基线】Qwen3-TTS-1.7B（逗号切句+1.2x）",
        "org": "Qwen（项目当前部署配置）",
        "params": "1.7B",
        "license": "Apache-2.0",
        "sample_rate": int(sr_out),
        "streaming": "流式 chunk_size=4 + SentenceSplitter 6/15字切句 + libsonic 1.2x",
        "voice_info": "内置音色 Vivian + speech_instruct",
        "device": "cuda (faster_qwen3_tts)",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "严格复现项目当前线上代码行为：按逗号每6~15字切一段独立合成，再用libsonic做1.2倍加速，容易出现段间断气与语气跳变。",
        "samples": cur_records,
    }
    meta_whole = {
        "key": "qwen3_tts_whole",
        "name": "【同模型对照】Qwen3-TTS-1.7B（整段不切句 1.0x）",
        "org": "Qwen（同模型去切碎/去变速）",
        "params": "1.7B",
        "license": "Apache-2.0",
        "sample_rate": int(sr_out),
        "streaming": "整段输入 chunk_size=12，原速 1.0x",
        "voice_info": "内置音色 Vivian + speech_instruct",
        "device": "cuda (faster_qwen3_tts)",
        "load_time_s": round(load_s, 2),
        "vram_peak_mb": peak_mb,
        "notes": "与线上完全相同的权重与音色，仅去掉逗号切碎和libsonic 1.2x变速，用于区分「模型本身上限」与「工程切句副作用」。",
        "samples": whole_records,
    }
    (OUT_CUR / "meta.json").write_text(json.dumps(meta_cur, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_WHOLE / "meta.json").write_text(json.dumps(meta_whole, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
