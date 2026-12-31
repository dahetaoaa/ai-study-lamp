#!/usr/bin/env python3
"""Qwen3-ASR-1.7B 的 CPU 推理服务（OpenAI 兼容 /v1/audio/transcriptions，不占用 GPU）。

本地 checkpoint 是 thinker 前缀版，需重映射到 transformers 的 Qwen3ASR 结构。
启动：.venv-vllm/bin/python deploy/asr_cpu_server.py
"""

import dataclasses
import io
import json
import os
import threading
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen3ASRConfig,
    Qwen3ASREncoderConfig,
    Qwen3ASRForConditionalGeneration,
)
from transformers.audio_utils import make_audio_chat_template_content

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("QWEN_ASR_MODEL", os.path.join(ROOT, "models", "Qwen3-ASR-1.7B"))
HOST = os.environ.get("ASR_HOST", "127.0.0.1")
PORT = int(os.environ.get("ASR_PORT", "8003"))
THREADS = int(os.environ.get("ASR_CPU_THREADS", "16"))
MODEL_NAME = "Qwen3-ASR-1.7B"
SAMPLE_RATE = 16000
MAX_SECONDS = 30

torch.set_num_threads(THREADS)
torch.set_grad_enabled(False)
LOCK = threading.Lock()


def remap_key(key: str) -> str:
    key = key[len("thinker."):]
    if key.startswith("model."):
        return "model.language_model." + key[len("model."):]
    if key.startswith("audio_tower.proj1."):
        return "model.multi_modal_projector.linear_1." + key.split("proj1.", 1)[1]
    if key.startswith("audio_tower.proj2."):
        return "model.multi_modal_projector.linear_2." + key.split("proj2.", 1)[1]
    if key.startswith(("audio_tower.", "multi_modal_projector.")):
        return "model." + key
    return key


def load_model():
    raw = json.load(open(os.path.join(MODEL_PATH, "config.json")))["thinker_config"]
    fields = {f.name for f in dataclasses.fields(Qwen3ASREncoderConfig)}
    audio_cfg = Qwen3ASREncoderConfig(**{k: v for k, v in raw["audio_config"].items() if k in fields})
    text_cfg = AutoConfig.for_model(**raw["text_config"])
    config = Qwen3ASRConfig(
        audio_config=audio_cfg, text_config=text_cfg, audio_token_id=raw["audio_token_id"]
    )
    model = Qwen3ASRForConditionalGeneration(config).eval()
    weights = {}
    for name in sorted(os.listdir(MODEL_PATH)):
        if name.endswith(".safetensors"):
            weights.update(load_file(os.path.join(MODEL_PATH, name)))
    model.load_state_dict({remap_key(k): v.float() for k, v in weights.items()}, strict=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    return model, processor


def decode_audio(payload: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        count = int(round(len(audio) * SAMPLE_RATE / sr))
        source = np.arange(len(audio), dtype=np.float32)
        audio = np.interp(np.linspace(0, len(audio) - 1, count), source, audio).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def transcribe_chunk(model, processor, audio: np.ndarray, prompt: str) -> str:
    if audio.size == 0:
        return ""
    # 该版本的编码器要求 mel 帧数为 n_window*2=100 的整数倍，即音频补齐到整秒
    pad = int(np.ceil(len(audio) / SAMPLE_RATE) * SAMPLE_RATE) - len(audio)
    if pad:
        audio = np.concatenate([audio, np.zeros(pad, dtype=np.float32)])
    messages = []
    if prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": prompt}]})
    messages.append({"role": "user", "content": [make_audio_chat_template_content(audio)]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=audio, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    return processor.decode(output, return_format="transcription_only")[0].strip()


def transcribe(model, processor, audio: np.ndarray, prompt: str) -> str:
    window = MAX_SECONDS * SAMPLE_RATE
    if len(audio) <= window:
        return transcribe_chunk(model, processor, audio, prompt)
    texts = []
    for start in range(0, len(audio), window):
        texts.append(transcribe_chunk(model, processor, audio[start:start + window], prompt))
    return "".join(texts)


app = FastAPI(title="Qwen3-ASR CPU Server")
asr_model, processor = load_model()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": "cpu", "threads": THREADS}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]}


@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(""),
    prompt: str = Form(""),
    language: str = Form(""),
    response_format: str = Form("json"),
    temperature: str = Form("0"),
):
    audio = decode_audio(file.file.read())
    prompt = prompt.strip()[:24000]
    started = time.time()
    with LOCK:
        text = transcribe(asr_model, processor, audio, prompt)
    print(
        f"[asr] 音频 {len(audio) / SAMPLE_RATE:.2f}s 耗时 {time.time() - started:.2f}s "
        f"文本 {len(text)} 字: {text[:40]}",
        flush=True,
    )
    return {"text": text}


if __name__ == "__main__":
    print(f"[asr] 已加载 {MODEL_PATH}，CPU {THREADS} 线程，监听 {HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
