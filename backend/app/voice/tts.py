"""可中止的TTS适配器；生产者线程持锁，取消后不再产生旧轮次音频。"""

import asyncio
import importlib.util
import logging
import queue
import re
import threading
from contextlib import aclosing
from pathlib import Path
from time import perf_counter

import numpy as np

from app.voice.normalizer import normalize_tts, speech_instruct
from app.voice.tempo import Tempo


class TTS:
    def __init__(self, settings, clients):
        self.settings = settings
        self.clients = clients
        self.model = None
        self.prompt_cache = None
        self.failed = False
        self.warmed = False
        self.warmup_ms = None
        self.lock = threading.Lock()

    async def warmup(self):
        """预热失败保持文字服务可用，但健康检查必须标红。"""
        if self.warmed:
            return
        started = perf_counter()
        try:
            size = 0
            async for pcm in self.stream("你好，我们开始学习吧。"):
                size += len(pcm)
            if not size:
                raise ValueError("TTS预热未产生音频")
            self.warmed = True
            self.warmup_ms = round((perf_counter() - started) * 1000, 2)
            logging.getLogger(__name__).info("TTS warmup complete: %.2f ms", self.warmup_ms)
        except Exception as error:  # noqa: BLE001 — 失败标红，保留文字/批改服务
            self.failed = True
            logging.getLogger(__name__).error("TTS warmup failed (%s)", type(error).__name__)

    @property
    def sample_rate(self):
        if self.settings.tts_provider == "voxcpm2":
            if self.model is not None and hasattr(self.model, "tts_model"):
                return int(self.model.tts_model.sample_rate)
            return 48000
        return 24000

    @property
    def available(self):
        module = {
            "kokoro": "kokoro",
            "qwen3_tts": "faster_qwen3_tts",
            "voxcpm2": "voxcpm",
            "mock": None,
            "vllm_omni": None,
        }.get(self.settings.tts_provider, "missing_tts_provider")
        return not self.failed and (module is None or importlib.util.find_spec(module) is not None)

    def _ensure_voxcpm2(self):
        if self.model is not None:
            return
        from voxcpm import VoxCPM

        # 配错参考音时必须报错，不能静默回退为每轮随机 Voice Design。
        ref_audio = self.settings.tts_ref_audio
        ref_path = str(ref_audio) if ref_audio is not None else None
        if ref_path is not None and not Path(ref_path).is_file():
            raise FileNotFoundError(f"TTS参考音频不存在: {ref_path}")
        ref_text = (self.settings.tts_ref_text or "").strip()
        if ref_text and not ref_path:
            raise ValueError("TTS_REF_TEXT需要TTS_REF_AUDIO")
        model_ref = str(self.settings.tts_model)
        local_only = Path(model_ref).exists()
        model = VoxCPM.from_pretrained(
            model_ref,
            load_denoiser=False,
            local_files_only=local_only,
            optimize=False,
        )
        if ref_path and ref_text:
            prompt_cache = model.tts_model.build_prompt_cache(
                prompt_text=ref_text,
                prompt_wav_path=ref_path,
            )
        elif ref_path:
            # reference 模式隔离参考音内容，只固定音色，不复读参考文本。
            prompt_cache = model.tts_model.build_prompt_cache(reference_wav_path=ref_path)
        else:
            prompt_cache = None
        # 两者一起就绪后才发布，避免建缓存失败后继续用无参考模型。
        self.model, self.prompt_cache = model, prompt_cache

    def generate(self, text):
        provider = self.settings.tts_provider
        if provider == "mock":
            yield np.zeros(2400, np.float32), 24000
        elif provider == "kokoro":
            if self.model is None:
                from kokoro import KPipeline

                self.model = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh")
            for _, _, audio in self.model(text, voice=self.settings.kokoro_voice):
                yield audio, 24000
        elif provider == "qwen3_tts":
            if self.model is None:
                from faster_qwen3_tts import FasterQwen3TTS

                # 库按平台选择CUDA或GGML；模型路径可指向本地离线目录。
                self.model = FasterQwen3TTS.from_pretrained(self.settings.tts_model)
            for audio, sr, _ in self.model.generate_custom_voice_streaming(
                text=text,
                speaker=self.settings.tts_voice,
                language="Auto",
                chunk_size=4,
                instruct=speech_instruct(text),
            ):
                yield audio, sr
        elif provider == "voxcpm2":
            self._ensure_voxcpm2()
            clean_text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
            if not clean_text:
                return
            if self.prompt_cache is None and self.settings.tts_voice_design:
                clean_text = self.settings.tts_voice_design + clean_text
            sr = int(self.model.tts_model.sample_rate)
            # 使用库公开的缓存流式接口，复用同一参考音，不累积上一轮生成的声线。
            stream = self.model.tts_model.generate_with_prompt_cache_streaming(
                target_text=clean_text,
                prompt_cache=self.prompt_cache,
                cfg_value=float(self.settings.tts_voxcpm_cfg),
                inference_timesteps=int(self.settings.tts_voxcpm_steps),
            )
            try:
                for wav, _, _ in stream:
                    yield wav.squeeze(0).cpu().numpy(), sr
            finally:
                stream.close()
        else:
            raise ValueError("未知TTS_PROVIDER")

    async def stream(self, text):
        # 加速在服务端应用，WebAudio保持1倍播放，避免升调和重复加速。
        speed = self.settings.tts_speed if self.settings.tts_provider != "mock" else 1.0
        tempo = Tempo(speed, sample_rate=self.sample_rate) if speed != 1.0 else None
        try:
            async with aclosing(self._native_stream(text)) as source:
                async for pcm in source:
                    output = tempo.feed(pcm) if tempo else pcm
                    if output:
                        yield output
            if tempo:
                tail = tempo.finish()
                if tail:
                    yield tail
        finally:
            if tempo:
                tempo.close()

    async def _native_stream(self, text):
        text = normalize_tts(text)
        if not text:
            return
        target_sr = self.sample_rate
        if self.settings.tts_provider == "vllm_omni":
            key = self.settings.tts_api_key.get_secret_value()
            headers = {"Authorization": "Bearer " + key} if key else {}
            async with self.clients.http.stream(
                "POST",
                self.settings.tts_base_url.rstrip("/") + "/audio/speech",
                headers=headers,
                json={
                    "model": self.settings.tts_model,
                    "input": text,
                    "voice": self.settings.tts_voice,
                    "response_format": "pcm",
                    "stream": True,
                    "stream_format": "audio",
                    "sample_rate": target_sr,
                    "instructions": speech_instruct(text),
                },
                timeout=30,
            ) as response:
                response.raise_for_status()
                pending = b""
                async for data in response.aiter_bytes(chunk_size=7680):
                    pending += data
                    usable = len(pending) // 2 * 2
                    if usable:
                        yield pending[:usable]
                        pending = pending[usable:]
                if pending:
                    raise ValueError("TTS返回非PCM16对齐数据")
            return
        stop = threading.Event()
        chunks = queue.Queue(maxsize=6)
        chunk_bytes = (target_sr * 2 * 320 // 1000) // 2 * 2

        def put(value):
            while not stop.is_set():
                try:
                    chunks.put(value, timeout=0.05)
                    return
                except queue.Full:
                    pass

        def produce():
            # 取消等待中的轮次时，不会偷偷加载或继续计算模型。
            while not stop.is_set():
                if self.lock.acquire(timeout=0.05):
                    break
            else:
                return
            generator = None
            resampler = None
            resampler_sr = None

            def emit_pcm(samples):
                if len(samples) == 0:
                    return
                pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
                for offset in range(0, len(pcm), chunk_bytes):
                    put(pcm[offset : offset + chunk_bytes])

            try:
                if stop.is_set():
                    return
                generator = self.generate(text)
                for audio, sr in generator:
                    if stop.is_set():
                        break
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    data = np.asarray(audio, dtype=np.float32).reshape(-1)
                    if sr != target_sr:
                        if resampler_sr != sr:
                            resampler_sr = sr
                            try:
                                import soxr

                                resampler = soxr.ResampleStream(sr, target_sr, 1, dtype="float32")
                            except ImportError:
                                resampler = None
                        if resampler is not None:
                            data = resampler.resample_chunk(data, last=False).reshape(-1)
                        else:
                            data = np.interp(
                                np.arange(round(len(data) * target_sr / sr)) * sr / target_sr,
                                np.arange(len(data)),
                                data,
                            )
                    emit_pcm(data)
                if resampler is not None and not stop.is_set():
                    tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True).reshape(-1)
                    emit_pcm(tail)
                put(None)
            except Exception as error:
                self.failed = True
                put(error)
            finally:
                if generator is not None:
                    generator.close()
                self.lock.release()

        thread = threading.Thread(target=produce, name="tts-producer", daemon=True)
        thread.start()
        try:
            while True:
                # 非阻塞轮询避免取消协程后线程池永久卡在queue.get。
                try:
                    item = chunks.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.005)
                    continue
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
