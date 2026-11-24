"""VoxCPM2 voice reference regression checks, without importing torch or loading weights."""
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.voice.tts import TTS


class Tensor:
    def squeeze(self, _):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.full(7680, .125, dtype=np.float32)


def fake_voxcpm(monkeypatch, *, fail_cache=False):
    loads, builds, calls, closed = [], [], [], []
    cache = {"mode": "reference"}

    def build(**kwargs):
        builds.append(kwargs)
        if fail_cache:
            raise ValueError("invalid reference")
        return cache

    def stream(**kwargs):
        calls.append(kwargs)
        try:
            yield Tensor(), None, None
            yield Tensor(), None, None
        finally:
            closed.append(True)

    inner = SimpleNamespace(sample_rate=48000, build_prompt_cache=build,
                            generate_with_prompt_cache_streaming=stream)

    def load(*args, **kwargs):
        loads.append((args, kwargs))
        return SimpleNamespace(tts_model=inner)

    monkeypatch.setitem(sys.modules, "voxcpm", SimpleNamespace(VoxCPM=SimpleNamespace(from_pretrained=load)))
    return SimpleNamespace(loads=loads, builds=builds, calls=calls, closed=closed, cache=cache)


def test_default_voice_asset_is_native_48k():
    settings = Settings(_env_file=None)
    with wave.open(str(settings.tts_ref_audio)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
        assert 3 <= wav.getnframes() / wav.getframerate() <= 30
    assert not settings.tts_ref_text


async def test_voxcpm_reuses_fixed_reference_across_turns(monkeypatch):
    fake = fake_voxcpm(monkeypatch)
    settings = Settings(_env_file=None, tts_provider="voxcpm2", tts_speed=1)
    tts = TTS(settings, SimpleNamespace())
    for text in ("先检查移项。", "这一次检查单位。"):
        pcm = b"".join([part async for part in tts.stream(text)])
        assert len(pcm) == 2 * 7680 * 2
        assert np.frombuffer(pcm, dtype="<i2")[0] == 4095
    assert len(fake.loads) == len(fake.builds) == 1
    assert fake.builds == [{"reference_wav_path": str(settings.tts_ref_audio)}]
    assert [c["target_text"] for c in fake.calls] == ["先检查移项。", "这一次检查单位。"]
    assert all(c["prompt_cache"] is fake.cache for c in fake.calls)
    assert all(c["cfg_value"] == 2 and c["inference_timesteps"] == 10 for c in fake.calls)
    assert len(fake.closed) == 2


async def test_missing_reference_fails_without_random_voice(monkeypatch, tmp_path):
    fake = fake_voxcpm(monkeypatch)
    settings = Settings(_env_file=None, tts_provider="voxcpm2", tts_ref_audio=tmp_path / "missing.wav")
    tts = TTS(settings, SimpleNamespace())
    with pytest.raises(FileNotFoundError):
        await anext(tts.stream("测试"))
    assert tts.failed and not tts.available
    assert not fake.loads and not fake.calls


def test_cache_failure_does_not_publish_unanchored_model(monkeypatch):
    fake = fake_voxcpm(monkeypatch, fail_cache=True)
    tts = TTS(Settings(_env_file=None, tts_provider="voxcpm2"), SimpleNamespace())
    with pytest.raises(ValueError, match="invalid reference"):
        tts._ensure_voxcpm2()
    assert tts.model is None and tts.prompt_cache is None
    assert not fake.calls


def test_explicit_transcript_uses_continuation(monkeypatch):
    fake = fake_voxcpm(monkeypatch)
    settings = Settings(_env_file=None, tts_provider="voxcpm2", tts_ref_text="参考文字。")
    tts = TTS(settings, SimpleNamespace())
    tts._ensure_voxcpm2()
    assert fake.builds == [{"prompt_text": "参考文字。", "prompt_wav_path": str(settings.tts_ref_audio)}]


def test_orphan_reference_text_is_rejected(monkeypatch):
    fake = fake_voxcpm(monkeypatch)
    settings = Settings(_env_file=None, tts_provider="voxcpm2", tts_ref_audio=None, tts_ref_text="参考文字。")
    with pytest.raises(ValueError, match="TTS_REF_AUDIO"):
        TTS(settings, SimpleNamespace())._ensure_voxcpm2()
    assert not fake.loads
