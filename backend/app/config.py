"""配置从项目根目录 .env 加载；密钥从不进入日志或前端。"""

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_file_encoding="utf-8")
    camera_backend: str = "auto"
    camera_index: int = 0
    camera_width: int = 1920
    camera_height: int = 1080
    camera_rotate: int = 90
    templates_dir: Path = ROOT / "data/templates"
    fixture_template: Path | None = None
    homework_mistakes_path: Path | None = None
    mock_captures_dir: Path = ROOT / "data/mock_captures"
    hwr_base_url: str = "http://127.0.0.1:8001/v1"
    hwr_model: str = "Qwen3.5-2B"
    hwr_api_key: SecretStr = SecretStr("")
    ocr_base_url: str = "http://127.0.0.1:8002/v1"
    ocr_model: str = "PaddleOCR-VL-1.8"
    freeform_ocr_enabled: bool = True
    freeform_only: bool = False  # True 时跳过整页模板匹配，强制走无模板整页 OCR（仍可用内置题库单题秒判）
    question_bank_enabled: bool = True  # True 时命中内置题库可本地秒判对错并向 LLM 传标准答案辅助流式讲解
    freeform_ocr_provider: str = "auto"  # auto | ocr_vllm | local_vlm | cloud_vl
    freeform_vlm_model: str = "qwen3-vl-plus"
    freeform_prefer_cloud_vl: bool = False
    cloud_llm_base_url: str = "https://api.dahetao.org/v1"
    cloud_llm_model: str = "qwen3.8-27b"
    cloud_llm_api_key: SecretStr = SecretStr("")
    cloud_first_token_timeout: float = 8.0
    cloud_total_timeout: float = 40.0
    cloud_concurrency: int = Field(default=8, ge=1, le=32)  # 整页题目分批并发上限
    cloud_retries: int = Field(default=2, ge=0, le=5)  # 首包前失败（429/5xx/网络）自动重试
    hwr_timeout: float = 25.0
    stt_provider: str = "sensevoice" if sys.platform == "darwin" else "qwen3_asr"
    stt_device: str = "cpu" if sys.platform == "darwin" else "cuda"
    stt_base_url: str = "http://127.0.0.1:8003/v1"
    stt_model: str = "Qwen3-ASR-1.7B"
    stt_api_key: SecretStr = SecretStr("")
    stt_timeout: float = 10.0
    tts_provider: str = "mock"
    tts_warmup: bool = False  # 4090启动脚本开启；Mac默认不加载模型
    tts_voice: str = "Vivian"
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    tts_full_text: bool = True  # True 时等完整回答生成后一次性送入 TTS，消除句间衔接停顿
    tts_full_text_max_chars: int = Field(default=600, ge=100, le=4000)  # 仅超长回答时按句末标点兜底分段
    chat_max_chars: int = Field(default=12000, ge=1000, le=40000)  # 有界文字缓存，非默认回答目标长度
    tts_device: str = "cuda"
    tts_base_url: str = "http://127.0.0.1:8004/v1"
    tts_api_key: SecretStr = SecretStr("")
    kokoro_voice: str = "zf_xiaobei"
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    # 固定测试台 Voice Design 合成的女老师声线；仅 VoxCPM2 使用，None 可显式启用随机捏声。
    tts_ref_audio: Path | None = ROOT / "backend/assets/tts/teacher.wav"
    tts_ref_text: str = ""
    tts_voice_design: str = "(温柔清晰的年轻女老师，语调平实自然，语速适中，吐字清楚，耐心讲解)"
    tts_voxcpm_steps: int = Field(default=10, ge=4, le=30)
    tts_voxcpm_cfg: float = Field(default=2.0, ge=1.0, le=5.0)
    auto_capture: bool = True
    auto_grade: bool = True
    auto_stable_seconds: float = Field(default=1.00, ge=0.2, le=5.0)
    auto_fast_stable_seconds: float = Field(default=0.80, ge=0.15, le=5.0)
    auto_change_ratio: float = Field(default=0.065, ge=0.005, le=0.5)
    auto_min_sharpness: float = Field(default=25, ge=1, le=500)
    auto_rearm_seconds: float = Field(default=0.30, ge=0.1, le=2.0)
    auto_hand_clear_seconds: float = Field(default=0.20, ge=0.0, le=2.0)
    recording_enabled: bool = False
    recordings_dir: Path = ROOT / "data/capture_recordings"
    recording_fps: int = Field(default=15, ge=5, le=30)
    recording_max_seconds: float = Field(default=60, ge=1, le=120)
    recording_max_bytes: int = 250 * 1024 * 1024
    recording_total_bytes: int = 2 * 1024 * 1024 * 1024
    recording_min_free_bytes: int = 512 * 1024 * 1024
    voice_mode: str = "vad"
    vad_end_silence_ms: int = Field(default=700, ge=200, le=3000)
    companion_enabled: bool = True
    companion_voice_enabled: bool = True
    companion_check_interval_s: float = Field(default=2.0, ge=0.2, le=60.0)
    companion_phone_confirm_hits: int = Field(default=2, ge=1, le=10)
    companion_alert_cooldown_s: float = Field(default=30.0, ge=0.0, le=600.0)
    companion_posture_cooldown_s: float = Field(default=25.0, ge=0.0, le=600.0)
    companion_posture_hold_seconds: float = Field(default=5.0, ge=0.5, le=60.0)
    companion_away_seconds: float = Field(default=45.0, ge=5.0, le=600.0)
    companion_idle_seconds: float = Field(default=180.0, ge=10.0, le=1800.0)
    phone_detector_backend: Literal["auto", "onnx", "local_vlm", "heuristic"] = "auto"
    phone_detector_onnx: Path | None = None
    posture_backend: Literal["mediapipe", "rtmw3d"] = "rtmw3d"
    posture_device: Literal["auto", "cuda", "cpu"] = "auto"
    posture_models_dir: Path = ROOT / "models/mediapipe"
    posture_pose_model: str = "pose_landmarker_heavy.task"
    posture_face_model: str = "face_landmarker.task"
    posture_rtmlib_dir: Path = ROOT / "models/rtmlib"
    posture_rtmw3d_model: str = "rtmw3d-x-384x288.onnx"
    posture_rtm_det_model: str = "yolox_tiny.onnx"
    posture_max_width: int = Field(default=640, ge=320, le=1280)
    thermal_printer_device: str = ""  # 可选 ESC/POS 热敏打印机设备路径（空则自动回退浏览器小票打印）
    opencv_threads: int = 2
    max_upload_bytes: int = 20 * 1024 * 1024
