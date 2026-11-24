# 固定女老师声线

`teacher.wav` 是项目 TTS 测试台中 VoxCPM2 **自然语言捏声线**的 `s1_math.wav` 原样副本，不是测试台的另一个「音色克隆」模型条目，也不是用户录音。

- 来源：`tools/tts_eval/audio/voxcpm2_design/s1_math.wav`
- 生成脚本：`tools/tts_eval/scripts/run_voxcpm2.py`
- 模型：`openbmb/VoxCPM2`，CFG 2.0，10 步，未加载降噪器
- 提示词：`(温柔清晰的年轻女老师，语调平实自然，语速适中，吐字清楚，耐心讲解)`
- 格式：48,000 Hz，单声道 PCM16，22.24 秒
- SHA256：`e26e7861fc555130fb2791478d0ccb61fd990aadb850df4489e162b7d9e2b1aa`

项目用 VoxCPM2 的 reference-only 模式提取声线，只构建一次缓存，并在所有轮次复用同一参考，不用上一轮生成音频作为下一轮参考，避免音色累积漂移。无需运行 8090 测试台，也不依赖其目录。

`TTS_REF_AUDIO` 可指定其他本地参考音。默认不设 `TTS_REF_TEXT`；有完整且准确的参考文本时才设置它，以改用 continuation 模式。参考文件缺失或缓存构建失败会使 TTS 健康检查失败，不会静默退回随机声线。
