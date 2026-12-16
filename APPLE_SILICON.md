# Seed-VC 在 Apple Silicon 上的使用与验证

## 快速开始

在仓库根目录使用原生 arm64 Python。以下命令沿用当前项目的 Mac 依赖，实测环境是 Python 3.11、macOS 15.8.3、Apple M1 和 16 GiB 统一内存。

```bash
python -m pip install -r requirements.txt
python -c 'import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())'
python inference.py --source examples/source/yae_0.wav --target examples/reference/teio_0.wav
```

第二行应输出 `arm64 2.8.0 True`。默认使用 10 步扩散。首次运行需要下载权重并编译 Metal 着色器。已完整缓存权重后，可设置 `HF_HUB_OFFLINE=1` 离线运行。通过项目下载函数取得的权重保存在 `./checkpoints`。Transformers 等库使用 `./checkpoints/hf_cache` 作为默认缓存目录，已有的 `HF_HUB_CACHE`、`HUGGINGFACE_HUB_CACHE` 和 `HF_HOME` 设置会保留。

| 需求 | 操作 | 影响 |
|---|---|---|
| 启用 BigVGAN 加速 | 默认开启 | 匹配的 MPS 层使用两个 Metal 内核完成上采样、SnakeBeta 和下采样 |
| 排查 Metal 问题 | `SEED_VC_METAL=0 python inference.py ...` | 只关闭自定义着色器，仍在 MPS 上执行 PyTorch 算子 |
| 检查半精度问题 | `--fp16 false` | 关闭推理中的半精度选项，保留 FP32 声码器和 Metal 加速 |
| 降低 V1 WebUI 常驻内存 | `SEED_VC_LOW_MEMORY=1 python app.py --enable-v1` | 切换普通语音和 F0 模式时释放旧模型及参考缓存，再加载新模型 |
| 启用两个 WebUI 标签页 | `python app.py --enable-v1 --enable-v2` | 首次转换时按需加载模型。流式 MP3 输出需要本机能运行 FFmpeg |
| 使用实时后台线程 | `python real-time-gui.py --async-audio --audio-stats` | 额外缓冲一个音频块，停止后显示处理耗时分位数和错过的截止次数 |

### Metal 的适用范围

仅在推理模式或禁用梯度、模型处于 eval、输入为单样本 FP32 MPS 张量时尝试加速。支持对数参数的 SnakeBeta、2 倍上下采样及项目默认的 12 点滤波器和填充方式。内核会处理边界复制，非连续视图或非零偏移输入会先转为独立的连续存储。训练、CPU、其他激活和不匹配的配置使用原有 PyTorch 路径。若着色器 API 不可用，直接使用 PyTorch。编译或调用报错时记录警告并在本进程停用自定义内核。遇到非有限音频时转换会报错，可先用 `--fp16 false` 重试。

### 内存与长音频

- V1 的 CLI 和 WebUI 共享相同的加载与转换逻辑。F0 统一使用 `ema_v2` 权重。WebUI 中每个模型只保留最近一条参考音频的特征，以解码后的内容为键。MPS 建议工作集小于 8 GiB 时默认开启低内存模式，`SEED_VC_LOW_MEMORY=0` 可关闭。Python 调用方可用 `unload()` 释放引用。
- V1 参考音频最多读取 25 秒。源音频按 30 秒窗口提取语义特征，相邻窗口共用 5 秒上下文。按 STFT 参数直接计算帧数，免去完整的源 Mel。CLI 分块写入浮点 WAV，全部完成后替换目标文件。原始源音频和长度调节后的条件仍随录音长度增长，WebUI 也会保留完整结果。
- V2 纯音色模式首次加载省去 AR、窄码本及 KV 缓存。首次使用风格模式时换成完整模型，随后复用。宽窄码本共享 HuBERT 前向。MPS 逐步解码时按 128 个位置取整截取 KV，编译模式保持固定尺寸。CLI 直接输出 WAV。V2 纯音色转换也遵循 `--length-adjust`。非默认重复惩罚会作用于已生成的全部 token，风格转换结果可能随之变化。
- 扩散循环复用各步不变的条件，非因果注意力使用广播掩码。训练只加载所选目标所需的组件，V2 CFM 支持批量为 1 的尾批。小内存机器可从 `--batch-size 1 --num-workers 0` 开始。

### 实时模式

默认实时模型为 XLSR、Tiny DiT 与 HiFT。启动音频流前在 MPS 上预热，环形缓冲保留重采样上下文，语音检测判为持续静音的块跳过模型。MPS 路径在 CPU 上执行短窗口波形对齐。同步模式仍为默认选项。

`--async-audio` 让音频回调和推理分开运行。输入、输出各保留最新一块。处理跟不上时会丢块或补零，可能出现断音。`--audio-stats` 分别统计活动、静音和监听模式最近 4096 块的 P50/P95/P99 耗时与音频回调状态。可用实际设备比较 P95 和块时长，结合错过的截止次数判断是否需要增加块长。离线 RTF 无法代表麦克风到扬声器的延迟。

### 评估

```bash
python -m pip install -r requirements-eval-mac.txt
python eval.py --source /path/to/test-clean --target examples/reference
```

源目录需有 `index.tsv`，每行用制表符分隔文件 ID 与文本，并有同名的 `ID.wav`。评估还需对应的 ASR 和说话人模型。Mac 使用 CPU 运行 DNSMOS 的 ONNX 推理和 Mel 变换。默认说话人提取器为 WavLM。可选的 resemblyzer 依赖提供 `pkg_resources` 的 setuptools，`wavlm-large` 需要外部 UniSpeech 和 `--wavlm-checkpoint`。

## 复现实测

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/benchmark_mps.py --steps 10 5 --repeats 2
PYTHONPATH=. python tests/benchmark_mps.py --f0-condition --steps 5 --repeats 2
```

单元测试无需下载权重。基准脚本需要 V1 权重，固定源音频 `yae_0.wav`、参考音频 `teio_0.wav`、随机种子 42、CFG 0.7、长度系数 1、扩散 FP16 和声码器 FP32。F0 测试使用相同语音素材，关闭自动移调。每个配置先分别预热两条路径，再交替计时，输出对照音频到 `test_waves/benchmark-mps/`。RTF 是转换耗时与输出时长之比，越小越快。计时不含模型加载、文件读写和预热。

### M1 上的测量结果

2026-12-15 在上述设备上测得以下均值，每条输出长 10.9946 秒。

| 配置 | PyTorch MPS 的 RTF | 启用 Metal 的 RTF | 转换省时 | 波形差值 RMS |
|---|---:|---:|---:|---:|
| V1 22.05 kHz，10 步 | 1.383 | 0.971 | 29.8% | 1.12 × 10⁻⁶ |
| V1 22.05 kHz，5 步 | 1.038 | 0.628 | 39.5% | 1.47 × 10⁻⁶ |
| V1 F0 44.1 kHz，5 步 | 1.799 | 1.052 | 41.5% | 1.65 × 10⁻⁶ |

三组 Metal 输出相对 PyTorch 的最大逐样本绝对差小于 0.000070。10 步语音的转换时间接近音频时长，F0 路径仍略长。测试仅涵盖一台 M1 和一组对照素材，运行时负载、素材长度及设备会影响结果。数值对比不能代替试听。

另用真实 V1 权重验证了 33 秒分块输入、CPU 短音频和 WebUI 转换。

### 2026-12-16 回归验证

同一台 M1 上有 24 项单元测试通过。使用预训练权重完成了 V1 普通语音、F0 和 V2 音色、风格转换。V1 和 V2 WebUI 都返回了可读取的播放列表、音频分段和完整 WAV。另用本地 DNSMOS 模型检查了 V1 两种采样率的输出。

**微调**使用一段 2 秒的合成扫频信号，批量为 1。V1 的 Whisper Small 和 XLSR Tiny、V2 的单独 CFM 和联合 CFM + AR 均完成一步前向、反向、参数更新和保存。重新加载 V1 Whisper Small 和 V2 联合微调权重后可运行推理。这项检查仅覆盖训练流程，未验证多轮收敛或音质。

**实时回调**使用默认 XLSR、Tiny DiT、HiFT 和 FSMN-VAD 权重。将 `yae_0.wav` 前 5 秒复制为双声道，前后补静音，按 700 毫秒分块同步送入回调。参考音频取 `teio_0.wav` 前 3 秒。每组有 8 个活动块、4 个静音块。下表为预热后活动块的 P95 处理时间。

| 采样率 | 10 步 | 5 步 |
|---|---:|---:|
| 44.1 kHz | 744 毫秒 | 491 毫秒 |
| 48 kHz | 746 毫秒 | 494 毫秒 |

10 步超过了 700 毫秒的块时长，5 步在本次测试中留有约 200 毫秒余量。样本量较小，未打开麦克风或扬声器，也未测量硬件往返延迟。其他芯片需单独测试。
