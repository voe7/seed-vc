# Seed-VC for macOS

**这是 [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) 的非官方 macOS 专版。** 原项目由 Plachtaa 及上游贡献者开发，已提供 Mac M 系列支持。本分支由 Voe7 基于 [51383ef](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8) 继续维护，于 2026-12-14 至 2026-12-16 专门针对 macOS 和 Apple Silicon 进行兼容性修补、性能优化和代码精简。修改版沿用 [GNU GPL 第 3 版](LICENSE)，不提供担保。

[原论文](https://arxiv.org/abs/2411.09943) · [上游模型](https://huggingface.co/Plachta/Seed-VC) · [Mac 测试记录](APPLE_SILICON.md) · [上游评估](EVAL.md) · [日本語](README-JA.md)

给出一段源音频和一段参考人声，即可在本机转换音色，无需先训练模型。源音频提供要说或唱的内容，参考人声提供目标音色。建议先用干净、无伴奏的单人录音。请仅使用有权处理的声音，分享合成内容时明确标注。

## 在 Mac 上开始

推荐使用 **Apple Silicon Mac 和原生 arm64 Python 3.11**。本分支只支持 macOS，优先使用 PyTorch MPS，MPS 不可用时回退到 CPU。已验证环境为 macOS 15.8.3、Apple M1、16 GiB 统一内存。尚未验证 Intel Mac。

在仓库根目录执行以下命令。已安装 Python 3.11 和 FFmpeg 可跳过第一行。

```bash
brew install python@3.11 ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())'
```

在启用 MPS 的 Apple Silicon 上，预期输出为 `arm64 2.8.0 True`。若显示 `x86_64`，检查终端和 Python 是否通过 Rosetta 运行。新开终端后，回到仓库目录并再次激活虚拟环境。

### 第一次转换

```bash
python inference.py \
  --source examples/source/yae_0.wav \
  --target examples/reference/teio_0.wav
```

完成后在 `reconstructed/` 中查看 WAV。首次使用每个模型需联网下载权重，首次使用 Metal 时还会编译着色器。权重默认缓存在 `checkpoints/` 及其 `hf_cache/` 子目录。缓存完整后可在命令前加 `HF_HUB_OFFLINE=1` 离线使用 Hugging Face 模型。

### 用浏览器操作

```bash
python app.py
```

打开终端打印的本地地址。默认使用 V1，放入源音频和参考音频后即可转换。歌声转换请勾选 **启用 F0 输入**。流式 MP3 预览需要 FFmpeg，完整结果可下载为 WAV。

用 Python 访问 WebUI 时，`gradio_client` 1.8.0 默认会把流式播放列表当作普通文件下载，可能返回 HTTP 403。创建客户端时设置 `Client(url, download_files=False)`，从 `predict()` 返回值的第一项读取 `["url"]` 获取播放列表，从第二项读取 `["url"]` 下载 WAV。

| 想做什么 | 启动命令 |
| --- | --- |
| 仅启用 V2 音色与风格转换 | `python app.py --enable-v2` |
| 同时显示 V1 和 V2 | `python app.py --enable-v1 --enable-v2` |
| 切换 V1 模型时释放旧模型 | `SEED_VC_LOW_MEMORY=1 python app.py` |
| 加载自己微调的 V1 模型 | `python app.py --checkpoint model.pth --config model.yml` |

V1 自定义权重和配置必须配套，界面中的 F0 选项也要与模型一致。V2 支持 `--cfm-checkpoint-path` 和 `--ar-checkpoint-path`。

## 选择转换模式

| 模式 | 入口 | 用途 |
| --- | --- | --- |
| V1 语音 · 22.05 kHz | `inference.py` | 日常语音，默认 10 步，参考音频最多读取前 25 秒 |
| V1 歌声 · 44.1 kHz | `inference.py --f0-condition true` | 使用基频控制旋律，可按半音移调 |
| V2 · 22.05 kHz | `inference_v2.py` | 默认只换音色，可同时转换风格、情绪和口音 |
| 实时语音 | `real-time-gui.py` | 通过 Core Audio 设备输入输出，默认使用 Tiny DiT 和 HiFT |

**歌声转换**。以下命令保留源音高。需要整体升调时，可追加 `--semi-tone-shift 2` 升高两个半音。

```bash
python inference.py --source examples/source/jay_0.wav \
  --target examples/reference/azuma_0.wav \
  --f0-condition true --auto-f0-adjust false --output reconstructed/singing
```

**风格转换**。去掉 `--convert-style true` 即只转换音色。V2 默认输出到 `output/`。

```bash
python inference_v2.py --source examples/source/yae_0.wav \
  --target examples/reference/teio_0.wav --convert-style true
```

**实时变声**。使用 Homebrew Python 时，若缺少 Tk，可运行 `brew install python-tk@3.11`。在“系统设置 → 隐私与安全性 → 麦克风”中允许启动程序的终端或 IDE 访问麦克风。建议戴耳机避免回声。

```bash
python real-time-gui.py --async-audio --audio-stats
```

选择参考音频、输入和输出设备，再启动转换。实时模式还需下载语音活动检测模型。`--async-audio` 会多缓冲一个音频块，可去掉以使用同步模式。M1 建议先用 5 步扩散和 0.7 秒音频块。若停止后显示的活动块 P95 耗时高于块时长，尝试增大音频块或减少扩散步数。

## macOS 修补与优化

- 修复 RMVPE 基频数据上传 MPS 时的 float64 报错、PCM 溢出和 V2 缓存设备选择问题。
- 为 BigVGAN 增加 Metal 内核，自动加速符合条件的 MPS 推理。遇到问题可设置 `SEED_VC_METAL=0` 单独关闭自定义内核。排查半精度问题可追加 `--fp16 false`。
- V1 分块写入 WAV，复用参考特征。V2 按需加载风格模型，减少纯音色转换的内存占用。实时模式加入预热、环形缓冲和静音跳过。
- 统一安装文件和 WebUI，移除 CUDA、DirectML、WASAPI 及外部基线评测入口。旧版 `app_vc.py`、`app_svc.py`、`app_vc_v2.py` 的功能已合并至 `app.py`。旧安装命令使用的 `requirements-mac.txt` 仍然可用。

在一台 M1 上，V1 语音 10 步的离线实时系数（处理耗时除以音频时长）从 1.383 降至 0.971，耗时减少约 29.8%。该数据来自同一组素材的预热后对照测试，不含模型加载和读写时间。麦克风端到端延迟需单独测量。详见[测试条件与复现命令](APPLE_SILICON.md#复现实测)。

## 微调与验证

将已获授权的音频放在数据目录中，每段 1 至 30 秒。以下示例从小批量开始。不同训练任务请使用不同的 `--run-name`。

```bash
python train.py --dataset-dir ./my_audio --run-name mac-v1 --batch-size 1 --num-workers 0
python train_v2.py --dataset-dir ./my_audio --run-name mac-v2 --train-cfm --batch-size 1 --num-workers 0
```

运行 `python -m unittest discover -s tests -v` 可在无需下载模型的情况下检查核心逻辑。[本地评估](APPLE_SILICON.md#评估)需另装评估依赖并准备带转写的音频。V1 语音与 F0、V2 音色与风格转换已用预训练权重验证。微调仅做了单步训练和权重回读测试。实时回调使用文件模拟，未测试麦克风和扬声器的实际延迟。

## 来源与许可

原作者和第三方的版权声明保留在源码及相应许可文件中。修改和再分发本项目时请遵守 [GPLv3](LICENSE)，保留许可、版权及修改日期说明。分发二进制时须按协议提供对应源码。模型权重、数据集和示例录音各有使用条件，使用和再分发前请分别核对。

感谢原项目及其依赖的 [Amphion](https://github.com/open-mmlab/Amphion)、[Vevo](https://github.com/open-mmlab/Amphion/tree/main/models/vc/vevo)、[MegaTTS3](https://github.com/bytedance/MegaTTS3)、[ASTRAL-Quantization](https://github.com/Plachtaa/ASTRAL-quantization)、[RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 和 [SEED-TTS](https://arxiv.org/abs/2406.02430)。本仓库另附 [BigVGAN 许可](modules/bigvgan/LICENSE)、[相关组件许可](modules/bigvgan/incl_licenses/) 和 [OpenVoice 许可](modules/openvoice/LICENSE)。
