from modules.runtime import select_device
import gradio as gr
from modules.v2.runtime import V2Session
import argparse
from modules.commons import str2bool
from seed_vc_wrapper import SeedVCWrapper

def create_v1_interface(wrapper):
    def convert(source, target, steps, length, cfg, f0, auto_f0, pitch):
        yield from wrapper.convert_voice(source, target, steps, length, cfg, f0, auto_f0, pitch)

    description = (
        "参考音频最多使用前 25 秒，长音频自动分段。转换歌声时请启用 F0。<br>"
        "References are limited to 25 seconds. Enable F0 for singing."
    )
    inputs = [
        gr.Audio(type="filepath", label="Source Audio / 源音频"),
        gr.Audio(type="filepath", label="Reference Audio / 参考音频"),
        gr.Slider(minimum=1, maximum=200, value=10, step=1, label="Diffusion Steps / 扩散步数",
                  info="10 by default, 50~100 for best quality / 默认为 10，50~100 为最佳质量"),
        gr.Slider(minimum=0.5, maximum=2.0, step=0.1, value=1.0, label="Length Adjust / 长度调整",
                  info="<1.0 for speed-up speech, >1.0 for slow-down speech / <1.0 加速语速，>1.0 减慢语速"),
        gr.Slider(minimum=0.0, maximum=1.0, step=0.1, value=0.7, label="Inference CFG Rate",
                  info="has subtle influence / 有微小影响"),
        gr.Checkbox(label="Use F0 conditioned model / 启用F0输入", value=False,
                    info="Must set to true for singing voice conversion / 歌声转换时必须勾选"),
        gr.Checkbox(label="Auto F0 adjust / 自动F0调整", value=True,
                    info="Roughly adjust F0 to match target voice. Only works when F0 conditioned model is used. / 粗略调整 F0 以匹配目标音色，仅在勾选 '启用F0输入' 时生效"),
        gr.Slider(label='Pitch shift / 音调变换', minimum=-24, maximum=24, step=1, value=0,
                  info="Pitch shift in semitones, only works when F0 conditioned model is used / 半音数的音高变换，仅在勾选 '启用F0输入' 时生效"),
    ]

    examples = [
        ["examples/source/yae_0.wav", "examples/reference/dingzhen_0.wav", 25, 1.0, 0.7, False, True, 0],
        ["examples/source/jay_0.wav", "examples/reference/azuma_0.wav", 25, 1.0, 0.7, True, True, 0],
        ["examples/source/Wiz Khalifa,Charlie Puth - See You Again [vocals]_[cut_28sec].wav",
         "examples/reference/teio_0.wav", 100, 1.0, 0.7, True, False, 0],
        ["examples/source/TECHNOPOLIS - 2085 [vocals]_[cut_14sec].wav",
         "examples/reference/trump_0.wav", 50, 1.0, 0.7, True, False, -12],
    ]

    outputs = [
        gr.Audio(label="Stream Output Audio / 流式输出", streaming=True, format='mp3'),
        gr.Audio(label="Full Output Audio / 完整输出", streaming=False, format='wav')
    ]

    return gr.Interface(
        fn=convert,
        description=description,
        inputs=inputs,
        outputs=outputs,
        title="Seed Voice Conversion V1 (Voice & Singing Voice Conversion)",
        examples=examples,
        cache_examples=False,
    )


def create_v2_interface(session):
    description = (
        "默认只转换音色。勾选风格转换可同时转换情绪和口音。匿名化模式忽略参考音色。<br>"
        "Enable style conversion for emotion and accent. Anonymization ignores the reference voice.<br>"
        "Credits to [Vevo](https://github.com/open-mmlab/Amphion/tree/main/models/vc/vevo)."
    )
    inputs = [
        gr.Audio(type="filepath", label="Source Audio / 源音频"),
        gr.Audio(type="filepath", label="Reference Audio / 参考音频"),
        gr.Slider(minimum=1, maximum=200, value=30, step=1, label="Diffusion Steps / 扩散步数",
                  info="30 by default, 50~100 for best quality / 默认为 30，50~100 为最佳质量"),
        gr.Slider(minimum=0.5, maximum=2.0, step=0.1, value=1.0, label="Length Adjust / 长度调整",
                  info="<1.0 for speed-up speech, >1.0 for slow-down speech / <1.0 加速语速，>1.0 减慢语速"),
        gr.Slider(minimum=0.0, maximum=1.0, step=0.1, value=0.0, label="Intelligibility CFG Rate",
                  info="controls pronunciation intelligibility / 控制发音清晰度"),
        gr.Slider(minimum=0.0, maximum=1.0, step=0.1, value=0.7, label="Similarity CFG Rate",
                  info="controls similarity to reference audio / 控制与参考音频的相似度"),
        gr.Slider(minimum=0.1, maximum=1.0, step=0.1, value=0.9, label="Top-p",
                  info="AR model sampling top P"),
        gr.Slider(minimum=0.1, maximum=2.0, step=0.1, value=1.0, label="Temperature",
                  info="AR model sampling temperature"),
        gr.Slider(minimum=1.0, maximum=3.0, step=0.1, value=1.0, label="Repetition Penalty",
                  info="AR model sampling repetition penalty"),
        gr.Checkbox(label="convert style/emotion/accent", value=False),
        gr.Checkbox(label="anonymization only", value=False),
    ]

    examples = [
        ["examples/source/yae_0.wav", "examples/reference/dingzhen_0.wav", 50, 1.0, 0.0, 0.7, 0.9, 1.0, 1.0, False,
         False],
        ["examples/source/jay_0.wav", "examples/reference/azuma_0.wav", 50, 1.0, 0.0, 0.7, 0.9, 1.0, 1.0, False, False],
    ]

    outputs = [
        gr.Audio(label="Stream Output Audio / 流式输出", streaming=True, format='mp3'),
        gr.Audio(label="Full Output Audio / 完整输出", streaming=False, format='wav')
    ]

    return gr.Interface(
        fn=session.convert,
        description=description,
        inputs=inputs,
        outputs=outputs,
        title="Seed Voice Conversion V2 (Voice & Style Conversion)",
        examples=examples,
        cache_examples=False,
    )


def build_app(args):
    device = select_device()
    interfaces = []
    if args.enable_v1 or not args.enable_v2:
        wrapper = SeedVCWrapper(device, args.fp16, args.checkpoint, args.config)
        interfaces.append(("V1 · 语音与歌声", create_v1_interface(wrapper)))
    if args.enable_v2:
        interfaces.append(("V2 · 音色与风格", create_v2_interface(V2Session(args, device))))

    with gr.Blocks(title="Seed-VC for macOS") as demo:
        gr.Markdown(
            "# Seed-VC for macOS\n"
            "基于 [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) 的非官方 macOS 适配版 · "
            "[GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) · 不提供担保"
        )
        if len(interfaces) == 1:
            interfaces[0][1].render()
        else:
            with gr.Tabs():
                for name, interface in interfaces:
                    with gr.TabItem(name):
                        interface.render()
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp16", type=str2bool, default=True, help="Enable half precision on supported accelerators")
    parser.add_argument("--compile", action="store_true", help="Compile the model using torch.compile")
    parser.add_argument("--enable-v1", action="store_true",
                        help="Enable V1 (Voice & Singing Voice Conversion)")
    parser.add_argument("--enable-v2", action="store_true",
                        help="Enable V2 (Voice & Style Conversion)")
    parser.add_argument("--checkpoint", help="Custom V1 checkpoint")
    parser.add_argument("--config", help="Matching V1 YAML configuration")
    parser.add_argument("--ar-checkpoint-path", help="Custom V2 AR checkpoint")
    parser.add_argument("--cfm-checkpoint-path", help="Custom V2 CFM checkpoint")
    parser.add_argument("--share", type=str2bool, nargs="?", const=True, default=False,
                        help="Create a public Gradio link")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.config):
        parser.error("--checkpoint and --config must be specified together")
    build_app(args).launch(share=args.share)
