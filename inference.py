from modules.runtime import select_device

import argparse
import os
import time
from tempfile import TemporaryDirectory

import soundfile as sf
import torch

from modules.commons import str2bool
from modules.v1 import load_v1_models, read_audio, convert_chunks

device = select_device()


def load_models(args):
    return load_v1_models(args, device)


@torch.inference_mode()
def main(args):
    models = load_models(args)
    sr = models[-1]["sampling_rate"]
    source, reference = read_audio(args.source, args.target, sr)
    chunks = convert_chunks(
        models, device, source, reference, args.diffusion_steps, args.length_adjust,
        args.inference_cfg_rate, args.auto_f0_adjust, args.semi_tone_shift, args.fp16,
    )
    source_name = os.path.basename(args.source).split(".")[0]
    target_name = os.path.basename(args.target).split(".")[0]
    os.makedirs(args.output, exist_ok=True)
    filename = (f"vc_{source_name}_{target_name}_{args.length_adjust}_"
                f"{args.diffusion_steps}_{args.inference_cfg_rate}.wav")
    # Write each chunk once and publish only after every chunk has succeeded.
    # The RTF excludes model load, file decoding and WAV writes.
    with TemporaryDirectory(dir=args.output) as folder:
        path = os.path.join(folder, filename)
        with sf.SoundFile(path, "w", samplerate=sr, channels=1, subtype="FLOAT") as output:
            elapsed = 0.
            start = time.perf_counter()
            for wave, _ in chunks:
                elapsed += time.perf_counter() - start
                output.write(wave)
                start = time.perf_counter()
            samples = output.tell()
        if not samples:
            raise RuntimeError("No audio generated")
        os.replace(path, os.path.join(args.output, filename))
    print(f"RTF: {elapsed * sr / samples}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="./examples/source/source_s1.wav")
    parser.add_argument("--target", type=str, default="./examples/reference/s1p1.wav")
    parser.add_argument("--output", type=str, default="./reconstructed")
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--f0-condition", type=str2bool, default=False)
    parser.add_argument("--auto-f0-adjust", type=str2bool, default=False)
    parser.add_argument("--semi-tone-shift", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, help="Path to the checkpoint file", default=None)
    parser.add_argument("--config", type=str, help="Path to the config file", default=None)
    parser.add_argument("--fp16", type=str2bool, default=True)
    args = parser.parse_args()
    main(args)
