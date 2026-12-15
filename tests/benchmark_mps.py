"""Compare native PyTorch MPS with Metal at fixed steps, weights and seed.

From the repository root run PYTHONPATH=. python tests/benchmark_mps.py
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from modules.runtime import select_device
from modules.v1 import convert_chunks, load_v1_models, read_audio
from modules.bigvgan.alias_free_activation.torch import metal


def run(args):
    device = select_device()
    if device.type != "mps":
        raise SystemExit("This benchmark needs an MPS device")
    models = load_v1_models(args, device)
    sr = models[-1]["sampling_rate"]
    source, reference = read_audio(args.source, args.target, sr)
    args.output.mkdir(parents=True, exist_ok=True)
    mode = "f0" if args.f0_condition else "vc"
    for steps in args.steps:
        def convert(enabled):
            os.environ["SEED_VC_METAL"] = str(int(enabled))
            torch.manual_seed(args.seed)
            torch.mps.synchronize()
            start = perf_counter()
            chunks = convert_chunks(models, device, source, reference, steps, 1., .7, False, 0, True)
            samples = np.concatenate([wave for wave, _ in chunks])
            elapsed = perf_counter() - start
            if enabled and (metal._disabled or metal._library is None):
                raise RuntimeError("Metal kernels did not run")
            if not np.isfinite(samples).all() or samples.std() == 0:
                raise RuntimeError("Invalid output")
            return samples, elapsed * sr / len(samples)

        # Warm both paths, excluding Metal compilation from the results.
        baseline, _ = convert(False)
        convert(True)
        timings = {"pytorch": [], "metal": []}
        for _ in range(args.repeats):
            for label in ("metal", "pytorch"):
                samples, rtf = convert(label == "metal")
                if samples.shape != baseline.shape:
                    raise RuntimeError("Output lengths differ")
                timings[label].append(rtf)
                diff = samples.astype(np.float64) - baseline
                print(f"{mode} {steps} {label} RTF={rtf:.4f} peak_error={np.abs(diff).max():.7g} "
                      f"rms_error={np.sqrt(np.mean(diff**2)):.7g}")
                sf.write(args.output / f"{mode}-{steps}-{label}.wav", samples, sr, subtype="FLOAT")
        stock, optimized = mean(timings["pytorch"]), mean(timings["metal"])
        print(f"mean RTF {stock:.4f} -> {optimized:.4f}, time saved {1 - optimized/stock:.1%}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="examples/source/yae_0.wav")
    parser.add_argument("--target", default="examples/reference/teio_0.wav")
    parser.add_argument("--output", type=Path, default=Path("test_waves/benchmark-mps"))
    parser.add_argument("--steps", type=int, nargs="+", default=[10])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--f0-condition", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(fp16=True, checkpoint=None, config=None)
    options = parser.parse_args()
    if options.repeats < 1 or min(options.steps) < 1:
        parser.error("Steps and repeats must be positive")
    run(options)
