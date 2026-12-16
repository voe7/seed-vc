"""Runtime defaults shared by the CLI, web and audio entry points."""
import os
import sys

# Set before importing Hugging Face libraries, including indirect Gradio imports.
if "HF_HOME" not in os.environ and "HUGGINGFACE_HUB_CACHE" not in os.environ:
    os.environ.setdefault("HF_HUB_CACHE", "./checkpoints/hf_cache")


def require_macos():
    if sys.platform != "darwin":
        raise SystemExit("Seed-VC for macOS requires macOS. For other platforms see https://github.com/Plachtaa/seed-vc")


def select_device():
    require_macos()
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
