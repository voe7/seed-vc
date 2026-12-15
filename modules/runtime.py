"""Runtime defaults shared by the CLI, web and audio entry points."""
import os

# Set before importing Hugging Face libraries, including indirect Gradio imports.
if "HF_HOME" not in os.environ and "HUGGINGFACE_HUB_CACHE" not in os.environ:
    os.environ.setdefault("HF_HUB_CACHE", "./checkpoints/hf_cache")


def select_device(gpu=0):
    import torch

    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}" if gpu else "cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
