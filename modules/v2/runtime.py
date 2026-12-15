"""Shared, on-demand V2 inference for the CLI and Gradio."""
from threading import Lock

import torch


class V2Session:
    def __init__(self, args, device):
        self.device = torch.device(device)
        half = getattr(args, "fp16", True) and self.device.type != "cpu"
        self.dtype = torch.float16 if half else torch.float32
        self.compile = args.compile
        self.ar_path = getattr(args, "ar_checkpoint_path", None)
        self.cfm_path = getattr(args, "cfm_checkpoint_path", None)
        self._model = None
        self._lock = Lock()

    def _load(self, style):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        cfg = OmegaConf.load("configs/v2/vc_wrapper.yaml")
        if not style:
            cfg.ar = cfg.ar_length_regulator = cfg.content_extractor_narrow = None
        model = instantiate(cfg)
        model.load_checkpoints(ar_checkpoint_path=self.ar_path, cfm_checkpoint_path=self.cfm_path)
        model.eval().to(self.device)
        if style:
            model.setup_ar_caches(max_batch_size=1, max_seq_len=4096,
                                  dtype=self.dtype, device=self.device)
            if self.compile:
                if self.device.type == "cuda":
                    torch._inductor.config.coordinate_descent_tuning = True
                    torch._inductor.config.triton.unique_kernel_names = True
                    if hasattr(torch._inductor.config, "fx_graph_cache"):
                        torch._inductor.config.fx_graph_cache = True
                model.compile_ar()
        return model

    def convert(self, source_audio_path, target_audio_path, diffusion_steps=30, length_adjust=1.0,
                intelligebility_cfg_rate=0.7, similarity_cfg_rate=0.7, top_p=0.7,
                temperature=0.7, repetition_penalty=1.5, convert_style=False,
                anonymization_only=False, stream_output=True):
        # Autoregressive decoding mutates a shared KV cache. Serialize requests
        # through the final chunk, even if the UI is served by multiple workers.
        with self._lock:
            if self._model is None or (convert_style and self._model.ar is None):
                self._model = None
                self._model = self._load(convert_style)
            yield from self._model.convert_voice_with_streaming(
                source_audio_path, target_audio_path, diffusion_steps, length_adjust,
                intelligebility_cfg_rate, similarity_cfg_rate, top_p, temperature,
                repetition_penalty, convert_style, anonymization_only,
                device=self.device, dtype=self.dtype, stream_output=stream_output,
            )

    def unload(self):
        with self._lock:
            self._model = None
