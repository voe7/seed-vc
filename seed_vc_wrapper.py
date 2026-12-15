"""V1 WebUI interface. Load only the requested voice or singing model."""
from modules.runtime import select_device

import os
from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch
from pydub import AudioSegment

from modules.audio import pcm16
from modules.v1 import ReferenceCache, convert_chunks, load_v1_models, read_audio


class SeedVCWrapper:
    def __init__(self, device=None, fp16=True, checkpoint=None, config=None):
        self.device = select_device() if device is None else torch.device(device)
        self.fp16 = fp16
        self.checkpoint = checkpoint
        self.config = config
        self.bitrate = "320k"
        self._bundles = {}
        self._load_lock = Lock()
        # Use the working-set budget, not an assumed chip generation.
        budget = getattr(getattr(torch, "mps", None), "recommended_max_memory", lambda: 0)
        default = self.device.type == "mps" and budget() < 8 * 1024**3
        self.low_memory = os.getenv("SEED_VC_LOW_MEMORY", str(int(default))) == "1"

    def unload(self):
        """Release idle models and cached reference features."""
        with self._load_lock:
            self._bundles.clear()

    def _models(self, f0):
        with self._load_lock:
            if f0 not in self._bundles:
                if self.low_memory:
                    self._bundles.clear()
                args = SimpleNamespace(f0_condition=f0, fp16=self.fp16,
                                       checkpoint=self.checkpoint, config=self.config)
                models = load_v1_models(args, self.device)
                self._bundles[f0] = (models, ReferenceCache())
            return self._bundles[f0]

    @torch.inference_mode()
    def convert_voice(self, source, target, diffusion_steps=10, length_adjust=1.0,
                      inference_cfg_rate=0.7, f0_condition=False, auto_f0_adjust=True,
                      pitch_shift=0, stream_output=True):
        models, cache = self._models(f0_condition)
        sr = models[-1]["sampling_rate"]
        source_wave, reference = read_audio(source, target, sr)
        chunks = convert_chunks(
            models, self.device, source_wave, reference, diffusion_steps, length_adjust,
            inference_cfg_rate, auto_f0_adjust, pitch_shift, self.fp16, cache,
        )
        if not stream_output:
            return np.concatenate([wave for wave, _ in chunks])
        return self._stream(chunks, sr)

    def _stream(self, chunks, sr):
        output = []
        for wave, last in chunks:
            output.append(wave)
            audio = AudioSegment(pcm16(wave).tobytes(), frame_rate=sr, sample_width=2, channels=1)
            mp3 = audio.export(format="mp3", bitrate=self.bitrate).read()
            yield mp3, (sr, np.concatenate(output)) if last else None
