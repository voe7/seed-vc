"""Optional inference-only Metal implementation of BigVGAN's 2x SnakeBeta."""
import logging
import os
from threading import Lock

import torch

from ...activations import SnakeBeta

# For the 12-tap filter, upsampling pads 5 input samples then crops 15
# output samples. Only taps with the right parity contribute. Clamp indices
# before each convolution to reproduce the two separate replicate pads.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void up_act(device float *y, device const float *x, device const float *f,
                   device const float *alpha, device const float *beta,
                   constant int &width, uint id [[thread_position_in_grid]]) {
    int c = int(id) / (2 * width), j = int(id) - 2 * c * width;
    float s = 0;
    for (int k = 1 - (j % 2); k < 12; k += 2)
        s += x[c * width + clamp((j + 5 - k) / 2, 0, width - 1)] * f[k];
    s *= 2;
    float r = sin(s * exp(alpha[c]));
    y[id] = s + r * r / (exp(beta[c]) + 1.e-9f);
}

kernel void down_act(device float *y, device const float *x, device const float *f,
                     constant int &width, uint id [[thread_position_in_grid]]) {
    int c = int(id) / width, j = int(id) - c * width;
    float s = 0;
    for (int k = 0; k < 12; k++)
        s += x[c * width * 2 + clamp(j * 2 - 5 + k, 0, 2 * width - 1)] * f[k];
    y[id] = s;
}
"""

_lock = Lock()
_library = None
_disabled = False
_log = logging.getLogger(__name__)


def _shader():
    global _library
    with _lock:
        if _library is None:
            _library = torch.mps.compile_shader(_SOURCE)
            _log.info("BigVGAN Metal SnakeBeta enabled")
        return _library


def try_metal(layer, x):
    """Return None for the standard PyTorch path. Never detach gradients."""
    global _disabled
    if (_disabled or layer.training or torch.is_grad_enabled()
            or x.device.type != "mps" or x.dtype != torch.float32
            or x.ndim != 3 or x.size(0) != 1 or not 0 < x.numel() < 2**30 - 8
            or not hasattr(torch.mps, "compile_shader")
            or os.getenv("SEED_VC_METAL", "1").lower() in ("0", "off", "false")):
        return None

    act, up, down = layer.act, layer.upsample, layer.downsample.lowpass
    if (type(act) is not SnakeBeta or not act.alpha_logscale
            or act.no_div_by_zero != 1e-9 or up.ratio != 2 or up.stride != 2
            or (up.pad, up.pad_left, up.pad_right) != (5, 15, 15)
            or not down.padding or down.padding_mode != "replicate"
            or (down.stride, down.pad_left, down.pad_right) != (2, 5, 6)):
        return None
    _, channels, width = x.shape
    for tensor, size in ((up.filter, 12), (down.filter, 12),
                         (act.alpha, channels), (act.beta, channels)):
        if (tensor.numel() != size or tensor.device != x.device
                or tensor.dtype != x.dtype or not tensor.is_contiguous()
                or tensor.storage_offset()):
            return None
    if x.storage_offset() or not x.is_contiguous():
        x = x.clone(memory_format=torch.contiguous_format)
    tmp = x.new_empty((1, channels, width * 2))
    y = x.new_empty(x.shape)
    try:
        lib = _shader()
        lib.up_act(tmp, x, up.filter, act.alpha, act.beta, width)
        lib.down_act(y, tmp, down.filter, width)
    except (RuntimeError, TypeError, AttributeError, NotImplementedError) as exc:
        _disabled = True
        _log.warning("BigVGAN Metal unavailable, using PyTorch: %s", exc)
        return None
    return y
