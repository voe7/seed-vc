"""Local regression tests. No model downloads or input devices are needed."""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from modules.audio import adjust_pitch, mel_frame_count, mel_spectrogram, pcm16
from modules.bigvgan.alias_free_activation.torch import metal
from modules.bigvgan.alias_free_activation.torch.act import Activation1d
from modules.realtime import AudioHistory, AudioWorker, Ring
from modules.runtime import select_device
from modules.v1 import ReferenceCache, convert_chunks, encode_source
from seed_vc_wrapper import SeedVCWrapper


class RuntimeTests(unittest.TestCase):
    @patch("modules.runtime.sys.platform", "darwin")
    def test_mac_device_selection(self):
        for available, expected in [(True, "mps"), (False, "cpu")]:
            with patch.object(torch.backends.mps, "is_available", return_value=available):
                self.assertEqual(select_device().type, expected)

    @patch("modules.runtime.sys.platform", "linux")
    def test_unsupported_platform(self):
        with self.assertRaisesRegex(SystemExit, "requires macOS"):
            select_device()


class MetalTests(unittest.TestCase):
    def test_cpu_training(self):
        layer = Activation1d(metal.SnakeBeta(3, alpha_logscale=True))
        x = torch.randn(1, 3, 31, requires_grad=True)
        self.assertIsNone(metal.try_metal(layer, x))
        layer(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    @unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                         "requires MPS with Metal shaders")
    @patch.dict(os.environ, SEED_VC_METAL="1")
    def test_metal_matches_pytorch(self):
        layer = Activation1d(metal.SnakeBeta(3, alpha_logscale=True)).eval().to("mps")
        x = torch.randn(1, 3, 257, device="mps")
        self.assertIsNone(metal.try_metal(layer, x))  # grad enabled
        with torch.inference_mode():
            layer.act.alpha.uniform_(-1, 1)
            layer.act.beta.uniform_(-1, 1)
            self.assertIsNone(metal.try_metal(layer.train(), x))
            self.assertIsNone(metal.try_metal(layer.eval(), x.half()))
            self.assertIsNone(metal.try_metal(layer, x.expand(2, -1, -1)))
            for data in (x, x[:, :, ::2], x.reshape(-1)[3:].view(1, 3, -1), x[:, :, :1]):
                actual = metal.try_metal(layer, data)
                self.assertIsNotNone(actual)
                with patch.dict(os.environ, SEED_VC_METAL="0"):
                    self.assertIsNone(metal.try_metal(layer, data))
                    expected = layer(data)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            with patch.object(metal, "_shader", side_effect=RuntimeError("unavailable")), \
                    patch.object(metal, "_disabled", False), self.assertLogs(metal.__name__, "WARNING"):
                self.assertIsNone(metal.try_metal(layer, x))
                self.assertTrue(metal._disabled)


class AudioTests(unittest.TestCase):
    def test_pcm_saturation(self):
        samples = np.array([-2, -1, -.5, 0, .5, 1, 2], dtype=np.float32)
        np.testing.assert_array_equal(pcm16(samples), [-32768, -32768, -16384, 0, 16384, 32767, 32767])
        with self.assertRaises(ValueError):
            pcm16(np.array([np.nan]))

    def test_pitch_without_voiced_reference(self):
        wave = torch.tensor([0., 100.])
        result = adjust_pitch(wave, torch.zeros_like(wave), True, 12)
        torch.testing.assert_close(result, wave * 2, atol=1e-4, rtol=1e-5)

    def test_frame_count_and_mel_cache(self):
        for fft, bins, center in ((512, 40, False), (512, 80, False), (1024, 80, True)):
            params = dict(n_fft=fft, hop_size=159, win_size=fft, center=center,
                          sampling_rate=16000, num_mels=bins, fmin=0, fmax=None)
            result = mel_spectrogram(torch.randn(1, 3457), **params)
            self.assertEqual(result.shape, (1, bins, mel_frame_count(3457, **params)))

    def test_ring_wrap_and_replace(self):
        ring = Ring(10)
        reference = np.zeros(10)
        for i, replace in enumerate((0, 0, 2, 1, 4, 0)):
            new = np.arange(i * 5, i * 5 + 5)
            reference = np.concatenate((reference[:10 - replace], new))[-10:]
            np.testing.assert_array_equal(ring.append(new, replace), reference)

    def test_realtime_history(self):
        for rate in (22050, 44100, 48000):
            history = AudioHistory(rate, rate)
            data = np.ones(rate // 5, dtype=np.float32)
            for _ in range(7):
                raw, filtered, block = history.push(data)
            np.testing.assert_array_equal(raw, 1.)
            self.assertEqual(len(filtered), 16000)
            self.assertEqual(len(block), 3200)
            np.testing.assert_allclose(filtered[100:-100], 1., atol=.001)

    def test_audio_worker(self):
        worker = AudioWorker(lambda data: data * 2)
        self.addCleanup(worker.close)
        incoming = np.ones((64, 2), dtype=np.float32)
        out = np.empty_like(incoming)
        worker.exchange(incoming, out)
        incoming[:] = 0
        np.testing.assert_array_equal(out, 0.)
        deadline = time.monotonic() + 2
        while not worker.ready and time.monotonic() < deadline:
            time.sleep(.005)
        worker.exchange(incoming, out)
        np.testing.assert_array_equal(out, 2.)
        self.assertEqual(worker.missed, 0)


class ConversionTests(unittest.TestCase):
    def test_one_reference_by_content(self):
        cache = ReferenceCache()
        wave = np.ones(10, dtype=np.float32)
        compute = Mock(side_effect=[1, 2, 3])
        self.assertEqual(cache.get(wave, compute), 1)
        self.assertEqual(cache.get(wave.copy(), compute), 1)
        self.assertEqual(cache.get(wave * 2, compute), 2)
        self.assertEqual(cache.get(wave, compute), 3)

    @patch.dict(os.environ, SEED_VC_LOW_MEMORY="1")
    @patch("seed_vc_wrapper.load_v1_models")
    def test_lazy_model_lifecycle(self, load):
        wrapper = SeedVCWrapper("cpu")
        load.assert_not_called()
        self.assertIs(wrapper._models(False), wrapper._models(False))
        wrapper._models(True)
        wrapper._models(False)
        self.assertEqual(load.call_count, 3)
        wrapper.unload()
        self.assertFalse(wrapper._bundles)

    def test_encode_long_wave(self):
        data = torch.arange(57 * 16000)[None]
        features = encode_source(lambda wave: wave[:, ::320, None], data)
        torch.testing.assert_close(features[:, :, 0], data[:, ::320])

    @patch("modules.v1.prepare_reference")
    def test_chunk_boundaries(self, reference):
        reference.return_value = torch.zeros(1, 1, 2500), None, torch.zeros(1, 2500, 1), None
        params = dict(sampling_rate=16000, hop_size=160, n_fft=640)
        cfm = SimpleNamespace(inference=lambda cond, *a, **kw: cond.transpose(1, 2))
        model = SimpleNamespace(cfm=cfm, length_regulator=lambda *a, ylens, **kw: (torch.ones(1, int(ylens[0]), 1),))
        models = (model, lambda x: x, None, lambda x: x.repeat_interleave(160, -1), None, None, params)
        for n in (499, 500, 501, 1500):
            source = np.zeros(n * 160, dtype=np.float32)
            chunks = list(convert_chunks(models, torch.device("cpu"), source, source, 1, 1., 0, False, 0, False))
            self.assertEqual([last for _, last in chunks], [False] * (len(chunks) - 1) + [True])
            wave = np.concatenate([x for x, _ in chunks])
            self.assertEqual(len(wave), len(source))
            np.testing.assert_allclose(wave, 1.)

    @patch("seed_vc_wrapper.convert_chunks")
    @patch("seed_vc_wrapper.read_audio")
    @patch("seed_vc_wrapper.load_v1_models")
    def test_nonstream_v1_returns_array(self, load, read, convert):
        load.return_value = ({"sampling_rate": 16000},)
        read.return_value = (None, None)
        convert.return_value = [(np.array([1.]), False), (np.array([.5]), True)]
        wave = SeedVCWrapper("cpu").convert_voice("source", "target", stream_output=False)
        np.testing.assert_array_equal(wave, [1., .5])

    @patch("inference.convert_chunks")
    @patch("inference.read_audio", return_value=(None, None))
    @patch("inference.load_models", return_value=({"sampling_rate": 16000},))
    def test_failed_chunk_preserves_previous_output(self, load, read, convert):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import inference

        def failing():
            yield np.zeros(160, dtype=np.float32), False
            raise RuntimeError("Broken chunk")

        with TemporaryDirectory() as folder:
            target = Path(folder) / "vc_s_t_1.0_2_0.7.wav"
            target.write_bytes(b"original")
            convert.return_value = failing()
            args = SimpleNamespace(source="s.wav", target="t.wav", output=folder,
                                   diffusion_steps=2, length_adjust=1., inference_cfg_rate=.7,
                                   auto_f0_adjust=False, semi_tone_shift=0, fp16=True)
            with self.assertRaisesRegex(RuntimeError, "Broken chunk"):
                inference.main(args)
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_invalid_dataset_is_bounded(self):
        from data.ft_dataset import FT_Dataset

        dataset = FT_Dataset.__new__(FT_Dataset)
        dataset.data_path = "training"
        dataset.sr = 16000
        dataset.data = ["invalid", "short"]
        with patch("data.ft_dataset.librosa.load",
                   side_effect=[OSError(), (np.zeros(16), 16000)]) as load:
            with self.assertRaisesRegex(ValueError, "No readable training clips"):
                dataset[0]
            self.assertEqual(load.call_count, 2)
