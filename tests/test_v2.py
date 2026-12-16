"""V2 smoke tests with small random models and no external checkpoints."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.v2.ar import NaiveModelArgs, NaiveTransformer, NaiveWrapper
from modules.v2.cfm import CFM
from modules.v2.dit_wrapper import DiT
from modules.v2.vc_wrapper import VoiceConversionWrapper


def devices():
    yield torch.device("cpu")
    if torch.backends.mps.is_available():
        yield torch.device("mps")


class V2Tests(unittest.TestCase):
    def test_frozen_encoders_stay_in_eval_during_training(self):
        for with_ar in (True, False):
            narrow = torch.nn.Dropout() if with_ar else None
            wide, speaker = torch.nn.Dropout(), torch.nn.BatchNorm1d(8)
            model = VoiceConversionWrapper(
                22050, 256, None, torch.nn.Linear(8, 8), None, narrow, wide,
                None, None, speaker, None,
            )
            model.eval().train()
            self.assertTrue(model.cfm.training)
            self.assertFalse(wide.training)
            if with_ar:
                self.assertFalse(narrow.training)
            self.assertFalse(speaker.training)
            self.assertEqual(speaker(torch.ones(1, 8)).shape, (1, 8))

    def test_single_example_and_tail_batch(self):
        for device in devices():
            estimator = DiT(time_as_token=True, style_as_token=True, uvit_skip_connection=False,
                            block_size=128, depth=1, num_heads=2, hidden_dim=64,
                            in_channels=80, content_dim=512, style_encoder_dim=192,
                            class_dropout_prob=0.1, dropout_rate=0., attn_dropout_rate=0.)
            model = CFM(estimator).to(device)
            for n in (2, 1):
                model.zero_grad()
                loss = model(torch.randn(n, 80, 32, device=device), torch.full((n,), 32, device=device),
                             torch.full((n,), 8, device=device), torch.randn(n, 32, 512, device=device),
                             torch.randn(n, 192, device=device))
                loss.backward()
                self.assertTrue(loss.isfinite().all())

    @torch.inference_mode()
    def test_ar_cache_bound(self):
        for device in devices():
            config = NaiveModelArgs(dim=64, n_layer=1, n_head=2, n_local_heads=1, intermediate_size=128,
                                    vocab_size=17, max_seq_len=16)
            model = NaiveWrapper(NaiveTransformer(config)).eval().to(device)
            model.setup_caches(1, 16, dtype=torch.float32)
            ref = torch.tensor([[2, 3]], device=device)
            tokens = model.generate(torch.randn(1, 5, 64, device=device), ref)
            self.assertEqual(tokens.shape, (1, 8))
            self.assertTrue((tokens < 16).all())
            with self.assertRaises(ValueError):
                model.generate(torch.randn(1, 16, 64, device=device), ref)

    @patch("modules.v2.vc_wrapper.AudioSegment")
    @patch("modules.v2.vc_wrapper.librosa.load")
    def test_timbre_uses_model_device_without_stream_encoding(self, load, audio):
        load.return_value = (np.ones(16000, dtype=np.float32), 16000)
        for device in devices():
            class DummyCFM(torch.nn.Linear):
                def inference(self, condition, *args, **kwargs):
                    return condition.transpose(1, 2)

            wrapper = VoiceConversionWrapper(
                16000, 160, lambda wave: wave[:, None, ::160], DummyCFM(1, 1),
                lambda data, ylens: (torch.ones(1, int(ylens[0]), 1, device=data.device), None),
                None, None, None, None, None, lambda x: x.repeat_interleave(160, -1),
            ).eval().to(device)
            wrapper.compute_style = lambda x: x
            wrapper._process_content_features = lambda *args: (torch.ones(1, 10, device=device), None)
            outputs = list(wrapper.convert_voice_with_streaming("source", "reference", stream_output=False))
            self.assertEqual(len(outputs), 1)
            self.assertIsNone(outputs[0][0])
            sr, wave = outputs[0][1]
            self.assertEqual((sr, len(wave)), (16000, 16000))
            audio.assert_not_called()

    @torch.inference_mode()
    def test_masked_cache_prefix_matches_full_attention(self):
        for device in devices():
            config = NaiveModelArgs(dim=64, n_layer=1, n_head=2, n_local_heads=1, intermediate_size=128,
                                    vocab_size=17, max_seq_len=256)
            model = NaiveTransformer(config).eval().to(device)
            model.setup_caches(1, 256, dtype=torch.float32, device=device)
            data = torch.randn(1, 12, 64, device=device)
            pos = torch.arange(12, device=device)
            full = model.forward_generate(data, pos, pos).logits
            short = model.forward_generate(data, pos, pos, cache_length=128).logits
            torch.testing.assert_close(short, full, atol=1e-5, rtol=1e-5)

    def test_lazy_v2_style_upgrade(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from modules.v2.runtime import V2Session

        session = V2Session(SimpleNamespace(compile=False), "cpu")
        timbre, style = Mock(ar=None), Mock()
        for model in (timbre, style):
            model.convert_voice_with_streaming.return_value = [(None, (16000, np.ones(320)))]
        with patch.object(session, "_load", side_effect=[timbre, style]) as load:
            for enabled in (False, False, True, False):
                list(session.convert("s", "r", convert_style=enabled, stream_output=False))
            self.assertEqual([call.args[0] for call in load.call_args_list], [False, True])
            self.assertEqual(session.dtype, torch.float32)
            session.unload()
            self.assertIsNone(session._model)

    def test_wide_and_narrow_share_frontend(self):
        class DummyEncoder(torch.nn.Linear):
            def extract_ssl(self, data, lens, output_device):
                features = data[:, ::320, None]
                return features, [features.size(1)]

            def quantize_features(self, features, lens):
                return None, features[:, :, 0], lens

        wide = DummyEncoder(1, 1)
        wrapper = VoiceConversionWrapper(16000, 160, None, None, None, DummyEncoder(1, 1),
                                         wide, None, None, None, None)
        data = torch.arange(31 * 16000)[None]
        with patch.object(wide, "extract_ssl", wraps=wide.extract_ssl) as extract:
            a, b = wrapper._process_content_features(data, True)
            self.assertEqual(extract.call_count, 2)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, data[:, ::320])
