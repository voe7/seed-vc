import torch
from . import utils
from .mel_processing import spectrogram_torch
from .models import SynthesizerTrn


class ToneColorConverter:
    """OpenVoice augmentation used during V1 fine-tuning."""

    def __init__(self, config_path, device):
        hps = utils.get_hparams_from_file(config_path)

        model = SynthesizerTrn(
            len(getattr(hps, 'symbols', [])),
            hps.data.filter_length // 2 + 1,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        ).to(device)

        model.eval()
        self.model = model
        self.hps = hps
        self.device = device

    def load_ckpt(self, ckpt_path):
        checkpoint_dict = torch.load(ckpt_path, map_location=torch.device(self.device))
        a, b = self.model.load_state_dict(checkpoint_dict['model'], strict=False)
        print("Loaded checkpoint '{}'".format(ckpt_path))
        print('missing/unexpected keys:', a, b)


    def extract_se(self, waves, wave_lengths):
        
        device = self.device
        hps = self.hps
        gs = []
        
        for wav_tensor, wav_len in zip(waves, wave_lengths):
            y = wav_tensor[:wav_len]
            y = y[None, :]
            y = spectrogram_torch(y, hps.data.filter_length,
                                        hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                                        center=False).to(device)
            with torch.no_grad():
                g = self.model.ref_enc(y.transpose(1, 2)).unsqueeze(-1)
                gs.append(g.detach())
        gs = torch.stack(gs)
        gs = gs.squeeze(1).squeeze(-1)
        return gs

    def convert(self, src_waves, src_wave_lengths, src_se, tgt_se, tau=0.3):
        hps = self.hps
        # load audio
        with torch.no_grad():
            y = src_waves
            spec = spectrogram_torch(y, hps.data.filter_length,
                                    hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                                    center=False).to(self.device)
            spec_lengths = src_wave_lengths // hps.data.hop_length
            spec_lengths = spec_lengths.clamp(min=1, max=spec.size(2))
            audio = self.model.voice_conversion(spec, spec_lengths, sid_src=src_se.unsqueeze(-1), sid_tgt=tgt_se.unsqueeze(-1), tau=tau)[0]
        return audio
