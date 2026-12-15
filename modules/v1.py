"""Shared V1 model loading and chunked conversion for CLI and WebUI."""
import hashlib
from threading import Lock

import librosa
import numpy as np
import torch
import torchaudio
import yaml

import modules.runtime  # noqa: F401 - Set cache defaults before importing huggingface_hub
from hf_utils import load_custom_model_from_hf
from modules.audio import adjust_pitch, mel_frame_count
from modules.commons import build_model, load_checkpoint, recursive_munch


def load_v1_models(args, device):
    fp16 = args.fp16 and device.type != "cpu"
    print(f"Device: {device}, diffusion fp16: {fp16}")
    if not args.f0_condition:
        if not args.checkpoint:
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf("Plachta/Seed-VC",
                                                                            "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                                                                            "config_dit_mel_seed_uvit_whisper_small_wavenet.yml")
        else:
            dit_checkpoint_path = args.checkpoint
            dit_config_path = args.config
        f0_fn = None
    else:
        if not args.checkpoint:
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf("Plachta/Seed-VC",
                                                                             "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                                                                             "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
        else:
            dit_checkpoint_path = args.checkpoint
            dit_config_path = args.config
        # f0 extractor
        from modules.rmvpe import RMVPE

        model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
        f0_extractor = RMVPE(model_path, is_half=False, device=device)
        f0_fn = f0_extractor.infer_from_audio

    with open(dit_config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = 'DiT'
    model = build_model(model_params, stage="DiT")
    sr = config["preprocess_params"]["sr"]

    # Load checkpoints
    model, _, _, _ = load_checkpoint(
        model,
        None,
        dit_checkpoint_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )
    for key in model:
        model[key].eval()
        model[key].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # Load additional modules
    from modules.campplus.DTDNN import CAMPPlus

    campplus_ckpt_path = load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    vocoder_type = model_params.vocoder.type

    if vocoder_type == 'bigvgan':
        from modules.bigvgan import bigvgan
        bigvgan_name = model_params.vocoder.name
        bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
        # remove weight norm in the model and set to eval mode
        bigvgan_model.remove_weight_norm()
        bigvgan_model = bigvgan_model.eval().to(device)
        vocoder_fn = bigvgan_model
    elif vocoder_type == 'hifigan':
        from modules.hifigan.generator import HiFTGenerator
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor
        hift_config = yaml.safe_load(open('configs/hifigan.yml', 'r'))
        hift_gen = HiFTGenerator(**hift_config['hift'], f0_predictor=ConvRNNF0Predictor(**hift_config['f0_predictor']))
        hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", 'hift.pt', None)
        hift_gen.load_state_dict(torch.load(hift_path, map_location='cpu'))
        hift_gen.eval()
        hift_gen.to(device)
        vocoder_fn = hift_gen
    elif vocoder_type == "vocos":
        vocos_config = yaml.safe_load(open(model_params.vocoder.vocos.config, 'r'))
        vocos_path = model_params.vocoder.vocos.path
        vocos_model_params = recursive_munch(vocos_config['model_params'])
        vocos = build_model(vocos_model_params, stage='mel_vocos')
        vocos_checkpoint_path = vocos_path
        vocos, _, _, _ = load_checkpoint(vocos, None, vocos_checkpoint_path,
                                         load_only_params=True, ignore_modules=[], is_distributed=False)
        _ = [vocos[key].eval().to(device) for key in vocos]
        total_params = sum(sum(p.numel() for p in vocos[key].parameters() if p.requires_grad) for key in vocos.keys())
        print(f"Vocoder model total parameters: {total_params / 1_000_000:.2f}M")
        vocoder_fn = vocos.decoder
    else:
        raise ValueError(f"Unknown vocoder type: {vocoder_type}")

    # Honor the FP32 override on MPS even outside diffusion autocast.
    encoder_dtype = torch.float16 if fp16 else torch.float32
    speech_tokenizer_type = model_params.speech_tokenizer.type
    if speech_tokenizer_type == 'whisper':
        # whisper
        from transformers import AutoFeatureExtractor, WhisperModel
        whisper_name = model_params.speech_tokenizer.name
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=encoder_dtype)
        del whisper_model.decoder
        whisper_model.eval().to(device)
        whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

        def semantic_fn(waves_16k):
            ori_inputs = whisper_feature_extractor([waves_16k.squeeze(0).cpu().numpy()],
                                                   return_tensors="pt",
                                                   return_attention_mask=True, sampling_rate=16000)
            ori_input_features = whisper_model._mask_input_features(
                ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(device)
            with torch.no_grad():
                ori_outputs = whisper_model.encoder(
                    ori_input_features.to(whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            S_ori = ori_outputs.last_hidden_state.to(torch.float32)
            S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
            return S_ori
    elif speech_tokenizer_type == 'cnhubert':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            HubertModel,
        )
        hubert_model_name = config['model_params']['speech_tokenizer']['name']
        hubert_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(hubert_model_name)
        hubert_model = HubertModel.from_pretrained(hubert_model_name)
        hubert_model = hubert_model.to(device)
        hubert_model = hubert_model.eval()
        hubert_model = hubert_model.to(dtype=encoder_dtype)

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = hubert_feature_extractor(ori_waves_16k_input_list,
                                                  return_tensors="pt",
                                                  return_attention_mask=True,
                                                  padding=True,
                                                  sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = hubert_model(
                    ori_inputs.input_values.to(dtype=encoder_dtype),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    elif speech_tokenizer_type == 'xlsr':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Model,
        )
        model_name = config['model_params']['speech_tokenizer']['name']
        output_layer = config['model_params']['speech_tokenizer']['output_layer']
        wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        wav2vec_model = Wav2Vec2Model.from_pretrained(model_name)
        wav2vec_model.encoder.layers = wav2vec_model.encoder.layers[:output_layer]
        wav2vec_model.eval().to(device=device, dtype=encoder_dtype)

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = wav2vec_feature_extractor(ori_waves_16k_input_list,
                                                   return_tensors="pt",
                                                   return_attention_mask=True,
                                                   padding=True,
                                                   sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = wav2vec_model(
                    ori_inputs.input_values.to(dtype=encoder_dtype),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    else:
        raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")
    # Generate mel spectrograms
    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr,
        "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
        "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
        "center": False
    }
    from modules.audio import mel_spectrogram

    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    return (
        model,
        semantic_fn,
        f0_fn,
        vocoder_fn,
        campplus_model,
        to_mel,
        mel_fn_args,
    )


def crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def read_audio(source, target, sr):
    return librosa.load(source, sr=sr)[0], librosa.load(target, sr=sr, duration=25)[0][:sr * 25]


def encode_source(semantic_fn, wave):
    # 30 s windows with 5 s of left context. Slicing avoids concatenating
    # a copy of the preceding window for every overlapping chunk.
    window, overlap = 30 * 16000, 5 * 16000
    if wave.size(-1) <= window:
        return semantic_fn(wave)
    features = [semantic_fn(wave[:, :window])]
    for pos in range(window, wave.size(-1), window - overlap):
        chunk = wave[:, pos - overlap:pos + window - overlap]
        features.append(semantic_fn(chunk)[:, 250:])
    return torch.cat(features, dim=1)


class ReferenceCache:
    """One decoded reference per model bundle. Never reuse by filename alone."""
    def __init__(self):
        self._entry = None
        self._lock = Lock()

    def get(self, wave, compute):
        key = hashlib.sha256(wave.tobytes()).digest()
        with self._lock:
            if self._entry is None or self._entry[0] != key:
                self._entry = (key, compute())
            return self._entry[1]


def prepare_reference(models, device, reference):
    model, semantic_fn, f0_fn, _, speaker, mel_fn, params = models
    wave = torch.as_tensor(reference, dtype=torch.float32, device=device)[None]
    wave16 = torchaudio.functional.resample(wave, params["sampling_rate"], 16000)
    features = semantic_fn(wave16)
    mel = mel_fn(wave)
    fb = torchaudio.compliance.kaldi.fbank(wave16, num_mel_bins=80, dither=0, sample_frequency=16000)
    style = speaker((fb - fb.mean(dim=0, keepdim=True))[None])
    pitch = None
    if f0_fn is not None:
        pitch = torch.as_tensor(f0_fn(wave16[0], thred=0.03), device=device)[None]
    lengths = torch.tensor([mel.size(2)], device=device)
    prompt = model.length_regulator(features, ylens=lengths, n_quantizers=3, f0=pitch)[0]
    return mel, style, prompt, pitch


@torch.inference_mode()
def convert_chunks(models, device, source, reference, steps, length_adjust, cfg,
                   auto_adjust, pitch_shift, fp16, cache=None):
    """Yield finite mono float chunks and a final-chunk flag."""
    model, semantic_fn, f0_fn, vocoder, _, _, params = models
    sr, hop = params["sampling_rate"], params["hop_size"]
    frames = int(mel_frame_count(len(source), **params) * length_adjust)
    if frames < 1 or steps < 1:
        raise ValueError("Conversion requires positive frame and diffusion step counts")
    wave = torch.as_tensor(source, dtype=torch.float32, device=device)[None]
    wave16 = torchaudio.functional.resample(wave, sr, 16000)
    features = encode_source(semantic_fn, wave16)

    def prepare():
        return prepare_reference(models, device, reference)

    mel, style, prompt, ref_pitch = prepare() if cache is None else cache.get(reference, prepare)
    pitch = None
    if f0_fn is not None:
        src_pitch = torch.as_tensor(f0_fn(wave16[0], thred=0.03), device=device)[None]
        pitch = adjust_pitch(src_pitch, ref_pitch, auto_adjust, pitch_shift)
    lengths = torch.tensor([frames], device=device)
    cond = model.length_regulator(features, ylens=lengths, n_quantizers=3, f0=pitch)[0]
    del features, wave, wave16

    window = sr // hop * 30 - mel.size(2)
    overlap = 16
    if window <= overlap:
        raise ValueError("Reference leaves too little context for conversion")
    previous = None
    for pos in range(0, cond.size(1), window - overlap):
        last = pos + window >= cond.size(1)
        combined = torch.cat([prompt, cond[:, pos:pos + window]], dim=1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16 and device.type != "cpu"):
            target = model.cfm.inference(
                combined, torch.tensor([combined.size(1)], device=device), mel, style, None,
                steps, inference_cfg_rate=cfg,
            )
        chunk = vocoder(target[:, :, mel.size(2):].float()).reshape(-1).float().cpu().numpy()
        if not np.isfinite(chunk).all():
            raise RuntimeError("Non-finite audio. Retry with --fp16 false.")
        if previous is not None:
            chunk = crossfade(previous, chunk, overlap * hop)
        if last:
            yield chunk, True
            break
        previous = chunk[-overlap * hop:]
        yield chunk[:-overlap * hop], False
