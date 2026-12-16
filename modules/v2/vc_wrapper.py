from functools import partial

import torch
import librosa
import torchaudio
import numpy as np
from pydub import AudioSegment
from modules.audio import mel_frame_count, mel_spectrogram, pcm16
import modules.runtime  # noqa: F401 - Set cache defaults before importing huggingface_hub
from hf_utils import load_custom_model_from_hf

DEFAULT_REPO_ID = "Plachta/Seed-VC"
DEFAULT_CFM_CHECKPOINT = "v2/cfm_small.pth"
DEFAULT_AR_CHECKPOINT = "v2/ar_base.pth"

DEFAULT_CE_REPO_ID = "Plachta/ASTRAL-quantization"
DEFAULT_CE_NARROW_CHECKPOINT = "bsq32/bsq32_light.pth"
DEFAULT_CE_WIDE_CHECKPOINT = "bsq2048/bsq2048_light.pth"

DEFAULT_SE_REPO_ID = "funasr/campplus"
DEFAULT_SE_CHECKPOINT = "campplus_cn_common.bin"

class VoiceConversionWrapper(torch.nn.Module):
    def __init__(
            self,
            sr: int,
            hop_size: int,
            mel_fn: callable,
            cfm: torch.nn.Module,
            cfm_length_regulator: torch.nn.Module,
            content_extractor_narrow: torch.nn.Module,
            content_extractor_wide: torch.nn.Module,
            ar_length_regulator: torch.nn.Module,
            ar: torch.nn.Module,
            style_encoder: torch.nn.Module,
            vocoder: torch.nn.Module,
            ):
        super(VoiceConversionWrapper, self).__init__()
        self.sr = sr
        self.hop_size = hop_size
        self.mel_fn = mel_fn
        self.cfm = cfm
        self.cfm_length_regulator = cfm_length_regulator
        self.content_extractor_narrow = content_extractor_narrow
        self.content_extractor_wide = content_extractor_wide
        self.vocoder = vocoder
        if hasattr(vocoder, "remove_weight_norm"):
            vocoder.remove_weight_norm()
        self.ar_length_regulator = ar_length_regulator
        self.ar = ar
        self.style_encoder = style_encoder
        # Set streaming parameters
        self.overlap_frame_len = 16
        self.bitrate = "320k"
        self.compiled_decode_fn = None
        self.dit_compiled = False
        self.dit_max_context_len = 30  # in seconds
        self.ar_max_content_len = 1500  # in num of narrow tokens
        self.compile_len = 87 * self.dit_max_context_len

    def train(self, mode=True):
        super().train(mode)
        # Frozen frontends must keep their running statistics and disable dropout,
        # even when a training batch contains only one clip.
        for frontend in (self.content_extractor_wide, self.content_extractor_narrow, self.style_encoder):
            if frontend is not None:
                frontend.eval()
        return self

    def forward_cfm(self, content_indices_wide, content_lens, mels, mel_lens, style_vectors):
        device = content_indices_wide.device
        B = content_indices_wide.size(0)
        cond, _ = self.cfm_length_regulator(content_indices_wide, ylens=mel_lens)

        # randomly set a length as prompt
        prompt_len_max = mel_lens - 1
        prompt_len = (torch.rand([B], device=device) * prompt_len_max).floor().to(dtype=torch.long)
        prompt_len[torch.rand([B], device=device) < 0.1] = 0

        loss = self.cfm(mels, mel_lens, prompt_len, cond, style_vectors)
        return loss

    def forward_ar(self, content_indices_narrow, content_indices_wide, content_lens):
        device = content_indices_narrow.device
        duration_reduced_narrow_tokens = []
        duration_reduced_narrow_lens = []
        for bib in range(content_indices_narrow.size(0)):
            reduced, reduced_len = self.duration_reduction_func(content_indices_narrow[bib])
            duration_reduced_narrow_tokens.append(reduced)
            duration_reduced_narrow_lens.append(reduced_len)
        duration_reduced_narrow_tokens = torch.nn.utils.rnn.pad_sequence(duration_reduced_narrow_tokens,
            batch_first=True, padding_value=0).to(device)
        duration_reduced_narrow_lens = torch.LongTensor(duration_reduced_narrow_lens).to(device)

        # interpolate speech token to match acoustic feature length
        cond, _ = self.ar_length_regulator(duration_reduced_narrow_tokens)
        loss = self.ar(cond, duration_reduced_narrow_lens, content_indices_wide, content_lens)
        return loss

    def forward(self, waves_16k, mels, wave_lens_16k, mel_lens, forward_ar=False, forward_cfm=True):
        """
        Forward pass for the model.
        """
        # Both frozen quantizers use the same HuBERT output.
        with torch.no_grad():
            wide = self.content_extractor_wide
            features, content_lens = wide.extract_ssl(waves_16k, wave_lens_16k)
            content_indices_wide = wide.quantize_features(features, content_lens)[1]
            if forward_ar:
                content_indices_narrow = self.content_extractor_narrow.quantize_features(features, content_lens)[1]
        del features
        if forward_ar:
            loss_ar = self.forward_ar(content_indices_narrow.clone(), content_indices_wide.clone(), content_lens)
        else:
            loss_ar = torch.tensor(0.0, device=waves_16k.device, dtype=waves_16k.dtype)
        if forward_cfm:
            style_vectors = self.compute_style(waves_16k, wave_lens_16k)
            loss_cfm = self.forward_cfm(content_indices_wide, content_lens, mels, mel_lens, style_vectors)
        else:
            loss_cfm = torch.tensor(0.0, device=waves_16k.device, dtype=waves_16k.dtype)
        return loss_ar, loss_cfm

    def compile_ar(self):
        """
        Compile the AR model for inference.
        """
        self.compiled_decode_fn = torch.compile(
            self.ar.model.forward_generate,
            fullgraph=True,
            backend="aot_eager",
        )

    def compile_cfm(self):
        self.cfm.estimator.transformer = torch.compile(
            self.cfm.estimator.transformer,
            fullgraph=True,
            backend="aot_eager",
        )
        self.dit_compiled = True

    @staticmethod
    def strip_prefix(state_dict: dict, prefix: str = "module.") -> dict:
        """
        Strip the prefix from the state_dict keys.
        """
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith(prefix):
                new_key = k[len(prefix):]
            else:
                new_key = k
            new_state_dict[new_key] = v
        return new_state_dict

    @staticmethod
    def duration_reduction_func(token_seq, n_gram=1):
        """
        Args:
            token_seq: (T,)
        Returns:
            reduced_token_seq: (T')
            reduced_token_seq_len: T'
        """
        n_gram_seq = token_seq.unfold(0, n_gram, 1)
        mask = torch.all(n_gram_seq[1:] != n_gram_seq[:-1], dim=1)
        reduced_token_seq = torch.cat(
            (n_gram_seq[0, :n_gram], n_gram_seq[1:, -1][mask])
        )
        return reduced_token_seq, len(reduced_token_seq)
        
    @staticmethod
    def crossfade(chunk1, chunk2, overlap):
        """Apply crossfade between two audio chunks."""
        fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
        fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
        if len(chunk2) < overlap:
            chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
        else:
            chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
        return chunk2

    def _stream_wave_chunks(self, vc_wave, processed_frames, vc_mel, overlap_wave_len, 
                           generated_wave_chunks, previous_chunk, is_last_chunk, stream_output):
        """
        Helper method to handle streaming wave chunks.
        
        Args:
            vc_wave: The current wave chunk
            processed_frames: Number of frames processed so far
            vc_mel: The mel spectrogram
            overlap_wave_len: Length of overlap between chunks
            generated_wave_chunks: List of generated wave chunks
            previous_chunk: Previous wave chunk for crossfading
            is_last_chunk: Whether this is the last chunk
            stream_output: Whether to stream the output
            
        Returns:
            Tuple of (processed_frames, previous_chunk, should_break, mp3_bytes, full_audio)
            where should_break indicates if processing should stop
            mp3_bytes is the MP3 bytes if streaming, None otherwise
            full_audio is the full audio if this is the last chunk, None otherwise
        """
        wave = vc_wave.reshape(-1).float().cpu().numpy()
        if not np.isfinite(wave).all():
            raise RuntimeError("Non-finite V2 audio. Retry with --fp16 false.")
        if previous_chunk is not None:
            wave = self.crossfade(previous_chunk, wave, overlap_wave_len)
        if not is_last_chunk:
            if len(wave) <= overlap_wave_len:
                raise ValueError("Audio chunk is shorter than the required overlap")
            previous_chunk = wave[-overlap_wave_len:].copy()
            wave = wave[:-overlap_wave_len]
            processed_frames += vc_mel.size(2) - self.overlap_frame_len
        generated_wave_chunks.append(wave)
        mp3_bytes = None
        if stream_output:
            audio = AudioSegment(pcm16(wave).tobytes(), frame_rate=self.sr, sample_width=2, channels=1)
            mp3_bytes = audio.export(format="mp3", bitrate=self.bitrate).read()
        full_audio = None
        if is_last_chunk:
            full_audio = (self.sr, np.concatenate(generated_wave_chunks))
        return processed_frames, previous_chunk, is_last_chunk, mp3_bytes, full_audio

    def load_checkpoints(
            self,
            cfm_checkpoint_path = None,
            ar_checkpoint_path = None,
    ):
        def load_pair(model, regulator, name, path, default):
            path = path or load_custom_model_from_hf(DEFAULT_REPO_ID, default)
            weights = torch.load(path, map_location="cpu")["net"]
            model.load_state_dict(self.strip_prefix(weights[name]), strict=False)
            regulator.load_state_dict(self.strip_prefix(weights["length_regulator"]), strict=False)

        if self.cfm is not None:
            load_pair(self.cfm, self.cfm_length_regulator, "cfm", cfm_checkpoint_path, DEFAULT_CFM_CHECKPOINT)
        if self.ar is not None:
            load_pair(self.ar, self.ar_length_regulator, "ar", ar_checkpoint_path, DEFAULT_AR_CHECKPOINT)
            narrow = load_custom_model_from_hf(DEFAULT_CE_REPO_ID, DEFAULT_CE_NARROW_CHECKPOINT)
            self.content_extractor_narrow.load_state_dict(torch.load(narrow, map_location="cpu"), strict=False)

        content_extractor_wide_checkpoint_path = load_custom_model_from_hf(
            repo_id=DEFAULT_CE_REPO_ID,
            model_filename=DEFAULT_CE_WIDE_CHECKPOINT,
        )
        content_extractor_wide_checkpoint = torch.load(content_extractor_wide_checkpoint_path, map_location="cpu")
        self.content_extractor_wide.load_state_dict(
            content_extractor_wide_checkpoint, strict=False
        )

        # style encoder
        if self.style_encoder is None:
            return
        style_encoder_checkpoint_path = load_custom_model_from_hf(DEFAULT_SE_REPO_ID, DEFAULT_SE_CHECKPOINT, config_filename=None)
        style_encoder_checkpoint = torch.load(style_encoder_checkpoint_path, map_location="cpu")
        self.style_encoder.load_state_dict(style_encoder_checkpoint, strict=False)

    def setup_ar_caches(self, max_batch_size=1, max_seq_len=4096, dtype=torch.float32, device=torch.device("cpu")):
        self.ar.setup_caches(max_batch_size=max_batch_size, max_seq_len=max_seq_len, dtype=dtype, device=device)

    @torch.no_grad()
    def compute_style(self, waves_16k: torch.Tensor, wave_lens_16k: torch.Tensor = None):
        if wave_lens_16k is None:
            wave_lens_16k = [waves_16k.size(-1)] * waves_16k.size(0)
        feat_list = []
        for bib in range(waves_16k.size(0)):
            feat = torchaudio.compliance.kaldi.fbank(waves_16k[bib:bib + 1, :wave_lens_16k[bib]],
                               num_mel_bins=80,
                               dither=0,
                               sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True)
            feat_list.append(feat)
        max_feat_len = max([feat.size(0) for feat in feat_list])
        feat_lens = torch.tensor([feat.size(0) for feat in feat_list], dtype=torch.int32).to(waves_16k.device) // 2
        feat_list = [
            feat if feat.size(0) == max_feat_len else torch.nn.functional.pad(
                feat, (0, 0, 0, max_feat_len - feat.size(0)), value=float(feat.min().item())
            )
            for feat in feat_list
        ]
        feat = torch.stack(feat_list, dim=0)
        style = self.style_encoder(feat, feat_lens)
        return style

    @torch.inference_mode()
    def convert_timbre(
            self,
            source_audio_path: str,
            target_audio_path: str,
            diffusion_steps: int = 30,
            length_adjust: float = 1.0,
            inference_cfg_rate: float = 0.5,
            use_sway_sampling: bool = False,
            use_amo_sampling: bool = False,
            device: torch.device = None,
            dtype: torch.dtype = torch.float32,
    ):
        if use_sway_sampling or use_amo_sampling:
            raise ValueError("The V2 solver has no configurable sway or AMO sampling")
        _, (_, wave) = next(self.convert_voice_with_streaming(
            source_audio_path, target_audio_path, diffusion_steps, length_adjust,
            inference_cfg_rate, inference_cfg_rate,
            convert_style=False, device=device, dtype=dtype, stream_output=False,
        ))
        return wave[None]

    @torch.inference_mode()
    def convert_voice(
            self,
            source_audio_path: str,
            target_audio_path: str,
            diffusion_steps: int = 30,
            length_adjust: float = 1.0,
            inference_cfg_rate: float = 0.5,
            top_p: float = 0.7,
            temperature: float = 0.7,
            repetition_penalty: float = 1.5,
            use_sway_sampling: bool = False,
            use_amo_sampling: bool = False,
            device: torch.device = None,
            dtype: torch.dtype = torch.float32,
    ):
        if use_sway_sampling or use_amo_sampling:
            raise ValueError("The V2 solver has no configurable sway or AMO sampling")
        _, (_, wave) = next(self.convert_voice_with_streaming(
            source_audio_path, target_audio_path, diffusion_steps, length_adjust,
            inference_cfg_rate, inference_cfg_rate,
            top_p=top_p, temperature=temperature, repetition_penalty=repetition_penalty,
            convert_style=True, device=device, dtype=dtype, stream_output=False,
        ))
        return wave[None]

    def _process_content_features(self, wave, include_narrow=False):
        """Run the shared HuBERT frontend only once per overlapping window."""
        wide = self.content_extractor_wide
        window, overlap = 30 * 16000, 5 * 16000
        wide_parts, narrow_parts = [], []
        start = 0
        while start < wave.size(-1):
            chunk = wave[:, start:start + window]
            features, lengths = wide.extract_ssl(chunk, [chunk.size(-1)], output_device=next(wide.parameters()).device)
            skip = 250 if start else 0
            wide_parts.append(wide.quantize_features(features, lengths)[1][:, skip:])
            if include_narrow:
                narrow = self.content_extractor_narrow.quantize_features(features, lengths)[1]
                narrow_parts.append(narrow[:, skip:])
            if start + window >= wave.size(-1):
                break
            start += window - overlap
        return torch.cat(wide_parts, dim=1), torch.cat(narrow_parts, dim=1) if include_narrow else None

    @torch.inference_mode()
    def convert_voice_with_streaming(
            self,
            source_audio_path: str,
            target_audio_path: str,
            diffusion_steps: int = 30,
            length_adjust: float = 1.0,
            intelligebility_cfg_rate: float = 0.7,
            similarity_cfg_rate: float = 0.7,
            top_p: float = 0.7,
            temperature: float = 0.7,
            repetition_penalty: float = 1.5,
            convert_style: bool = False,
            anonymization_only: bool = False,
            device: torch.device = None,
            dtype: torch.dtype = torch.float16,
            stream_output: bool = True,
    ):
        """
        Convert voice with streaming support for long audio files.
        
        Args:
            source_audio_path: Path to source audio file
            target_audio_path: Path to target audio file
            diffusion_steps: Number of diffusion steps (default: 30)
            length_adjust: Length adjustment factor (default: 1.0)
            intelligebility_cfg_rate: CFG rate for intelligibility (default: 0.7)
            similarity_cfg_rate: CFG rate for similarity (default: 0.7)
            top_p: Top-p sampling parameter (default: 0.7)
            temperature: Temperature for sampling (default: 0.7)
            repetition_penalty: Repetition penalty (default: 1.5)
            device: Device to use (defaults to the model device)
            dtype: Data type to use (default: float16)
            stream_output: Whether to stream the output (default: True)
            
        Returns:
            If stream_output is True, yields (mp3_bytes, full_audio) tuples
            If stream_output is False, yields (None, (sample_rate, waveform)) once
        """
        if device is None:
            device = next(self.parameters()).device
        device = torch.device(device)
        use_amp = device.type != "cpu" and dtype in (torch.float16, torch.bfloat16)
        if diffusion_steps < 1 or length_adjust <= 0:
            raise ValueError("Diffusion steps and length adjustment must be positive")
        if convert_style and self.ar is None:
            raise ValueError("Style conversion requires the AR model")
        # Load audio
        source_wave = librosa.load(source_audio_path, sr=self.sr)[0]
        target_wave = librosa.load(target_audio_path, sr=self.sr, duration=self.dit_max_context_len - 5)[0]
        
        # Limit target audio to 25 seconds
        target_wave = target_wave[:self.sr * (self.dit_max_context_len - 5)]
        
        target_wave_tensor = torch.as_tensor(target_wave, device=device)[None]

        # Resample to 16kHz for feature extraction
        source_wave_16k = librosa.resample(source_wave, orig_sr=self.sr, target_sr=16000)
        target_wave_16k = librosa.resample(target_wave, orig_sr=self.sr, target_sr=16000)
        source_wave_16k_tensor = torch.from_numpy(source_wave_16k)[None]
        target_wave_16k_tensor = torch.from_numpy(target_wave_16k)[None]

        # The stock source transform is only used for its output length.
        if isinstance(self.mel_fn, partial) and self.mel_fn.func is mel_spectrogram:
            source_mel_len = mel_frame_count(len(source_wave), **self.mel_fn.keywords)
        else:
            source_mel_len = self.mel_fn(torch.as_tensor(source_wave, device=device)[None]).size(2)
        target_mel = self.mel_fn(target_wave_tensor)
        target_mel_len = target_mel.size(2)
        
        # Set up chunk processing parameters
        max_context_window = self.sr // self.hop_size * self.dit_max_context_len
        overlap_wave_len = self.overlap_frame_len * self.hop_size
        
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            # Compute content features
            source_content_indices, source_narrow_indices = self._process_content_features(source_wave_16k_tensor, convert_style)
            target_content_indices, target_narrow_indices = self._process_content_features(target_wave_16k_tensor, convert_style)
            # Compute style features
            target_style = self.compute_style(target_wave_16k_tensor.to(device))
            prompt_condition, _, = self.cfm_length_regulator(target_content_indices,
                                                             ylens=torch.tensor([target_mel_len], device=device))

        # prepare for streaming
        generated_wave_chunks = []
        processed_frames = 0
        previous_chunk = None
        if convert_style:
            src_narrow_reduced, _ = self.duration_reduction_func(source_narrow_indices[0], 1)
            tgt_narrow_reduced, tgt_narrow_len = self.duration_reduction_func(target_narrow_indices[0], 1)
            max_chunk_size = self.ar_max_content_len - tgt_narrow_len

            if max_chunk_size <= 0:
                raise ValueError("Reference is too long for the AR context")
            for i in range(0, len(src_narrow_reduced), max_chunk_size):
                is_last_chunk = i + max_chunk_size >= len(src_narrow_reduced)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    chunk = src_narrow_reduced[i:i + max_chunk_size]
                    if anonymization_only:
                        chunk_ar_cond = self.ar_length_regulator(chunk[None])[0]
                        chunk_ar_out = self.ar.generate(chunk_ar_cond, torch.zeros([1, 0]).long().to(device),
                                                        compiled_decode_fn=self.compiled_decode_fn,
                                                      top_p=top_p, temperature=temperature,
                                                      repetition_penalty=repetition_penalty)
                    else:
                        # For each chunk, we need to include tgt_narrow_reduced as context
                        chunk_ar_cond = self.ar_length_regulator(torch.cat([tgt_narrow_reduced, chunk], dim=0)[None])[0]
                        chunk_ar_out = self.ar.generate(chunk_ar_cond, target_content_indices, compiled_decode_fn=self.compiled_decode_fn,
                                                      top_p=top_p, temperature=temperature,
                                                      repetition_penalty=repetition_penalty)
                    chunkar_out_mel_len = torch.LongTensor([int(source_mel_len / source_content_indices.size(
                        -1) * chunk_ar_out.size(-1) * length_adjust)]).to(device)
                    # Length regulation
                    chunk_cond, _ = self.cfm_length_regulator(chunk_ar_out, ylens=chunkar_out_mel_len)
                    cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
                    original_len = cat_condition.size(1)
                    # pad cat_condition to compile_len
                    if self.dit_compiled:
                        cat_condition = torch.nn.functional.pad(cat_condition,
                                                                (0, 0, 0, self.compile_len - cat_condition.size(1),),
                                                                value=0)
                    # Voice Conversion
                    vc_mel = self.cfm.inference(
                        cat_condition,
                        torch.tensor([original_len], device=device),
                        target_mel, target_style, diffusion_steps,
                        inference_cfg_rate=[intelligebility_cfg_rate, similarity_cfg_rate],
                        random_voice=anonymization_only,
                    )
                    vc_mel = vc_mel[:, :, target_mel_len:original_len]
                vc_wave = self.vocoder(vc_mel.float()).reshape(1, -1)
                processed_frames, previous_chunk, should_break, mp3_bytes, full_audio = self._stream_wave_chunks(
                    vc_wave, processed_frames, vc_mel, overlap_wave_len,
                    generated_wave_chunks, previous_chunk, is_last_chunk, stream_output
                )

                if stream_output or should_break:
                    yield mp3_bytes, full_audio
                if should_break:
                    break
        else:
            cond, _ = self.cfm_length_regulator(source_content_indices, ylens=torch.tensor([max(1, int(source_mel_len * length_adjust))], device=device))

            # Process in chunks for streaming
            max_source_window = max_context_window - target_mel.size(2)
            if max_source_window <= self.overlap_frame_len:
                raise ValueError("Reference is too long for the diffusion context")

            # Generate chunk by chunk and stream the output
            while processed_frames < cond.size(1):
                chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
                is_last_chunk = processed_frames + max_source_window >= cond.size(1)
                cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
                original_len = cat_condition.size(1)
                # pad cat_condition to compile_len
                if self.dit_compiled:
                    cat_condition = torch.nn.functional.pad(cat_condition,
                                                            (0, 0, 0, self.compile_len - cat_condition.size(1),), value=0)
                with torch.autocast(device_type=device.type, enabled=False):
                    # Voice Conversion
                    vc_mel = self.cfm.inference(
                        cat_condition,
                        torch.tensor([original_len], device=device),
                        target_mel, target_style, diffusion_steps,
                        inference_cfg_rate=[intelligebility_cfg_rate, similarity_cfg_rate],
                        random_voice=anonymization_only,
                    )
                vc_mel = vc_mel[:, :, target_mel_len:original_len]
                vc_wave = self.vocoder(vc_mel.float()).reshape(1, -1)

                processed_frames, previous_chunk, should_break, mp3_bytes, full_audio = self._stream_wave_chunks(
                    vc_wave, processed_frames, vc_mel, overlap_wave_len,
                    generated_wave_chunks, previous_chunk, is_last_chunk, stream_output
                )
                
                if stream_output or should_break:
                    yield mp3_bytes, full_audio
                if should_break:
                    break
