"""Qwen3.5 vision/language with a frozen Qwen2.5-Omni audio tower.

This entry is intentionally independent of the legacy Omni2Vec processor and
model loaders. Audio tokens are projected into the language input space; the
final retrieval representation is still the shared language representation.
"""
from pathlib import Path
import json
import re

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from src.model.optional_backends import disable_broken_peft_bitsandbytes
from src.model.processor import open_audio, open_image
from src.data.dataset.video_local_dataset import _decode_video, _sample_indices

TARGETS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z',
           'in_proj_b', 'in_proj_a', 'out_proj', 'gate_proj', 'up_proj', 'down_proj'}

def load_audio_tower(path, dtype=torch.bfloat16):
    """Load only audio tensors, never materialize the second language model."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniAudioEncoderConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder, SinusoidsPositionEmbedding
    path = Path(path)
    cfg = json.loads((path / 'config.json').read_text())
    cfg = cfg.get('thinker_config', cfg)['audio_config']
    config = Qwen2_5OmniAudioEncoderConfig(**cfg)
    config._attn_implementation = 'sdpa'
    with init_empty_weights():
        tower = Qwen2_5OmniAudioEncoder(config)
    tower.to_empty(device='cpu')
    # to_empty also replaces nonpersistent buffers; restore deterministic
    # sinusoids, which are intentionally absent from the checkpoint index.
    tower.positional_embedding = SinusoidsPositionEmbedding(config.max_source_positions, config.d_model)
    index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    selected = {k: v for k, v in index.items() if k.startswith(('thinker.audio_tower.', 'audio_tower.'))}
    state = {}
    for filename in sorted(set(selected.values())):
        with safe_open(path / filename, framework='pt', device='cpu') as shard:
            for key in sorted(k for k, v in selected.items() if v == filename):
                state[key.split('audio_tower.', 1)[1]] = shard.get_tensor(key)
    tower.load_state_dict(state, strict=True)
    tower.to(dtype=dtype).requires_grad_(False).eval()
    return tower


def audio_lengths(lengths):
    after_cnn = (lengths - 1) // 2 + 1
    return after_cnn, (after_cnn - 2) // 2 + 1


class HybridProcessor:
    def __init__(self, model_path, audio_path, max_pixels=1003520, video_frames=8):
        from transformers import AutoProcessor, WhisperFeatureExtractor
        self.native = AutoProcessor.from_pretrained(model_path, padding_side='right',
                                                   min_pixels=4096, max_pixels=max_pixels)
        self.tokenizer = self.native.tokenizer
        self.tokenizer.padding_side = 'right'
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(audio_path)
        self.max_pixels, self.video_frames = max_pixels, video_frames
        self.model_path, self.audio_path = str(model_path), str(audio_path)
        for name in ('<|audio_start|>', '<|audio_pad|>', '<|audio_end|>'):
            if name not in self.tokenizer.get_vocab():
                raise ValueError('Native tokenizer has no audio token: ' + name)
        self.audio_token_id = self.tokenizer.convert_tokens_to_ids('<|audio_pad|>')

    def save_pretrained(self, path):
        self.native.save_pretrained(path)
        self.feature_extractor.save_pretrained(Path(path) / 'audio_processor')

    def sample(self, text, images=None, video=None, audio=None, max_length=4096):
        """Trim text before tokenization; media spans are never truncated."""
        from qwen_vl_utils import process_vision_info
        text = '\n'.join(text) if isinstance(text, list) else str(text or ' ')
        # Source instructions and content are preserved; old media markers are
        # replaced with the new backbone's native chat/media formatting.
        text = re.sub(r'<\|(?:vision_start|vision_end|image_\d+|image_pad|video_pad|audio_start|audio_end|audio_bos|audio_eos|audio_pad|AUDIO)\|>', '', text)
        parts, features, mask, count = [], None, None, 0
        if images:
            for image in images:
                parts.append({'type': 'image', 'image': image, 'min_pixels': 4096,
                              'max_pixels': max(4096, self.max_pixels // len(images))})
        if video:
            parts.append({'type': 'video', 'video': video, 'fps': 2.0, 'min_frames': 2,
                          'max_frames': self.video_frames, 'total_pixels': self.max_pixels,
                          'min_pixels': 4096, 'max_pixels': self.max_pixels // len(video)})
        if audio is not None:
            waveform = np.asarray(audio, dtype=np.float32)
            audio_batch = self.feature_extractor(waveform, sampling_rate=16000,
                padding='longest', truncation=False, return_attention_mask=True, return_tensors='pt')
            features, mask = audio_batch['input_features'], audio_batch['attention_mask']
            _, lengths = audio_lengths(mask.sum(-1))
            count = int(lengths[0])
            if count < 1:
                raise ValueError('Audio is shorter than one encoder output token')
            parts.append({'type': 'text', 'text': '<|audio_start|>' + '<|audio_pad|>' * count + '<|audio_end|>'})
        text_part = {'type': 'text', 'text': text}
        parts.append(text_part)
        chat = [{'role': 'user', 'content': parts}]
        image_inputs, video_inputs, video_kwargs = process_vision_info(chat,
            image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        metadata = None
        if video_inputs:
            video_inputs, metadata = map(list, zip(*video_inputs))
        for _ in range(16):
            formatted = self.native.apply_chat_template(chat, tokenize=False,
                add_generation_prompt=False, enable_thinking=False).rstrip()
            kwargs = dict(text=[formatted], images=image_inputs, videos=video_inputs,
                          padding=False, truncation=False, return_tensors='pt', do_resize=False)
            if video_inputs:
                kwargs.update(video_kwargs, video_metadata=metadata)
            result = dict(self.native(**kwargs))
            length = int(result['attention_mask'].sum())
            if length <= max_length:
                if features is not None:
                    result['input_features'] = features
                    result['feature_attention_mask'] = mask
                    if int((result['input_ids'] == self.audio_token_id).sum()) != count:
                        raise ValueError('Audio placeholder/token length mismatch')
                return result
            ids = self.tokenizer.encode(text_part['text'], add_special_tokens=False)
            if not ids:
                raise ValueError('Media tokens alone exceed the configured sequence length')
            remove = min(len(ids), length - max_length + 8)
            text_part['text'] = self.tokenizer.decode(ids[:-remove], skip_special_tokens=False) if remove < len(ids) else ''
        raise ValueError('Cannot fit input without truncating media tokens')


class HybridEmbedder(nn.Module):
    def __init__(self, model_name_or_path, audio_path, audio_token_id):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3_5Model
        disable_broken_peft_bitsandbytes()
        body = Qwen3_5Model.from_pretrained(model_name_or_path, dtype=torch.bfloat16, attn_implementation='sdpa')
        targets = [n for n, m in body.named_modules() if n.startswith('language_model.')
                   and n.split('.')[-1] in TARGETS and isinstance(m, nn.Linear)]
        body.requires_grad_(False)
        self.model = get_peft_model(body, LoraConfig(r=16, lora_alpha=64,
            lora_dropout=.1, target_modules=targets, bias='none', init_lora_weights='gaussian'))
        self.audio_tower = load_audio_tower(audio_path)
        self.audio_projector = nn.Linear(self.audio_tower.config.output_dim,
                                       body.config.text_config.hidden_size, bias=False)
        self.model_path = str(model_name_or_path)
        self.audio_path = str(audio_path)
        self.audio_token_id = audio_token_id

    @property
    def device(self):
        return next(self.model.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        self.audio_tower.eval()
        self.model.get_base_model().visual.eval()
        return self

    def _audio(self, sample):
        if '_audio_features' not in sample:
            features = sample['input_features'].to(self.device, self.audio_tower.dtype)
            mask = sample['feature_attention_mask'].to(self.device)
            lengths = mask.sum(-1)
            packed = features.permute(0, 2, 1)[mask.bool()].permute(1, 0)
            after_cnn, expected = audio_lengths(lengths)
            with torch.no_grad():
                output = self.audio_tower(packed, feature_lens=lengths,
                    aftercnn_lens=after_cnn, return_dict=True).last_hidden_state
            if output.shape[0] != int(expected.sum()):
                raise ValueError('Frozen audio output length differs from placeholders')
            sample['_audio_features'] = output.detach()
        return self.audio_projector(sample['_audio_features'].to(self.audio_projector.weight.dtype))

    def forward(self, _hybrid_samples=None, **inputs):
        samples = _hybrid_samples
        if not samples:
            raise ValueError('Use HybridProcessor/HybridCollator for this backbone')
        body = self.model.get_base_model()
        ids = inputs['input_ids'].to(self.device)
        attention = inputs['attention_mask'].to(self.device)
        if len(samples) != ids.shape[0]:
            raise ValueError(f'Hybrid sample ownership mismatch: {len(samples)} media rows for {ids.shape[0]} token rows')
        # PEFT checkpointing can mark frozen embedding outputs as grad-requiring
        # leaves. Scatter into a non-leaf copy so audio gradients remain valid.
        embeds = body.get_input_embeddings()(ids).clone()
        image_grids, video_grids = [], []
        for index, sample in enumerate(samples):
            for kind, key, grid_key, token in (
                ('image', 'pixel_values', 'image_grid_thw', body.config.image_token_id),
                ('video', 'pixel_values_videos', 'video_grid_thw', body.config.video_token_id)):
                if key not in sample:
                    continue
                grid = sample[grid_key].to(self.device)
                (image_grids if kind == 'image' else video_grids).append(grid)
                cache = '_' + kind + '_features'
                if cache not in sample:
                    getter = body.get_image_features if kind == 'image' else body.get_video_features
                    with torch.no_grad():
                        output = getter(sample[key].to(self.device, body.dtype), grid, return_dict=True)
                    sample[cache] = torch.cat(output.pooler_output, dim=0).detach()
                value = sample[cache].to(embeds.dtype)
                positions = ids[index] == token
                if int(positions.sum()) != value.shape[0]:
                    raise ValueError('Visual feature/placeholder count mismatch')
                embeds[index, positions] = value
            if 'input_features' in sample:
                value = self._audio(sample).to(embeds.dtype)
                positions = ids[index] == self.audio_token_id
                if int(positions.sum()) != value.shape[0]:
                    raise ValueError('Audio feature/placeholder count mismatch')
                embeds[index, positions] = value
        positions, _ = body.get_rope_index(ids,
            image_grid_thw=torch.cat(image_grids) if image_grids else None,
            video_grid_thw=torch.cat(video_grids) if video_grids else None,
            attention_mask=attention)
        output = self.model(inputs_embeds=embeds, attention_mask=attention,
            position_ids=positions, use_cache=False, output_hidden_states=False, return_dict=True)
        # Every DDP replay touches the connector, including text-only steps.
        # This zero dependency avoids unused-parameter divergence across ranks.
        hidden = output.last_hidden_state + self.audio_projector.weight[0, 0] * 0.0
        mask = attention.unsqueeze(-1)
        pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        return torch.nn.functional.normalize(pooled, dim=1)

    def save_connector(self, path):
        from safetensors.torch import save_file
        path = Path(path)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.audio_projector.state_dict().items()},
                  str(path / 'audio_projector.safetensors'))
        (path / 'hybrid_config.json').write_text(json.dumps({
            'model_type': 'qwen35_audio', 'language_model': self.model_path,
            'audio_model': self.audio_path, 'audio_output_dim': self.audio_tower.config.output_dim,
            'hidden_size': self.audio_projector.out_features, 'audio_token_id': self.audio_token_id,
            'pooling': 'mean', 'normalize': True,
        }, indent=2) + '\n')

    def load_connector(self, path):
        from safetensors.torch import load_file
        cfg = json.loads((Path(path) / 'hybrid_config.json').read_text())
        if (cfg['hidden_size'], cfg['audio_output_dim'], cfg['audio_token_id']) != (self.audio_projector.out_features, self.audio_projector.in_features, self.audio_token_id):
            raise ValueError('Incompatible hybrid projector configuration')
        self.audio_projector.load_state_dict(load_file(str(Path(path) / 'audio_projector.safetensors')), strict=True)


class HybridEncoder(nn.Module):
    """Public training and evaluation adapter for the Qwen3.5 audio experiment."""

    def __init__(self, args, device, training=False):
        super().__init__()
        saved = json.loads((args.adapter / 'hybrid_config.json').read_text()) if args.adapter else {}
        base = args.base or saved.get('language_model') or 'Qwen/Qwen3.5-9B'
        audio = args.audio_base or saved.get('audio_model')
        if not audio:
            raise ValueError('Supply --audio-base pointing to the Qwen2.5-Omni-7B files')
        self.max_length = getattr(args, 'max_length', None) or 4096
        self.processor = HybridProcessor(base, audio)
        self.encoder = HybridEmbedder(base, audio, self.processor.audio_token_id)
        if args.adapter:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            from safetensors.torch import load_file
            weights = load_file(str(args.adapter / 'adapter_model.safetensors'))
            if weights.keys() != get_peft_model_state_dict(self.encoder.model).keys():
                raise ValueError('Checkpoint and model have different language LoRA targets')
            set_peft_model_state_dict(self.encoder.model, weights)
            self.encoder.load_connector(args.adapter)
        if training:
            self.encoder.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            self.requires_grad_(False)
        self.to(device).train(training)

    def forward(self, items):
        samples = []
        for item in items:
            frames = item.get('video')
            video = None
            if frames:
                if isinstance(frames, (str, Path)):
                    frames = _decode_video(str(frames), 8)
                video = [open_image(frames[i]) for i in _sample_indices(len(frames), 8)]
            images = [open_image(im) for im in item.get('images', [])]
            audio = open_audio(item['audio']) if item.get('audio') else None
            if audio is not None:
                limit = 163840 if self.training else 240000
                if len(audio) > limit:
                    start = int(torch.randint(len(audio) - limit + 1, ())) if self.training else 0
                    audio = audio[start:start + limit]
            samples.append(self.processor.sample(item.get('text'), images, video, audio, self.max_length))
        ids = pad_sequence([s['input_ids'][0] for s in samples], batch_first=True,
                           padding_value=self.processor.tokenizer.pad_token_id)
        masks = pad_sequence([s['attention_mask'][0] for s in samples], batch_first=True)
        return self.encoder(_hybrid_samples=samples, input_ids=ids, attention_mask=masks)

    def save_adapter(self, path):
        self.encoder.model.save_pretrained(path, save_embedding_layers=False)
        self.encoder.save_connector(path)
