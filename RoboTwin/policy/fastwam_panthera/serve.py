"""Serve the merged Panthera FastWAM head using FluxVLA model execution."""
import argparse
import gc
import html
import json
import logging
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torchvision.transforms.functional as TVF
from accelerate import init_empty_weights
from transformers import AutoTokenizer
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
FLUX = PROJECT.parent / 'FluxVLA'
sys.path.insert(0, str(FLUX))
sys.path.insert(0, str(PROJECT.parent / 'openpi/src'))
sys.path.insert(0, str(PROJECT.parent / 'openpi/packages/openpi-client/src'))
sys.path.insert(0, str(FLUX / 'work_dirs/panthera_bridge_deps'))

from fluxvla.models.vlas.fastwam_vla import FastWAMVLA
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"


def clean_text(text):
    return re.sub(r'\s+', ' ', html.unescape(html.unescape(str(text)))).strip()


class PantheraFastWAMPolicy:
    def __init__(self, checkpoint, assets, scenes, device='cuda:0'):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        cfg = yaml.safe_load((checkpoint / 'config.yaml').read_text())['model']
        self.stats = json.loads((checkpoint / 'dataset_stats.json').read_text())
        self.normalizers = {}
        for key in ('state', 'action'):
            stats = self.stats[key]['default']
            mean = torch.tensor(stats['global_mean'], dtype=torch.float32)
            std = torch.tensor(stats['global_std'], dtype=torch.float32)
            scale = 1.0 / (std + 1e-8)
            self.normalizers[key] = (scale, -mean / (std + 1e-8))
        self.tokenizer = AutoTokenizer.from_pretrained(assets / 'google/umt5-xxl', local_files_only=True)
        print('Building FluxVLA FastWAM architecture', flush=True)
        with init_empty_weights():
            self.model = FastWAMVLA(
                proprio_dim=7, action_horizon=32, num_views=2, num_inference_steps=10,
                action_norm_type='mean_std', device='meta', torch_dtype=self.dtype,
                vla_head=dict(type='FastWAMHead', video_dit_config=cfg['video_dit_config'],
                              action_dit_config=cfg['action_dit_config'],
                              video_scheduler=cfg['video_scheduler'], action_scheduler=cfg['action_scheduler']),
            )
        weights = torch.load(checkpoint / 'checkpoints/weights/step_020000.pt',
                             map_location='cpu', weights_only=True, mmap=True)
        self.model.vla_head.mot.load_state_dict(weights['mot'], strict=True, assign=True)
        self.model.vla_head.proprio_encoder.load_state_dict(weights['proprio_encoder'], strict=True, assign=True)
        vae = torch.load(assets / 'Wan2.2_VAE.pth', map_location='cpu', weights_only=True, mmap=True)
        self.model.vlm_backbone.vae.model.load_state_dict(vae, strict=True, assign=True)
        text = torch.load(assets / 'models_t5_umt5-xxl-enc-bf16.pth',
                          map_location='cpu', weights_only=True, mmap=True)
        self.model.vlm_backbone.text_encoder.load_state_dict(text, strict=True, assign=True)
        self.model.eval().requires_grad_(False)
        # Keep the text encoder separate after caching language embeddings so
        # rollout memory is used by the video/action experts and observation VAE.
        backbone = self.model.vlm_backbone
        backbone.vae.to(device=self.device, dtype=self.dtype)
        backbone._device = self.device
        self.model.vla_head.to(device=self.device, dtype=self.dtype)
        self.model.vla_head.device = self.device
        backbone.text_encoder.to(device=self.device, dtype=self.dtype)
        prompts = sorted({s['instruction'] for s in json.loads(scenes.read_text())['scenes']})
        print(f'Precomputing {len(prompts)} language contexts', flush=True)
        with torch.inference_mode():
            for prompt in prompts:
                encoded = self.tokens(prompt)
                backbone.encode_prompt_cached(encoded['input_ids'], encoded['attention_mask'])
        self.cached_prompts = set(prompts)
        backbone.text_encoder.to('cpu')
        del weights, vae, text
        gc.collect()
        torch.cuda.empty_cache()
        print('All model components loaded strictly; language contexts cached', flush=True)

    def tokens(self, prompt):
        text = clean_text(TEMPLATE.format(task=str(prompt)))
        encoded = self.tokenizer(text, padding='max_length', truncation=True,
                                 max_length=128, add_special_tokens=True, return_tensors='pt')
        return {key: value.to(self.device) for key, value in encoded.items()}

    def prepare(self, observation):
        views = []
        for key in ('observation/image', 'observation/wrist_image'):
            image = np.asarray(observation[key])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f'Invalid RGB image {key}: {image.shape} {image.dtype}')
            tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)
            views.append(TVF.resize(tensor, [192, 256], interpolation=TVF.InterpolationMode.BILINEAR,
                                    antialias=True))
        image = torch.cat(views, dim=-2)
        # Training also applies a bicubic resize and center crop at the final
        # stitched size, which is already 384x256 for this two-camera export.
        image = TVF.resize(image, [384, 256], interpolation=TVF.InterpolationMode.BICUBIC, antialias=True)
        image = TVF.center_crop(image, [384, 256])
        image = image.sub(0.5).div(0.5).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        state = torch.as_tensor(np.asarray(observation['observation/state']).copy(), dtype=torch.float32)
        if state.shape != (7,) or not torch.isfinite(state).all():
            raise ValueError('Expected finite 7-D state')
        scale, offset = self.normalizers['state']
        state = (state * scale + offset).clamp(-5, 5)[None].to(device=self.device, dtype=self.dtype)
        encoded = self.tokens(observation['prompt'])
        if observation['prompt'] not in self.cached_prompts:
            encoder = self.model.vlm_backbone.text_encoder
            encoder.to(device=self.device, dtype=self.dtype)
            self.model.vlm_backbone.encode_prompt_cached(encoded['input_ids'], encoded['attention_mask'])
            encoder.to('cpu')
            self.cached_prompts.add(observation['prompt'])
            torch.cuda.empty_cache()
        return image, state, encoded

    @torch.inference_mode()
    def infer(self, observation):
        if int(observation.get('rtc_prefix_len', 0)):
            raise ValueError('FastWAM does not use RTC')
        started = time.monotonic()
        image, state, encoded = self.prepare(observation)
        normalized = self.model.predict_action(
            input_image=image, proprio=state, lang_tokens=encoded['input_ids'],
            lang_masks=encoded['attention_mask'], action_horizon=32,
            num_inference_steps=10, seed=int(observation['rng_seed']), rand_device='cpu',
        ).float().cpu()[0]
        scale, offset = self.normalizers['action']
        actions = ((normalized - offset) / scale).numpy()
        if actions.shape != (32, 7) or not np.isfinite(actions).all():
            raise RuntimeError('Nonfinite or malformed FastWAM actions')
        return dict(actions=actions, policy_timing=dict(infer_ms=(time.monotonic() - started) * 1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--assets', type=Path, default=PROJECT / 'checkpoints/Wan2.2-TI2V-5B')
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18825)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(4)
    policy = PantheraFastWAMPolicy(args.checkpoint.resolve(), args.assets.resolve(), args.scenes, args.device)
    metadata = dict(checkpoint_dir=str(args.checkpoint.resolve()), backend='fluxvla_fastwam',
                    action_horizon=32, action_dim=7, seeded_inference=True, num_steps=10, rtc_max_prefix=0,
                    noise_generator='torch.randn_float32_cpu_then_bf16_native_fastwam',
                    normalization='global_z_score_clamp_state_5', state_dim=7,
                    views=['cam_high', 'cam_wrist'], input_height=384, input_width=256)
    WebsocketPolicyServer(policy, '127.0.0.1', args.port, metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, force=True)
    main()
