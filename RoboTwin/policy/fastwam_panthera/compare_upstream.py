"""Compare actual checkpoint outputs with the upstream FastWAM eager runtime."""
import argparse
import importlib.util
import json
import logging
from pathlib import Path
import sys
import types

import numpy as np
import torch
from accelerate import init_empty_weights

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
REFERENCE = PROJECT / 'work/fastwam_reference/src/fastwam'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    serve = load('policy_for_upstream_comparison', HERE / 'serve.py')
    scenes = PROJECT / 'work/openpi_rollout/20261030_benchmark30_15000_25000_35000/scenes.json'
    policy = serve.PantheraFastWAMPolicy(PROJECT / 'checkpoints/fastwam_panthera_step_020000',
                                       PROJECT / 'checkpoints/Wan2.2-TI2V-5B', scenes)
    for name, path in [('fastwam', REFERENCE), ('fastwam.utils', REFERENCE / 'utils'),
                       ('fastwam.models', REFERENCE / 'models'),
                       ('fastwam.models.wan22', REFERENCE / 'models/wan22'),
                       ('fastwam.models.wan22.helpers', REFERENCE / 'models/wan22/helpers')]:
        package(name, path)
    log = types.ModuleType('fastwam.utils.logging_config')
    log.get_logger = logging.getLogger
    sys.modules[log.__name__] = log
    loader = types.ModuleType('fastwam.models.wan22.helpers.loader')
    def unused_loader(*args, **kwargs):
        raise RuntimeError('Reference comparison reuses loaded identical weights')
    loader.load_wan22_ti2v_5b_components = unused_loader
    sys.modules[loader.__name__] = loader
    from fastwam.models.wan22.fastwam import FastWAM
    from fastwam.models.wan22.action_dit import ActionDiT
    from fastwam.models.wan22.wan_video_dit import WanVideoDiT
    from fastwam.models.wan22.wan_video_vae import WanVideoVAE38
    from fastwam.models.wan22.mot import MoT
    from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
    cfg = serve.yaml.safe_load((PROJECT / 'checkpoints/fastwam_panthera_step_020000/config.yaml').read_text())['model']
    with init_empty_weights():
        video = WanVideoDiT(**cfg['video_dit_config'])
        action = ActionDiT(**cfg['action_dit_config'])
        vae = WanVideoVAE38()
    mot = MoT({'video': video, 'action': action}, mot_checkpoint_mixed_attn=False)
    mot.load_state_dict(policy.model.vla_head.mot.state_dict(), strict=True, assign=True)
    vae.load_state_dict(policy.model.vlm_backbone.vae.state_dict(), strict=True, assign=True)
    # Parameter storage is shared with the loaded checkpoint. Only the upstream
    # execution code differs; no second full model allocation is needed.
    mot.to(device=policy.device, dtype=policy.dtype)
    upstream = FastWAM.__new__(FastWAM)
    torch.nn.Module.__init__(upstream)
    upstream.video_expert, upstream.action_expert = video, action
    upstream.mot, upstream.vae = mot, vae
    upstream.proprio_encoder = policy.model.vla_head.proprio_encoder
    upstream.proprio_dim, upstream.text_dim = 7, 4096
    upstream.device, upstream.torch_dtype = policy.device, policy.dtype
    upstream.infer_action_scheduler = WanContinuousFlowMatchScheduler(1000, 1.0)
    upstream.eval().requires_grad_(False)
    comparisons = []
    with torch.inference_mode():
        for i in range(3):
            sample = PROJECT.parent / f'FluxVLA/work_dirs/openpi_panthera_2000/sample_{i}.npz'
            with np.load(sample, allow_pickle=False) as data:
                observation = {'observation/image': data['image'], 'observation/wrist_image': data['wrist_image'],
                               'observation/state': data['state'], 'prompt': str(data['prompt'].item()), 'rng_seed': 100000000 + i}
            image, state, encoded = policy.prepare(observation)
            context, mask = policy.model.vlm_backbone.encode_prompt_cached(encoded['input_ids'], encoded['attention_mask'])
            actual = policy.model.predict_action(input_image=image, proprio=state,
                lang_tokens=encoded['input_ids'], lang_masks=encoded['attention_mask'],
                seed=observation['rng_seed'], rand_device='cpu', num_inference_steps=10).float().cpu()[0]
            expected = upstream.infer_action(prompt=None, input_image=image, action_horizon=32,
                proprio=state, context=context, context_mask=mask, num_inference_steps=10,
                seed=observation['rng_seed'], rand_device='cpu', compile_action_infer=False)['action']
            diff = torch.abs(actual - expected)
            comparisons.append(dict(sample=i, normalized_max_abs=diff.max().item(),
                                    normalized_mean_abs=diff.mean().item(), exactly_equal=torch.equal(actual, expected)))
            print(comparisons[-1], flush=True)
            assert torch.equal(actual, expected), comparisons[-1]
    report = dict(status='verified', reference='yuantianyuan01/FastWAM main eager infer_action',
                  same_checkpoint_tensor_storage=True, samples=comparisons)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
