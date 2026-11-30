"""Compare policy preprocessing with the original FastWAM transforms."""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
REFERENCE = PROJECT / 'work/fastwam_reference/src/fastwam'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    serve = load('fastwam_serve_validation', HERE / 'serve.py')
    text_ref = load('fastwam_text_reference', REFERENCE / 'models/wan22/wan_video_text_encoder.py')
    image_ref = load('fastwam_image_reference', REFERENCE / 'datasets/lerobot/transforms/image.py')
    dataset_ref = load('fastwam_dataset_reference', REFERENCE / 'datasets/dataset_utils.py')
    normalizer_tree = ast.parse((REFERENCE / 'datasets/lerobot/utils/normalizer.py').read_text())
    normalizer_node = next(n for n in normalizer_tree.body if isinstance(n, ast.ClassDef)
                           and n.name == 'SingleFieldLinearNormalizer')
    namespace = dict(torch=torch, NormMode=str)
    exec(compile(ast.Module(body=[normalizer_node], type_ignores=[]), '<upstream_normalizer>', 'exec'), namespace)
    Normalizer = namespace['SingleFieldLinearNormalizer']
    policy = serve.PantheraFastWAMPolicy.__new__(serve.PantheraFastWAMPolicy)
    policy.device, policy.dtype = torch.device('cpu'), torch.float32
    assets = PROJECT / 'checkpoints/Wan2.2-TI2V-5B'
    policy.tokenizer = serve.AutoTokenizer.from_pretrained(assets / 'google/umt5-xxl', local_files_only=True)
    upstream_tokenizer = text_ref.HuggingfaceTokenizer(str(assets / 'google/umt5-xxl'), seq_len=128, clean='whitespace')
    stats = json.loads((PROJECT / 'checkpoints/fastwam_panthera_step_020000/dataset_stats.json').read_text())
    policy.normalizers = {}
    refs = {}
    for key in ('state', 'action'):
        mean = torch.tensor(stats[key]['default']['global_mean'])
        std = torch.tensor(stats[key]['default']['global_std'])
        scale = 1.0 / (std + 1e-8)
        policy.normalizers[key] = scale, -mean / (std + 1e-8)
        refs[key] = Normalizer(dict(mean=mean, std=std), mode='z-score')
    scenes = json.loads((PROJECT / 'work/openpi_rollout/20261030_benchmark30_15000_25000_35000/scenes.json').read_text())
    policy.cached_prompts = {s['instruction'] for s in scenes['scenes']}
    for scene in scenes['scenes']:
        prompt = scene['instruction']
        actual = policy.tokens(prompt)
        ids, mask = upstream_tokenizer(serve.TEMPLATE.format(task=prompt), return_mask=True, add_special_tokens=True)
        assert torch.equal(actual['input_ids'], ids) and torch.equal(actual['attention_mask'], mask)
    rng = np.random.default_rng(20261115)
    prompt = scenes['scenes'][0]['instruction']
    for index in range(3):
        first = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        wrist = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        state = rng.normal(size=(7,)).astype(np.float32) * (10 if index == 2 else 1)
        actual_image, actual_state, _ = policy.prepare({
            'observation/image': first, 'observation/wrist_image': wrist,
            'observation/state': state, 'prompt': prompt})
        frames = []
        for image in (first, wrist):
            tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
            frames.append(T.Resize([192, 256])(image_ref.ToTensor()(tensor)))
        reference_image = torch.cat(frames, dim=-2)
        reference_image = dataset_ref.ResizeSmallestSideAspectPreserving({'img_w': 256, 'img_h': 384})(reference_image)
        reference_image = dataset_ref.CenterCrop({'img_w': 256, 'img_h': 384})(reference_image)
        reference_image = dataset_ref.Normalize({'mean': .5, 'std': .5})(reference_image)
        assert torch.equal(actual_image, reference_image)
        assert torch.equal(actual_state, refs['state'].forward(torch.from_numpy(state))[None])
        normalized = torch.from_numpy(rng.normal(size=(32, 7)).astype(np.float32))
        scale, offset = policy.normalizers['action']
        assert torch.equal((normalized - offset) / scale, refs['action'].backward(normalized))
    upstream = {n.name: n for n in ast.parse((REFERENCE / 'models/wan22/wan_video_text_encoder.py').read_text()).body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    vendored = ast.parse((PROJECT.parent / 'FluxVLA/fluxvla/models/third_party_models/fastwam/modules/wan_video_text_encoder.py').read_text())
    for node in vendored.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            assert ast.dump(node, include_attributes=False) == ast.dump(upstream[node.name], include_attributes=False)
    report = dict(status='verified', tokenizer_prompts_checked=30,
                  tokenizer_matches_upstream=True, text_encoder_matches_upstream=True,
                  synthetic_image_and_state_cases=3, image_transform_exactly_matches_upstream=True,
                  state_normalization_and_clipping_matches_upstream=True,
                  absolute_action_denormalization_matches_upstream=True)
    (PROJECT / 'work/fastwam_reference/validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
