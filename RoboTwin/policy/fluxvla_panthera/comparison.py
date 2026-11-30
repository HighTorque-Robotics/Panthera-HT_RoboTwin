"""Private worker for the archived step-2000 cross-framework comparison.

The native service passes a local socketpair to the original model interpreter.
There is no network listener. Normal RoboTwin deployments use deploy_policy.
"""
import argparse
import atexit
import io
import json
import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path
import time

import numpy as np


def encode(**values):
    buf = io.BytesIO()
    np.savez(buf, **values)
    return buf.getvalue()


class ComparisonClient:
    def __init__(self, fd, timeout_s=300):
        self.pipe = Connection(os.dup(fd))
        self.pipe.send_bytes(b'metadata')
        if not self.pipe.poll(timeout_s):
            raise TimeoutError('Comparison model did not become ready')
        self.metadata = json.loads(self.pipe.recv_bytes())

    def infer(self, image, wrist_image, state, prompt, rng_seed, noise=None):
        fields = dict(image=image, wrist_image=wrist_image, state=state,
                      prompt=prompt, rng_seed=rng_seed)
        if noise is not None:
            fields['noise'] = noise
        self.pipe.send_bytes(encode(**fields))
        if not self.pipe.poll(120):
            raise TimeoutError('Comparison model timed out')
        with np.load(io.BytesIO(self.pipe.recv_bytes()), allow_pickle=False) as result:
            if 'error' in result:
                raise RuntimeError(str(result['error'].item()))
            return dict(actions=result['actions'], backend=self.metadata['backend'],
                        policy_timing={'infer_ms': float(result['infer_ms'])})


class ComparisonPolicy:
    """Native serving adapter for the two original step-2000 model interpreters."""

    def __init__(self, config, checkpoint, device):
        if device != 'cuda:0':
            raise ValueError('The paired step-2000 benchmark requires a single visible GPU')
        parent, child = socket.socketpair()
        self.client = None
        with parent, child:
            command = [config.model_python, '-u', str(Path(__file__).resolve()),
                       '--backend', config.backend, '--checkpoint', str(checkpoint),
                       '--fluxvla-root', config.fluxvla_root, '--fd', str(child.fileno())]
            workdir = (config.fluxvla_root if config.backend == 'fluxvla'
                       else Path(config.model_python).parents[2])
            self.worker = subprocess.Popen(command, cwd=workdir, pass_fds=(child.fileno(),))
            child.close()
            try:
                self.client = ComparisonClient(parent.fileno())
            except BaseException:
                self.worker.terminate()
                self.worker.wait()
                raise
        self.metadata = self.client.metadata
        atexit.register(self.close)

    def predict_action(self, obs, unnorm_key='', *, seed=None, stateless=False):
        if seed is None:
            seed = int(obs['rng_seed'])
        response = self.client.infer(obs['cam_high'], obs['cam_left_wrist'], obs['qpos'],
                                     obs['task_description'], seed, noise=obs.get('noise'))
        return response['actions'], response['policy_timing']['infer_ms'] / 1000

    def close(self):
        if self.client is not None:
            self.client.pipe.close()
        try:
            self.worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()


def load_policy(args):
    import dataclasses
    import importlib.metadata
    import importlib.util
    import sys
    import torch

    torch.set_num_threads(4)
    checkpoint = args.checkpoint.resolve()
    if args.backend == 'fluxvla':
        sys.path.insert(0, str(args.fluxvla_root))
        spec = importlib.util.spec_from_file_location(
            'fluxvla_panthera_adapter', args.fluxvla_root / 'tools/infer_openpi_panthera.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        policy = module.PantheraPolicy(checkpoint, device='cuda:0', num_steps=10)
    else:
        from openpi.training.config import get_config
        from openpi.policies.policy_config import create_trained_policy
        cfg = get_config('pi05_panthera_lora')
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(
            cfg.model, pytorch_lora_rank=0, pytorch_compile_mode=None))
        policy = create_trained_policy(
            cfg, checkpoint, pytorch_device='cuda:0', sample_kwargs={'num_steps': 10})
    metadata = dict(backend=args.backend, checkpoint_dir=str(checkpoint),
                    action_horizon=50, action_dim=7, flow_steps=10,
                    noise='numpy.default_rng(seed).standard_normal((1,50,32)).astype(float32)',
                    torch=torch.__version__, numpy=np.__version__,
                    transformers=importlib.metadata.version('transformers'),
                    gpu=torch.cuda.get_device_name(0))
    return policy, metadata

def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['fluxvla', 'openpi_merged'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--fluxvla-root', type=Path, required=True)
    parser.add_argument('--fd', type=int, required=True)
    args = parser.parse_args()
    policy, metadata = load_policy(args)
    with Connection(args.fd) as pipe:
        while True:
            try:
                message = pipe.recv_bytes()
            except EOFError:
                break
            if message == b'metadata':
                pipe.send_bytes(json.dumps(metadata).encode())
                continue
            try:
                with np.load(io.BytesIO(message), allow_pickle=False) as obs:
                    image, wrist, state = (obs[k] for k in ('image', 'wrist_image', 'state'))
                    prompt, seed = str(obs['prompt'].item()), int(obs['rng_seed'].item())
                    noise = (obs['noise'] if 'noise' in obs else np.random.default_rng(seed)
                             .standard_normal((1, 50, 32)).astype(np.float32))
                torch.cuda.synchronize()
                started = time.perf_counter()
                if args.backend == 'fluxvla':
                    result = policy.infer(image, wrist, state, prompt, noise=noise)
                else:
                    result = policy.infer({'observation/image': image, 'observation/wrist_image': wrist,
                                           'observation/state': state, 'prompt': prompt}, noise=noise)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                actions = np.asarray(result['actions'])
                if actions.shape != (50, 7) or not np.isfinite(actions).all():
                    raise ValueError('Invalid predicted actions')
                pipe.send_bytes(encode(actions=actions, infer_ms=1000 * elapsed))
            except Exception as exc:
                pipe.send_bytes(encode(error=f'{type(exc).__name__}: {exc}'))


if __name__ == '__main__':
    main()
