"""Fresh paired OpenPI-merged/FluxVLA inference, without changing existing runs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOTWIN = HERE.parents[1]
PROJECT = ROBOTWIN.parent
BASE = PROJECT.parent
FLUX = BASE / 'FluxVLA'  # original step-2000 adapter and weights
SERVING = BASE / 'Panthera-HT_FluxVLA'
OPENPI = BASE / 'openpi'
CONDA = Path('/data/panghaoyun/miniconda')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpers = load_module('rollout_helpers', HERE.parent / 'openpi_panthera/evaluate_checkpoints.py')
Client = load_module('paired_zmq_client', HERE / 'deploy_policy.py').ZmqClient


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--port', type=int, default=5555)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='preflight', episodes=args.episodes, source_step=2000,
                   comparison='same merged LoRA weights in OpenPI vs FluxVLA',
                   gpu=args.gpu, results={}, offline={})
    save = lambda: helpers.save_json(out / 'summary.json', summary)
    save()
    server = simulation = None
    try:
        source = PROJECT / 'work/openpi_rollout/20261029_benchmark30_2000_vs_15000/scenes.json'
        manifest = json.loads(source.read_text())
        description_count = manifest['protocol']['requested']
        assert 0 < args.episodes <= len(manifest['scenes'])
        manifest['scenes'] = manifest['scenes'][:args.episodes]
        manifest['protocol']['requested'] = args.episodes
        helpers.save_json(out / 'scenes.json', manifest)
        files = [source, ROBOTWIN / 'script/eval_policy.py', ROBOTWIN / 'envs/_base_task.py',
                 ROBOTWIN / 'envs/robot/trajectory.py', FLUX / 'tools/infer_openpi_panthera.py']
        files += list(HERE.glob('*.py'))
        ckpt = FLUX / 'checkpoints/openpi_panthera_2000'
        files += [ckpt / 'model.safetensors', ckpt / 'merged_openpi/model.safetensors',
                  ckpt / 'conversion_manifest.json', ckpt / 'merged_openpi/export_manifest.json']
        summary['source_hashes'] = {str(p): sha256(p) for p in files}
        assert summary['source_hashes'][str(ckpt / 'model.safetensors')] == 'ab8e83ab5bd5935fabb933676c21cbdc476332807a4fc5539da21fea0a5402c3'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, JAX_PLATFORMS='cpu',
                   XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                   HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (
            str(SERVING), str(HERE.parent), str(OPENPI / 'packages/openpi-client/src'),
            env.get('PYTHONPATH'))))
        for backend in ('openpi_merged', 'fluxvla'):
            used = subprocess.check_output(['nvidia-smi', '-i', args.gpu,
                    '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            if used:
                raise RuntimeError(f'Selected GPU has another compute process: {used}')
            with socket.socket() as probe:
                if probe.connect_ex(('127.0.0.1', args.port)) == 0:
                    raise RuntimeError(f'Port {args.port} is already occupied')
            run = out / backend
            run.mkdir()
            checkpoint = ckpt if backend == 'fluxvla' else ckpt / 'merged_openpi'
            python = (CONDA / 'envs/fluxvla/bin/python' if backend == 'fluxvla'
                      else OPENPI / '.venv/bin/python')
            cmd = [str(CONDA / 'envs/fluxvla/bin/python'), '-u', '-m',
                   'fluxvla.engines.runners.serving.serve', '--config',
                   str(HERE / 'comparison_config.py'), '--ckpt-path', str(checkpoint),
                   '--host', '127.0.0.1', '--port', str(args.port), '--cfg-options',
                   f'inference.backend={backend}', f'inference.model_python={python}',
                   f'inference.fluxvla_root={FLUX}']
            sim = ['bash', '-c', 'source "$1/etc/profile.d/conda.sh"\nconda activate "$2"\nexec python -u "${@:3}"',
                   'paired-framework', str(CONDA), str(CONDA / 'envs/RoboTwin'),
                   str(HERE / 'eval_paired.py'), '--config', str(HERE / 'deploy_policy.yml'),
                   '--overrides', '--output_dir', str(run), '--checkpoint_dir', str(checkpoint),
                   '--ckpt_setting', backend + '_2000', '--port', str(args.port),
                   '--test_num', str(args.episodes), '--seed', '0', '--inference_seed', '0',
                   '--action_steps', '10', '--description_count', str(description_count),
                   '--scene_manifest_input', str(out / 'scenes.json')]
            helpers.save_json(run / 'launch.json', dict(server=cmd, simulation=sim, gpu=args.gpu))
            summary.update(status='running', current_backend=backend, phase='model_loading')
            save()
            try:
                with (run / 'server.log').open('w') as slog, (run / 'eval.log').open('w') as elog:
                    server = subprocess.Popen(cmd, cwd=SERVING,
                                              env=env, stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
                    client = Client(port=args.port, ready_timeout_s=300)
                    helpers.save_json(run / 'metadata.json', client.metadata)
                    timings = []
                    for i in range(3):
                        with np.load(FLUX / f'work_dirs/openpi_panthera_2000/sample_{i}.npz', allow_pickle=False) as d:
                            raw = {k: d[k] for k in ('image', 'wrist_image', 'state')}
                            raw.update(prompt=str(d['prompt'].item()), rng_seed=2000+i, noise=d['noise'])
                        for repeat in range(6):
                            response = client.infer(**raw)
                            actions = np.asarray(response['actions'])
                            assert actions.shape == (50, 7) and np.isfinite(actions).all()
                            if repeat:
                                timings.append(response['policy_timing']['infer_ms'])
                            if repeat == 0:
                                np.savez(run / f'fixed_input_{i}.npz', actions=actions)
                    summary['offline'][backend] = dict(mean_ms=float(np.mean(timings)),
                        median_ms=float(np.median(timings)), p95_ms=float(np.quantile(timings, .95)),
                        calls=len(timings), excludes_first_call_per_sample=True)
                    summary['phase'] = 'simulation'
                    save()
                    simulation = subprocess.Popen(sim, cwd=ROBOTWIN, env=env,
                        stdout=elog, stderr=subprocess.STDOUT, start_new_session=True)
                    deadline = time.monotonic() + 2400
                    while simulation.poll() is None:
                        if server.poll() is not None:
                            raise RuntimeError(f'{backend} server exited')
                        if time.monotonic() > deadline:
                            raise TimeoutError(f'{backend} simulation timeout')
                        time.sleep(2)
                    if simulation.returncode:
                        raise RuntimeError(f'{backend} simulation exited {simulation.returncode}; see {run}/eval.log')
                result = json.loads((run / 'results.json').read_text())
                assert result['completed'] == result['requested'] == args.episodes
                assert (run / '_result.txt').is_file()
                for ep, expected in zip(result['episodes'], manifest['scenes']):
                    assert ep['seed'] == expected['seed'] and ep['instruction'] == expected['instruction']
                    calls = [json.loads(x) for x in (run / f"episode{ep['episode']}_actions.jsonl").read_text().splitlines()]
                    assert len(calls) == ep['inference_calls']
                    assert all(np.isfinite(c['actions']).all() for c in calls)
                summary['results'][backend] = result
                save()
            finally:
                helpers.stop(simulation)
                helpers.stop(server)
                simulation = server = None
                time.sleep(3)
        comparisons = []
        for i in range(3):
            a = np.load(out / f'openpi_merged/fixed_input_{i}.npz')['actions']
            b = np.load(out / f'fluxvla/fixed_input_{i}.npz')['actions']
            diff = np.abs(a - b)
            comparisons.append(dict(sample=i, max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                                    per_dimension_max_abs=diff.max(axis=0).tolist()))
        summary.update(status='complete', phase='complete', fixed_input_comparison=comparisons)
    except BaseException as exc:
        summary.update(status='failed', error=repr(exc))
        raise
    finally:
        helpers.stop(simulation)
        helpers.stop(server)
        save()
    print(json.dumps(dict(status=summary['status'], output=str(out)), indent=2), flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, helpers.interrupt_batch)
    main()
