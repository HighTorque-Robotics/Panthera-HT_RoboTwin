"""Evaluate FastWAM on the historical fixed Panthera scene manifest."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROBOTWIN = HERE.parents[1]
PROJECT = ROBOTWIN.parent
CONDA = Path('/data/panghaoyun/miniconda')
FLUX = PROJECT.parent / 'FluxVLA'
DEFAULT_SCENES = PROJECT / 'work/openpi_rollout/20261030_benchmark30_15000_25000_35000/scenes.json'

spec = importlib.util.spec_from_file_location('rollout_helpers', HERE.parent / 'openpi_panthera/evaluate_checkpoints.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT / 'checkpoints/fastwam_panthera_step_020000')
    parser.add_argument('--scene-manifest', type=Path, default=DEFAULT_SCENES)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--gpu', default='GPU-4aaecd76-ce70-c3b6-61b2-2e39061c831a')
    parser.add_argument('--sim-gpu', default='GPU-bde2a800-d259-d9be-1065-ea76958c0606')
    parser.add_argument('--port', type=int, default=18825)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    source = json.loads(args.scene_manifest.read_text())
    if not 0 < args.episodes <= len(source['scenes']):
        parser.error('episodes exceeds the historical scene manifest')
    if source['protocol']['task_config'] != 'move_pillbottle_pad_panthera_single_dr_eval':
        parser.error('Unexpected historical task configuration')
    for gpu in (args.gpu, args.sim_gpu):
        used = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
        if used:
            raise RuntimeError(f'Selected GPU {gpu} already has compute processes: {used}')
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1', args.port)) == 0:
            raise RuntimeError(f'Port {args.port} is in use')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source['scenes'] = source['scenes'][:args.episodes]
    source['protocol']['requested'] = args.episodes
    helpers.save_json(output / 'scenes.json', source)
    run = output / '20000'
    run.mkdir()
    files = list(HERE.glob('*.py')) + [HERE / 'deploy_policy.yml', HERE / 'historical_task_manifest.json',
        ROBOTWIN / 'script/eval_policy.py', ROBOTWIN / 'script/benchmark_scenes.py',
        ROBOTWIN / 'envs/_base_task.py', ROBOTWIN / 'envs/camera/camera.py',
        ROBOTWIN / 'envs/robot/trajectory.py', ROBOTWIN / 'script/validation/physics_monitor.py',
        ROBOTWIN / 'script/validation/rules/move_pillbottle_pad.py',
        ROBOTWIN / 'task_config/move_pillbottle_pad_panthera_single_dr_eval.yml',
        checkpoint / 'config.yaml', checkpoint / 'dataset_stats.json',
        checkpoint / 'checkpoints/weights/step_020000.pt', args.scene_manifest.resolve()]
    summary = dict(status='preflight', backend='fluxvla_fastwam', checkpoint=str(checkpoint),
                   step=20000, episodes_per_checkpoint=args.episodes, seed=0, inference_seed=0,
                   action_steps=10, action_horizon=32, rtc_prefix_len=0, num_inference_steps=10,
                   paired_scenes=True, scene_manifest_source=str(args.scene_manifest.resolve()),
                   historical_task=json.loads((HERE / 'historical_task_manifest.json').read_text()),
                   results=[], source_hashes={str(p): hash_file(p) for p in files})
    save = lambda: helpers.save_json(output / 'summary.json', summary)
    save()
    policy_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', JAX_PLATFORMS='cpu',
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    policy_env['PYTHONPATH'] = str(FLUX) + ':' + str(PROJECT.parent / 'openpi/packages/openpi-client/src')
    sim_env = dict(policy_env, CUDA_VISIBLE_DEVICES=args.sim_gpu,
                   ROBOTWIN_RENDER_DEVICE='cuda:0', ROBOTWIN_COLOR_READBACK='cpu')
    server_cmd = [str(CONDA / 'envs/fluxvla/bin/python'), '-u', str(HERE / 'serve.py'),
                  '--checkpoint', str(checkpoint), '--scenes', str(output / 'scenes.json'), '--port', str(args.port)]
    sim_cmd = ['bash', '-c', 'source "$1/etc/profile.d/conda.sh"\nconda activate "$2"\nexec python -u "${@:3}"',
        'fastwam-rollout', str(CONDA), str(CONDA / 'envs/RoboTwin'), str(HERE / 'eval_historical.py'),
        '--config', str(HERE / 'deploy_policy.yml'), '--overrides', '--output_dir', str(run),
        '--checkpoint_dir', str(checkpoint), '--ckpt_setting', 'fastwam_panthera_20000',
        '--port', str(args.port), '--test_num', str(args.episodes), '--seed', '0',
        '--inference_seed', '0', '--action_steps', '10', '--rtc_prefix_len', '0',
        '--scene_manifest_input', str(output / 'scenes.json')]
    helpers.save_json(run / 'launch.json', dict(server=server_cmd, simulation=sim_cmd,
        gpu=args.gpu, simulation_gpu=args.sim_gpu, render_device='cuda:0', color_readback='cpu'))
    server = simulation = None
    started = time.monotonic()
    try:
        with (run / 'server.log').open('w') as slog, (run / 'eval.log').open('w') as elog:
            summary.update(status='running', phase='model_loading')
            save()
            server = subprocess.Popen(server_cmd, cwd=PROJECT, env=policy_env, stdout=slog,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            helpers.wait_ready(server, args.port, 600)
            summary['phase'] = 'inference_validation'
            save()
            # This checks the actual websocket policy and full model before a
            # closed-loop run; it does not choose model settings by success.
            check_cmd = [str(CONDA / 'envs/fluxvla/bin/python'), str(HERE / 'check_inference.py'),
                         '--port', str(args.port), '--output', str(output / 'inference_check.json')]
            subprocess.run(check_cmd, cwd=PROJECT, env=policy_env, check=True, stdout=slog, stderr=subprocess.STDOUT)
            summary['phase'] = 'simulation'
            save()
            simulation = subprocess.Popen(sim_cmd, cwd=ROBOTWIN, env=sim_env, stdout=elog,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 14400
            last_progress = 0
            while simulation.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy server exited: {server.returncode}')
                if time.monotonic() > deadline:
                    raise TimeoutError('Evaluation exceeded four hours')
                if (run / 'results.json').exists():
                    progress = json.loads((run / 'results.json').read_text())
                    if progress['completed'] != last_progress:
                        last_progress = progress['completed']
                        summary['progress'] = {k: v for k, v in progress.items() if k != 'episodes'}
                        save()
                        print(json.dumps(summary['progress']), flush=True)
                time.sleep(2)
        if simulation.returncode:
            raise RuntimeError(f'Simulation exited with code {simulation.returncode}; see {run}/eval.log')
        result = json.loads((run / 'results.json').read_text())
        if result['completed'] != result['requested'] or result['requested'] != args.episodes:
            raise RuntimeError('Evaluation did not complete all requested scenes')
        summary.update(status='complete', phase='complete', elapsed_s=time.monotonic() - started,
                       results=[dict(step=20000, output=str(run), **result)])
    except BaseException as exc:
        summary.update(status='failed', error=repr(exc), elapsed_s=time.monotonic() - started)
        raise
    finally:
        helpers.stop(simulation)
        helpers.stop(server)
        save()
    print(json.dumps(dict(status=summary['status'], output=str(output)), indent=2), flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, helpers.interrupt_batch)
    main()
