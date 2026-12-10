"""Collect disjoint episode ranges on separate GPUs, then merge validated outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import signal
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(opts):
    from script.collect_data import prepare_task_and_args, run
    task, args = prepare_task_and_args(opts.task, opts.config)
    args.update(episode_start=opts.start, episode_num=opts.end,
                seed_start=opts.rank, seed_stride=opts.workers,
                defer_instructions=True, data_root=str(Path(opts.output).resolve()),
                save_path=str(Path(opts.output).resolve() / opts.task / opts.config))
    run(task, args)


def merge(opts, ranges):
    from collections import Counter
    import h5py
    from script.collect_data import (_sha256_file, _write_json_atomic,
                                     update_episode_manifest, load_collection_config)
    task_cfg = load_collection_config(opts.task, opts.config)
    expected_dim = 7 if task_cfg.get('arm_mode') == 'single' else 14
    dest = Path(opts.output).resolve() / opts.task / opts.config
    dest.mkdir(parents=True, exist_ok=True)
    merged, scenes, seeds = None, {}, []
    for rank, (start, end) in enumerate(ranges):
        src = Path(opts.output).resolve() / '_workers' / str(rank) / opts.task / opts.config
        manifest = json.loads((src / 'collection_manifest.json').read_text())
        expected = list(range(start, end))
        if manifest['summary']['valid_episode_ids'] != expected:
            raise RuntimeError(f'Worker {rank}: incomplete validated episodes')
        if merged is None:
            merged = dict(manifest, episodes={})
        elif merged['provenance']['fingerprint'] != manifest['provenance']['fingerprint']:
            raise RuntimeError('Worker provenance differs')
        local_scenes = json.loads((src / 'scene_info.json').read_text())
        local_seeds = (src / 'seed.txt').read_text().split()
        if len(local_seeds) != end - start:
            raise RuntimeError('Seed count differs from episode count')
        seeds.extend(local_seeds)
        for idx in expected:
            record = manifest['episodes'][str(idx)]
            if int(local_seeds[idx - start]) != record['seed']:
                raise RuntimeError(f'Seed mismatch: {idx}')
            hdf = src / record['hdf5']['path']
            if _sha256_file(hdf) != record['hdf5']['sha256']:
                raise RuntimeError(f'HDF5 hash mismatch: {idx}')
            with h5py.File(hdf, 'r') as data:
                action_dim = data['joint_action/vector'].shape[-1]
                if data.attrs['collection_episode'] != idx or action_dim != expected_dim:
                    raise RuntimeError(
                        f'Invalid episode {idx}: action_dim={action_dim}, expected={expected_dim}'
                    )
            for relative in [record['hdf5']['path'], record['dense_trajectory']['path']]:
                target = dest / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(src / relative, target)
                elif _sha256_file(target) != _sha256_file(src / relative):
                    raise RuntimeError(f'Conflicting output: {target}')
            for video in (src / 'video').glob(f'episode{idx}*.mp4'):
                # Match the exact episode, not episode1 against episode10.
                if video.stem.split('_')[0] != f'episode{idx}':
                    continue
                target = dest / 'video' / video.name
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    os.link(video, target)
            scenes[f'episode_{idx}'] = local_scenes[f'episode_{idx}']
            merged['episodes'][str(idx)] = record
    if len(set(seeds)) != len(seeds):
        raise RuntimeError('Duplicate collection seeds')
    if opts.task == 'pick_fruit_color_plate' and opts.episodes % 21 == 0:
        counts = Counter((v['info']['{A}'], v['info']['{color}']) for v in scenes.values())
        if len(counts) != 21 or set(counts.values()) != {opts.episodes // 21}:
            raise RuntimeError(f'Unbalanced fruit/color targets: {counts}')
    (dest / 'seed.txt').write_text(' '.join(seeds) + '\n')
    _write_json_atomic(dest / 'scene_info.json', scenes)
    update_episode_manifest(dest / 'collection_manifest.json', merged, 0,
                            **merged['episodes']['0'])
    language_num = task_cfg['language_num']
    subprocess.run([sys.executable, 'utils/generate_episode_instructions.py',
                    opts.task, opts.config, str(language_num), '--data-root', str(Path(opts.output).resolve())],
                   cwd=ROOT / 'description', check=True)
    print(f'COMPLETE: {len(seeds)} validated episodes -> {dest}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('config')
    p.add_argument('--episodes', type=int, default=210)
    p.add_argument('--gpus', nargs='+', type=int, default=[0])
    p.add_argument('--output', default='data')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--start', type=int)
    p.add_argument('--end', type=int)
    p.add_argument('--rank', type=int)
    p.add_argument('--workers', type=int)
    opts = p.parse_args()
    os.chdir(ROOT)
    if opts.worker:
        worker(opts)
        return
    if opts.episodes < len(opts.gpus) or len(set(opts.gpus)) != len(opts.gpus):
        p.error('Need unique GPUs and at least one episode per GPU')
    output = Path(opts.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    job = dict(task=opts.task, config=opts.config, episodes=opts.episodes, gpus=opts.gpus)
    job_path = output / "parallel_job.json"
    if job_path.exists() and json.loads(job_path.read_text()) != job:
        raise RuntimeError("Output contains a different job; use a new --output directory")
    job_path.write_text(json.dumps(job, indent=2))
    processes, ranges = [], []
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    start = 0
    try:
        for rank, gpu in enumerate(opts.gpus):
            count = opts.episodes // len(opts.gpus) + (rank < opts.episodes % len(opts.gpus))
            end = start + count
            ranges.append((start, end))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ROBOTWIN_RENDER_DEVICE='cuda:0',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            log = open(output / f'worker{rank}.log', 'a')
            command = [sys.executable, '-u', str(Path(__file__).resolve()), opts.task, opts.config,
                       '--worker', '--start', str(start), '--end', str(end), '--rank', str(rank),
                       '--workers', str(len(opts.gpus)), '--output', str(output / '_workers' / str(rank))]
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            processes.append(proc)
            print(f'GPU {gpu}: episodes [{start}, {end}), pid={proc.pid}', flush=True)
            start = end
        while any(proc.poll() is None for proc in processes):
            codes = [proc.poll() for proc in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"Worker exit codes: {codes}; inspect worker logs")
            time.sleep(2)
        if any(proc.returncode for proc in processes):
            raise RuntimeError("Collection worker failed; inspect worker logs")
        merge(opts, ranges)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()


if __name__ == '__main__':
    main()
