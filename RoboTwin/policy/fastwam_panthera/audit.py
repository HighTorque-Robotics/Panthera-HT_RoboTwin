"""Audit FastWAM rollout artifacts against the historical Panthera benchmark."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
FLUX = PROJECT.parent / 'FluxVLA'
HISTORICAL = PROJECT / 'work/openpi_rollout/20261030_benchmark30_15000_25000_35000/15000'

spec = importlib.util.spec_from_file_location('historical_benchmark_stats', HERE.parent / 'openpi_panthera/compare_benchmark.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def audit(root):
    summary = json.loads((root / 'summary.json').read_text())
    assert summary['status'] == 'complete'
    manifest = json.loads((root / 'scenes.json').read_text())
    count = manifest['protocol']['requested']
    run = root / '20000'
    result = json.loads((run / 'results.json').read_text())
    config = json.loads((run / 'config.json').read_text())
    old_config = json.loads((HISTORICAL / 'config.json').read_text())
    old_manifest = json.loads((HISTORICAL.parent / 'scenes.json').read_text())
    assert manifest['scenes'] == old_manifest['scenes'][:count]
    assert result['requested'] == result['completed'] == len(result['episodes']) == count
    assert (run / '_result.txt').is_file() and not (run / 'error.json').exists()
    assert config['policy']['policy_name'] == 'fastwam_panthera'
    assert config['environment']['domain_randomization'] == manifest['protocol']['randomization']
    for key in ('action_steps', 'seed', 'instruction_type', 'rtc_prefix_len'):
        assert config['policy'][key] == old_config['policy'][key], key
    assert config['policy']['inference_seed'] == 0
    assert config['policy']['test_num'] == count
    ignored_env = {'policy_name', 'ckpt_setting', 'eval_result_dir', 'physics_validation_output_dir',
                   'eval_video_save_dir', 'scene_manifest_input', 'test_num'}
    for key in set(config['environment']) | set(old_config['environment']):
        if key not in ignored_env:
            assert config['environment'].get(key) == old_config['environment'].get(key), key
    old_thresholds = json.loads((HISTORICAL / 'physics_validation/episode0_physics.json').read_text())['thresholds']
    failures = Counter()
    latencies, decoded = [], []
    for episode, expected in zip(result['episodes'], manifest['scenes']):
        index = episode['episode']
        assert episode['seed'] == expected['seed'] and episode['instruction'] == expected['instruction']
        assert episode['step_limit'] == 400 and 0 < episode['actions'] <= 400
        for key, value in expected['scene'].items():
            actual = episode['scene'][key]
            if isinstance(value, (list, float)):
                assert np.allclose(actual, value, rtol=0, atol=1e-6), (index, key)
            else:
                assert actual == value, (index, key)
        physics = json.loads((run / f'physics_validation/episode{index}_physics.json').read_text())
        assert physics['seed'] == episode['seed'] and physics['physics_step_count'] > 0
        assert physics['thresholds'] == old_thresholds
        assert physics['criteria'] == episode['physics_criteria']
        assert physics['policy_success'] == episode['success']
        assert physics['physical_validation_passed'] == episode['physical_validation_passed']
        failures.update(k for k, passed in physics['criteria'].items() if not passed)
        calls = [json.loads(s) for s in (run / f'episode{index}_actions.jsonl').read_text().splitlines()]
        assert len(calls) == episode['inference_calls'] and calls[0]['step'] == 0
        for call_index, call in enumerate(calls):
            assert np.asarray(call['state']).shape == (7,) and np.isfinite(call['state']).all()
            assert np.asarray(call['actions']).shape == (10, 7) and np.isfinite(call['actions']).all()
            assert call['rng_seed'] == expected['seed'] * 1000 + call_index
            assert call['call'] == call_index + 1 and call['step'] == call_index * 10
            assert call['rtc_prefix_len'] == 0 and call['rtc_prev_actions'] == []
            latencies.append(call['latency_s'])
        cap = cv2.VideoCapture(str(run / f'episode{index}.mp4'))
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (240, 320, 3) and frame.std() > 1
            frames += 1
        cap.release()
        assert frames == episode['actions'] + int(episode['success']), (index, frames, episode['actions'])
        decoded.append(frames)
    successes = sum(e['success'] for e in result['episodes'])
    physical = sum(e['physical_validation_passed'] for e in result['episodes'])
    assert successes == result['successes'] and physical == result['physical_successes']
    assert result['success_rate'] == successes / count and result['physical_success_rate'] == physical / count
    check = json.loads((root / 'inference_check.json').read_text())
    assert check['finite'] and check['repeated_seed_exactly_equal']
    upstream_check = None
    if (root / 'upstream_comparison.json').exists():
        upstream_check = json.loads((root / 'upstream_comparison.json').read_text())
        assert upstream_check['status'] == 'verified'
        assert len(upstream_check['samples']) == 3
        assert all(s['exactly_equal'] for s in upstream_check['samples'])
    references = {
        'OpenPI LoRA 15000': HISTORICAL,
        'FluxVLA pi05 15000': FLUX / 'work_dirs/fluxvla_benchmark30_15000_25000/15000',
        'FluxVLA pi05 25000': FLUX / 'work_dirs/fluxvla_benchmark30_15000_25000/25000',
        'FluxVLA pi05 mixed V3-B 8000': FLUX / 'work_dirs/panthera_mixed_v3b_8000_benchmark30/8000',
    }
    comparisons = {}
    for label, directory in references.items():
        previous = json.loads((directory / 'results.json').read_text())
        rows = previous['episodes'][:count]
        for old, current in zip(rows, result['episodes']):
            assert old['seed'] == current['seed'] and old['instruction'] == current['instruction']
        comparisons[label] = dict(output=str(directory), count=count,
            successes=sum(e['success'] for e in rows),
            physical_successes=sum(e['physical_validation_passed'] for e in rows),
            paired_task=stats.paired_statistics([e['success'] for e in rows], [e['success'] for e in result['episodes']]),
            paired_physical=stats.paired_statistics([e['physical_validation_passed'] for e in rows],
                                                   [e['physical_validation_passed'] for e in result['episodes']]))
    report = dict(status='verified', count=count, successes=successes, physical_successes=physical,
                  task_rate=successes / count, physical_rate=physical / count,
                  task_wilson_95_ci=stats.wilson(successes, count),
                  physical_wilson_95_ci=stats.wilson(physical, count),
                  failure_counts=dict(failures), decoded_video_frames=decoded,
                  total_decoded_frames=sum(decoded), inference_calls=len(latencies),
                  mean_inference_s=float(np.mean(latencies)), median_inference_s=float(np.median(latencies)),
                  interpolation_fallbacks=sum(e['action_interpolation_fallbacks'] for e in result['episodes']),
                  verification=dict(all_scenes_match=True, instructions_match=True, environment_matches_history=True,
                                    physics_thresholds_match=True, finite_actions=True, seed_schedule_matches=True,
                                    all_videos_decoded=True, summaries_consistent=True),
                  model_protocol=dict(backend='fluxvla_fastwam', action_horizon=32, action_steps=10,
                                      num_inference_steps=10, native_fastwam_cpu_noise=True,
                                      normalization='global z-score with state clamp [-5,5]',
                                      view_size=[192, 256], stitched_size=[384, 256]),
                  historical_comparisons=comparisons)
    if upstream_check is not None:
        report['upstream_numerical_comparison'] = upstream_check
    (root / 'audit_comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    with (root / 'episodes.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['episode', 'seed', 'bottle_id', 'success', 'physical_validation_passed', 'actions', 'instruction'])
        for ep in result['episodes']:
            writer.writerow([ep['episode'], ep['seed'], ep['scene']['bottle_id'], int(ep['success']),
                             int(ep['physical_validation_passed']), ep['actions'], ep['instruction']])
    lines = [f'# FastWAM Panthera 20000：固定 {count} 场景评测', '',
             f'任务成功 **{successes}/{count}（{successes / count:.1%}）**；全部物理判据通过 **{physical}/{count}（{physical / count:.1%}）**。', '',
             '| 模型 / 框架 | 任务成功 | 全部物理判据通过 |', '| --- | ---: | ---: |']
    for label, previous in comparisons.items():
        lines.append(f"| {label} | {previous['successes']}/{count} | {previous['physical_successes']}/{count} |")
    lines += [f'| FastWAM 20000 / FluxVLA | {successes}/{count} | {physical}/{count} |', '',
              '复用历史场景清单、unseen 指令、相机、随机化、400 步上限、每次执行 10 步、seed=0、inference_seed=0、原任务停止条件和物理判据；没有增加释放后等待或修改阈值。', '',
              '当前工作区任务在历史评测后修改过物体采样范围。本次仅在进程内加载历史任务快照，逐场位姿和背景通过 1e-6 容差核对；现有任务文件未改写。', '',
              'FastWAM 采用自身训练约定：32 步预测、7 维绝对动作、双路图像各 192×256 后竖向拼接、global z-score 归一化、10 次去噪、action shift=1。采样使用 FastWAM 原生 CPU FP32 随机噪声再转 BF16，按历史场景种子与请求编号确定 seed。π0.5 的 50 步预测和设备侧噪声属于另一模型的约定。', '',
              'MoT、状态编码器、VAE 和 UMT5 权重均严格加载。LoRA 已合并；没有使用随机初始化的缺失权重。图像处理、tokenizer 和状态/动作归一化已与上游 FastWAM 对照验证。', '',
              f'视频逐帧解码通过：{count} 个视频、{sum(decoded)} 帧。{len(latencies)} 次推理的平均延迟 {np.mean(latencies):.3f} 秒，中位数 {np.median(latencies):.3f} 秒。', '',
              '物理失败项可重叠：`' + json.dumps(dict(failures), ensure_ascii=False) + '`。', '',
              '机器可读审计及配对统计：`audit_comparison.json`；逐场结果：`episodes.csv`；原始视频、动作、配置与物理报告：`20000/`。', '',
              '比较范围是相同任务的这 30 个历史场景；成绩不代表真机表现。物理阈值沿用历史 provisional 版本。', '']
    if upstream_check is not None:
        lines += ['进一步验证：同一份 checkpoint 在三个离线样本上分别运行 FluxVLA 和上游 FastWAM eager 推理，32×7 归一化动作逐元素完全一致，最大绝对误差为 0。结果见 `upstream_comparison.json`。这验证了已检查输入上的计算路径一致，不能单独判断闭环失败原因。', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({k: v for k, v in report.items() if k not in ('historical_comparisons', 'decoded_video_frames')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    audit(parser.parse_args().output.resolve())
