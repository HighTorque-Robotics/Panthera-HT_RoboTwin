"""Audit paired rollout artifacts and summarize uncertainty and failure modes.

Run using the RoboTwin Python environment (NumPy and OpenCV required).
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def wilson(successes, count):
    z = 1.959963984540054
    fraction = successes / count
    divisor = 1 + z * z / count
    center = (fraction + z * z / (2 * count)) / divisor
    radius = z * math.sqrt(fraction * (1 - fraction) / count + z * z / (4 * count * count)) / divisor
    return [center - radius, center + radius]


def paired_statistics(first, second):
    first, second = np.asarray(first, dtype=int), np.asarray(second, dtype=int)
    only_first = int(np.sum((first == 1) & (second == 0)))
    only_second = int(np.sum((first == 0) & (second == 1)))
    discordant = only_first + only_second
    p_value = (
        min(
            1.0,
            2
            * sum(math.comb(discordant, i) for i in range(min(only_first, only_second) + 1))
            / 2**discordant,
        )
        if discordant
        else 1.0
    )
    difference = second - first
    rng = np.random.default_rng(20261029)
    means = rng.choice(difference, size=(20000, len(difference)), replace=True).mean(axis=1)
    return {
        "both_pass": int(np.sum((first == 1) & (second == 1))),
        "first_only": only_first,
        "second_only": only_second,
        "both_fail": int(np.sum((first == 0) & (second == 0))),
        "difference_second_minus_first": float(difference.mean()),
        "paired_bootstrap_95_ci": np.quantile(means, [0.025, 0.975]).tolist(),
        "mcnemar_exact_two_sided_p": p_value,
    }


def audit_checkpoint(run, manifest):
    result = json.loads((run / "results.json").read_text())
    config = json.loads((run / "config.json").read_text())
    count = manifest["protocol"]["requested"]
    assert result["completed"] == result["requested"] == len(result["episodes"]) == count
    assert (run / "_result.txt").is_file() and not (run / "error.json").exists()
    assert Path(config["policy"]["checkpoint_dir"]).name == run.name
    assert config["environment"]["domain_randomization"] == manifest["protocol"]["randomization"]
    failures, latencies, video_frames = Counter(), [], []
    for episode, scene in zip(result["episodes"], manifest["scenes"]):
        index = episode["episode"]
        assert episode["seed"] == scene["seed"] and episode["instruction"] == scene["instruction"]
        for key, value in scene["scene"].items():
            other = episode["scene"][key]
            if isinstance(value, (float, list)):
                assert np.allclose(value, other, atol=1e-6, rtol=0), (run, index, key)
            else:
                assert value == other, (run, index, key)
        physics = json.loads((run / f"physics_validation/episode{index}_physics.json").read_text())
        assert physics["seed"] == episode["seed"]
        assert physics["policy_success"] == episode["success"]
        assert physics["physical_validation_passed"] == episode["physical_validation_passed"]
        assert physics["physics_step_count"] > 0
        actions = [
            json.loads(line) for line in (run / f"episode{index}_actions.jsonl").read_text().splitlines()
        ]
        assert len(actions) == episode["inference_calls"] and actions[0]["step"] == 0
        for call in actions:
            assert np.asarray(call["state"]).shape == (7,) and np.isfinite(call["state"]).all()
            assert np.asarray(call["actions"]).shape == (config["policy"]["action_steps"], 7)
            assert np.isfinite(call["actions"]).all()
            latencies.append(call["latency_s"])
        capture = cv2.VideoCapture(str(run / f"episode{index}.mp4"))
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            assert frame.shape == (240, 320, 3) and frame.std() > 1
            frames += 1
        capture.release()
        assert frames == episode["actions"] + int(episode["success"]), (run, index, frames)
        video_frames.append(frames)
        failures.update(key for key, passed in physics["criteria"].items() if not passed)
    successes = sum(e["success"] for e in result["episodes"])
    physical_successes = sum(e["physical_validation_passed"] for e in result["episodes"])
    assert successes == result["successes"] and physical_successes == result["physical_successes"]
    return {
        "step": int(run.name),
        "episodes": result["episodes"],
        "count": count,
        "successes": successes,
        "physical_successes": physical_successes,
        "task_rate": successes / count,
        "task_wilson_95_ci": wilson(successes, count),
        "physical_rate": physical_successes / count,
        "physical_wilson_95_ci": wilson(physical_successes, count),
        "failure_counts": dict(failures),
        "interpolation_fallbacks": sum(
            e.get("action_interpolation_fallbacks", 0) for e in result["episodes"]
        ),
        "mean_inference_s": float(np.mean(latencies)),
        "decoded_frames": video_frames,
        "output": str(run),
    }, config


def percent(value):
    return f"{value * 100:.1f}%"


def interval(values):
    return f"{percent(values[0])}–{percent(values[1])}"


def difference_interval(values):
    return f"{100 * values[0]:+.1f} 至 {100 * values[1]:+.1f} 个百分点"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    batch = json.loads((root / "summary.json").read_text())
    assert batch["status"] == "complete" and len(batch["results"]) == 2 and batch["paired_scenes"]
    manifest = json.loads((root / "scenes.json").read_text())
    rows, configs = zip(*(audit_checkpoint(root / str(r["step"]), manifest) for r in batch["results"]))
    for key in ("action_steps", "seed", "inference_seed", "instruction_type", "test_num"):
        assert configs[0]["policy"][key] == configs[1]["policy"][key]
    paired = {
        label: paired_statistics([e[key] for e in rows[0]["episodes"]], [e[key] for e in rows[1]["episodes"]])
        for label, key in (("task", "success"), ("physical", "physical_validation_passed"))
    }
    scene_counts = Counter(s["scene"]["bottle_id"] for s in manifest["scenes"])
    positions = np.asarray([s["scene"]["bottle_pose"][:3] for s in manifest["scenes"]])
    targets = np.asarray([s["scene"]["target_pose"][:3] for s in manifest["scenes"]])
    coverage = {
        "bottle_models": dict(scene_counts),
        "bottle_xyz_min": positions.min(axis=0).tolist(),
        "bottle_xyz_max": positions.max(axis=0).tolist(),
        "target_xyz_min": targets.min(axis=0).tolist(),
        "target_xyz_max": targets.max(axis=0).tolist(),
        "wall_backgrounds": dict(Counter(str(s["scene"]["wall_texture"]) for s in manifest["scenes"])),
        "table_backgrounds": dict(Counter(str(s["scene"]["table_texture"]) for s in manifest["scenes"])),
        "crazy_light_scenes": sum(s["scene"]["crazy_random_light"] for s in manifest["scenes"]),
        "excluded_by_expert": manifest["excluded"],
    }
    by_model = {}
    for model in scene_counts:
        by_model[model] = [
            {
                "step": r["step"],
                "n": scene_counts[model],
                "task": sum(e["success"] for e in r["episodes"] if e["scene"]["bottle_id"] == model),
                "physical": sum(
                    e["physical_validation_passed"] for e in r["episodes"] if e["scene"]["bottle_id"] == model
                ),
            }
            for r in rows
        ]
    report = {
        "status": "verified",
        "results": rows,
        "paired": paired,
        "coverage": coverage,
        "by_bottle_model": by_model,
        "verification": {
            "videos_decoded": sum(r["count"] for r in rows),
            "finite_actions": True,
            "matching_scenes_and_instructions": True,
            "physics_reports_consistent": True,
        },
    }
    (root / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (root / "paired_episodes.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "bottle_id",
                "instruction",
                f"task_{rows[0]['step']}",
                f"task_{rows[1]['step']}",
                f"physical_{rows[0]['step']}",
                f"physical_{rows[1]['step']}",
            ]
        )
        for a, b in zip(rows[0]["episodes"], rows[1]["episodes"]):
            writer.writerow(
                [
                    a["seed"],
                    a["scene"]["bottle_id"],
                    a["instruction"],
                    int(a["success"]),
                    int(b["success"]),
                    int(a["physical_validation_passed"]),
                    int(b["physical_validation_passed"]),
                ]
            )
    lines = [
        "# 30 场景配对 benchmark",
        "",
        f"比较 {rows[0]['step']} 与 {rows[1]['step']} 步 checkpoint，各 {rows[0]['count']} 回合。",
        "场景、指令、动作块长度与采样种子统一；仅采用专家可解场景，模型失败不剔除。",
        "",
        "| checkpoint | 任务成功 | 95% 区间 | 物理检查通过 | 95% 区间 |",
        "|---|---:|---|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['step']} | {r['successes']}/{r['count']} ({percent(r['task_rate'])}) | "
            f"{interval(r['task_wilson_95_ci'])} | {r['physical_successes']}/{r['count']} "
            f"({percent(r['physical_rate'])}) | {interval(r['physical_wilson_95_ci'])} |"
        )
    lines += [
        "",
        "## 逐场配对",
        "",
        "| 指标 | 两者通过 | 仅前者通过 | 仅后者通过 | 两者失败 | 后者−前者 | 95% 配对 bootstrap 区间 | 精确 McNemar p |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for label, d in paired.items():
        lines.append(
            f"| {label} | {d['both_pass']} | {d['first_only']} | {d['second_only']} | {d['both_fail']} | "
            f"{100 * d['difference_second_minus_first']:+.1f} 个百分点 | {difference_interval(d['paired_bootstrap_95_ci'])} | "
            f"{d['mcnemar_exact_two_sided_p']:.4f} |"
        )
    lines += [
        "",
        "成功率区间采用 Wilson 方法；差值区间为按场景配对重采样 20000 次的描述性估计。",
        "只有 30 个场景，区间仍可能很宽；不能把点估计排名当成稳定结论。物理规则阈值仍为 provisional。",
        "",
        "## 瓶子模型覆盖",
        "",
        "| 瓶子模型 | 场景数 | 前者任务/物理通过 | 后者任务/物理通过 |",
        "|---|---:|---|---|",
    ]
    for model, strata in sorted(by_model.items()):
        a, b = strata
        lines.append(
            f"| {model} | {a['n']} | {a['task']}/{a['n']}；{a['physical']}/{a['n']} | "
            f"{b['task']}/{b['n']}；{b['physical']}/{b['n']} |"
        )
    lines += ["", "## 未通过项（同一回合可有多项）", "", "| 检查项 | 前者 | 后者 |", "|---|---:|---:|"]
    for key in sorted(set(rows[0]["failure_counts"]) | set(rows[1]["failure_counts"])):
        lines.append(
            f"| {key} | {rows[0]['failure_counts'].get(key, 0)} | {rows[1]['failure_counts'].get(key, 0)} |"
        )
    lines += [
        "",
        f"已逐帧解码 {sum(r['count'] for r in rows)} 个视频，并核对场景、动作和物理报告。",
        "随机背景、光照、桌高和相机扰动沿用训练分布；RTX 5090 关闭 OIDN 去噪。",
        "这是同一药瓶任务的场景扩充，不是跨任务或分布外泛化 benchmark。",
        "",
        "[场景清单](scenes.json) · [详细统计](comparison.json) · [逐场对比 CSV](paired_episodes.csv)",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "verified": True,
                "results": [
                    {k: r[k] for k in ("step", "count", "successes", "physical_successes")} for r in rows
                ],
                "paired": paired,
                "coverage": coverage,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
