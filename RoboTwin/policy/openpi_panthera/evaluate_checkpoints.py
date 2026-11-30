"""Launch sequential checkpoint evaluations with isolated inference and simulation processes."""

import argparse
import json
import os
import signal
import shutil
import socket
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROBOTWIN = Path(__file__).resolve().parents[2]
POLICY_DIR = Path(__file__).resolve().parent


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary.replace(path)


def stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def wait_ready(server, port, timeout):
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Inference server exited with code {server.returncode}; see server.log")
        try:
            with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("Inference server did not become ready; see server.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument(
        "--steps", nargs="+", default=["all"], help="Numeric steps, or all (snapshot at launch)"
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--paired-scenes",
        action="store_true",
        help="Record expert-solvable scenes for the first checkpoint and replay them for the others",
    )
    parser.add_argument("--scene-manifest", type=Path, help="Replay an existing fixed scene list")
    parser.add_argument("--gpu", default="0", help="Physical GPU index/UUID for policy and cuRobo")
    parser.add_argument("--sim-gpu", help="Optional separate physical GPU for simulation/rendering")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inference-seed", type=int, default=0)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--rtc-prefix-len", type=int, default=0)
    parser.add_argument("--openpi-root", type=Path, default=Path("/data/panghaoyun/project/openpi"))
    parser.add_argument("--sim-env", type=Path, default=Path("/data/panghaoyun/miniconda/envs/RoboTwin"))
    parser.add_argument("--train-config", default="pi05_panthera_lora")
    parser.add_argument("--diagnostic-swap-input-rb", action="store_true")
    parser.add_argument("--task-config", default="move_pillbottle_pad_panthera_single_dr_eval")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--eval-timeout", type=float, default=3600)
    args = parser.parse_args()
    if args.episodes < 1 or not 1 <= args.action_steps <= 50:
        parser.error("episodes must be positive and action-steps must be in [1, 50]")
    if not 0 <= args.rtc_prefix_len <= min(args.action_steps, 50 - args.action_steps):
        parser.error("rtc-prefix-len must fit action-steps and remaining horizon")
    if args.scene_manifest:
        manifest = json.loads(args.scene_manifest.read_text())
        if manifest["protocol"]["requested"] != args.episodes or len(manifest["scenes"]) != args.episodes:
            parser.error("scene-manifest count must match episodes")
        if manifest["protocol"]["task_config"] != args.task_config:
            parser.error("scene-manifest task config mismatch")
    checkpoint_root = args.checkpoint_root.resolve()
    if args.steps == ["all"]:
        steps = sorted(
            (p.name for p in checkpoint_root.iterdir() if p.is_dir() and p.name.isdigit()), key=int
        )
    else:
        if not all(s.isdigit() for s in args.steps):
            parser.error("steps must be numeric, or the single value all")
        steps = sorted(set(args.steps), key=int)
    if not steps:
        parser.error("No checkpoint directories found")
    for step in steps:
        checkpoint = checkpoint_root / step
        for filename in ("model.safetensors", "metadata.pt"):
            if not (checkpoint / filename).is_file():
                parser.error(f"Incomplete checkpoint: {checkpoint / filename}")
        if not list((checkpoint / "assets").rglob("norm_stats.json")):
            parser.error(f"Checkpoint normalization stats missing: {checkpoint}")
    openpi_root = args.openpi_root.resolve()
    sim_env = args.sim_env.resolve()
    conda_root = sim_env.parent.parent
    for path in (
        openpi_root / ".venv/bin/python",
        sim_env / "bin/python",
        conda_root / "etc/profile.d/conda.sh",
        ROBOTWIN / "task_config" / f"{args.task_config}.yml",
    ):
        if not path.exists():
            parser.error(f"Required path missing: {path}")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            parser.error(f"Port {args.port} already in use; choose another port")
    output = (
        args.output or ROBOTWIN.parent / "work/openpi_rollout" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.scene_manifest:
        shutil.copyfile(args.scene_manifest, output / "scenes.json")
    summary = {
        "status": "running",
        "checkpoint_root": str(checkpoint_root),
        "steps": steps,
        "episodes_per_checkpoint": args.episodes,
        "seed": args.seed,
        "inference_seed": args.inference_seed,
        "action_steps": args.action_steps,
        "rtc_prefix_len": args.rtc_prefix_len,
        "paired_scenes": args.paired_scenes or bool(args.scene_manifest),
        "scene_manifest_source": str(args.scene_manifest.resolve()) if args.scene_manifest else None,
        "results": [],
        "diagnostic_swap_input_rb": args.diagnostic_swap_input_rb,
    }
    save_json(output / "summary.json", summary)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
    )
    env["PYTHONPATH"] = str(openpi_root / "packages/openpi-client/src")
    sim_env_vars = env.copy()
    if args.sim_gpu is not None:
        sim_env_vars["CUDA_VISIBLE_DEVICES"] = args.sim_gpu
    sim_launcher = (
        'source "$1/etc/profile.d/conda.sh"\n'
        'conda activate "$2"\n'
        'exec python -u script/eval_policy.py "${@:3}"'
    )
    print(f"Evaluating steps {steps}; output: {output}", flush=True)
    server = simulation = None
    try:
        for step in steps:
            run_dir = output / step
            run_dir.mkdir()
            checkpoint = checkpoint_root / step
            server_cmd = [
                str(openpi_root / ".venv/bin/python"),
                "-u",
                str(POLICY_DIR / "serve.py"),
                "--checkpoint",
                str(checkpoint),
                "--config",
                args.train_config,
                "--port",
                str(args.port),
            ]
            if args.diagnostic_swap_input_rb:
                server_cmd.append("--diagnostic-swap-input-rb")
            sim_cmd = [
                "bash",
                "-c",
                sim_launcher,
                "openpi-rollout",
                str(conda_root),
                str(sim_env),
                "--config",
                str(POLICY_DIR / "deploy_policy.yml"),
                "--overrides",
                "--output_dir",
                str(run_dir),
                "--checkpoint_dir",
                str(checkpoint),
                "--ckpt_setting",
                f"{args.train_config}_{step}",
                "--port",
                str(args.port),
                "--task_config",
                args.task_config,
                "--test_num",
                str(args.episodes),
                "--seed",
                str(args.seed),
                "--inference_seed",
                str(args.inference_seed),
                "--action_steps",
                str(args.action_steps),
                "--rtc_prefix_len",
                str(args.rtc_prefix_len),
            ]
            if args.scene_manifest:
                sim_cmd.extend(["--scene_manifest_input", str(output / "scenes.json")])
            elif args.paired_scenes:
                manifest_key = "--scene_manifest_output" if step == steps[0] else "--scene_manifest_input"
                sim_cmd.extend([manifest_key, str(output / "scenes.json")])
            save_json(
                run_dir / "launch.json",
                {
                    "server": server_cmd,
                    "simulation": sim_cmd,
                    "gpu": args.gpu,
                    "simulation_gpu": args.sim_gpu or args.gpu,
                    "render_device": env.get("ROBOTWIN_RENDER_DEVICE"),
                    "color_readback": env.get("ROBOTWIN_COLOR_READBACK", "cpu"),
                    "checkpoint": str(checkpoint),
                    "model_bytes": (checkpoint / "model.safetensors").stat().st_size,
                    "diagnostic_swap_input_rb": args.diagnostic_swap_input_rb,
                },
            )
            started = time.monotonic()
            print(f"Starting checkpoint {step}", flush=True)
            try:
                with (
                    (run_dir / "server.log").open("w") as server_log,
                    (run_dir / "eval.log").open("w") as eval_log,
                ):
                    server = subprocess.Popen(
                        server_cmd,
                        cwd=openpi_root,
                        env=env,
                        stdout=server_log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    wait_ready(server, args.port, args.startup_timeout)
                    simulation = subprocess.Popen(
                        sim_cmd,
                        cwd=ROBOTWIN,
                        env=sim_env_vars,
                        stdout=eval_log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    deadline = time.monotonic() + args.eval_timeout
                    while simulation.poll() is None:
                        if server.poll() is not None:
                            raise RuntimeError(f"Server died during evaluation of {step}")
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Evaluation timed out for checkpoint {step}")
                        time.sleep(2)
                    if simulation.returncode != 0:
                        raise RuntimeError(
                            f"Evaluation exited {simulation.returncode}: {run_dir / 'eval.log'}"
                        )
                result = json.loads((run_dir / "results.json").read_text())
                if result["completed"] != args.episodes or not (run_dir / "_result.txt").exists():
                    raise RuntimeError(f"Incomplete evaluation: {run_dir}")
                for episode in result["episodes"]:
                    index = episode["episode"]
                    for filename in (
                        f"episode{index}.mp4",
                        f"episode{index}_actions.jsonl",
                        f"physics_validation/episode{index}_physics.json",
                    ):
                        if not (run_dir / filename).is_file() or (run_dir / filename).stat().st_size <= 48:
                            raise RuntimeError(f"Missing or incomplete artifact: {run_dir / filename}")
                summary["results"].append(
                    {
                        "step": int(step),
                        "output": str(run_dir),
                        "elapsed_s": time.monotonic() - started,
                        **result,
                    }
                )
                save_json(output / "summary.json", summary)
                print(
                    f"Checkpoint {step}: task {result['successes']}/{args.episodes}, "
                    f"physics {result['physical_successes']}/{args.episodes}",
                    flush=True,
                )
            finally:
                stop(simulation)
                stop(server)
                simulation = server = None
        summary["status"] = "complete"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["error"] = repr(exc)
        raise
    finally:
        stop(simulation)
        stop(server)
        save_json(output / "summary.json", summary)
    print(f"Complete: {output / 'summary.json'}", flush=True)


def interrupt_batch(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    # A terminated batch must also release its own simulation and inference processes.
    signal.signal(signal.SIGTERM, interrupt_batch)
    main()
