"""Single-arm Panthera bridge to a trained OpenPI websocket policy."""

import json
import time
from pathlib import Path

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy


def get_model(args):
    client = WebsocketClientPolicy(host=args.get("host", "127.0.0.1"), port=int(args.get("port", 8765)))
    client.action_steps = int(args.get("action_steps", 10))
    if not 1 <= client.action_steps <= 50:
        raise ValueError("action_steps must be between 1 and the trained horizon (50)")
    client.rtc_prefix_len = int(args.get("rtc_prefix_len", 0))
    client.pending_actions = None
    client.calls = 0
    client.inference_seed = int(args.get("inference_seed", 0))
    expected_checkpoint = args.get("checkpoint_dir")
    metadata = client.get_server_metadata()
    if expected_checkpoint and metadata.get("checkpoint_dir") != str(Path(expected_checkpoint).resolve()):
        raise ValueError(f"Server checkpoint does not match {expected_checkpoint}: {metadata}")
    if not 0 <= client.rtc_prefix_len <= min(client.action_steps, 50 - client.action_steps):
        raise ValueError("rtc_prefix_len must fit both the executed block and remaining horizon")
    if client.rtc_prefix_len > metadata.get("rtc_max_prefix", 0):
        raise ValueError("RTC prefix exceeds server training range or server does not support RTC")
    return client


def reset_model(model):
    model.reset()
    model.calls = 0
    model.pending_actions = None


def eval(TASK_ENV, model, observation):
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (7,):
        raise ValueError(f"Expected six joints plus gripper, got {state.shape}")
    request = {
        "observation/image": observation["observation"]["head_camera"]["rgb"],
        "observation/wrist_image": observation["observation"]["wrist_camera"]["rgb"],
        "observation/state": state,
        "prompt": TASK_ENV.get_instruction(),
        "rng_seed": model.inference_seed + int(TASK_ENV.eval_seed) * 1000 + model.calls,
    }
    prefix_len = model.rtc_prefix_len if model.pending_actions is not None else 0
    if prefix_len:
        request["rtc_prefix_len"] = prefix_len
        request["rtc_prev_actions"] = model.pending_actions[:prefix_len].copy()
    start = time.monotonic()
    response = model.infer(request)
    actions = np.asarray(response["actions"])
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid action chunk: {actions.shape}")
    if prefix_len and not np.allclose(actions[:prefix_len], model.pending_actions[:prefix_len], atol=1e-5):
        raise ValueError("Server did not preserve the absolute RTC prefix")
    model.calls += 1
    if getattr(TASK_ENV, "eval_result_dir", None) is not None:
        record = {
            "call": model.calls,
            "rtc_prefix_len": prefix_len,
            "rtc_prev_actions": request["rtc_prev_actions"].tolist() if prefix_len else [],
            "step": TASK_ENV.take_action_cnt,
            "state": state.tolist(),
            "actions": actions[: model.action_steps].tolist(),
            "latency_s": time.monotonic() - start,
            "policy_timing": response.get("policy_timing"),
        }
        with (Path(TASK_ENV.eval_result_dir) / f"episode{TASK_ENV.test_num}_actions.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
    executed = 0
    for action in actions[: model.action_steps]:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="qpos")
        TASK_ENV.get_obs()
        executed += 1
    model.pending_actions = actions[executed:].copy()
