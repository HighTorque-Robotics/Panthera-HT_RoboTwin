"""Execute FastWAM absolute joint targets under the historical RoboTwin protocol."""
import json
from pathlib import Path
import time

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy


def get_model(args):
    client = WebsocketClientPolicy(host=args.get('host', '127.0.0.1'), port=int(args['port']))
    metadata = client.get_server_metadata()
    if metadata['checkpoint_dir'] != str(Path(args['checkpoint_dir']).resolve()):
        raise ValueError(f'Server checkpoint mismatch: {metadata}')
    if metadata['backend'] != 'fluxvla_fastwam' or metadata['action_horizon'] != 32 or metadata['action_dim'] != 7:
        raise ValueError(f'Unexpected policy metadata: {metadata}')
    if int(args.get('rtc_prefix_len', 0)):
        raise ValueError('This FastWAM policy does not use RTC')
    client.action_steps = int(args.get('action_steps', 10))
    if not 1 <= client.action_steps <= 32:
        raise ValueError('action_steps must be in [1,32]')
    client.calls = 0
    client.inference_seed = int(args.get('inference_seed', 0))
    return client


def reset_model(model):
    model.reset()
    model.calls = 0


def eval(TASK_ENV, model, observation):
    state = np.asarray(observation['joint_action']['vector'], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError(f'Invalid state: {state}')
    seed = model.inference_seed + int(TASK_ENV.eval_seed) * 1000 + model.calls
    request = {
        'observation/image': observation['observation']['head_camera']['rgb'],
        'observation/wrist_image': observation['observation']['wrist_camera']['rgb'],
        'observation/state': state,
        'prompt': TASK_ENV.get_instruction(),
        'rng_seed': seed,
    }
    started = time.monotonic()
    response = model.infer(request)
    actions = np.asarray(response['actions'])
    if actions.shape != (32, 7) or not np.isfinite(actions).all():
        raise ValueError(f'Invalid action chunk: {actions.shape}')
    model.calls += 1
    record = dict(call=model.calls, rng_seed=seed, rtc_prefix_len=0, rtc_prev_actions=[],
                  step=TASK_ENV.take_action_cnt, state=state.tolist(),
                  actions=actions[:model.action_steps].tolist(),
                  latency_s=time.monotonic() - started, policy_timing=response.get('policy_timing'))
    with (Path(TASK_ENV.eval_result_dir) / f'episode{TASK_ENV.test_num}_actions.jsonl').open('a') as handle:
        handle.write(json.dumps(record) + '\n')
    for action in actions[:model.action_steps]:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type='qpos')
        TASK_ENV.get_obs()
