"""Same Panthera observation/action bridge for both comparison backends."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import uuid

import msgpack
import numpy as np
# The shared simulator can keep its evaluation-only wheel outside the Conda environment.
if importlib.util.find_spec('zmq') is None:
    local_deps = Path(__file__).resolve().parents[3] / 'work/fluxvla_zmq_deps'
    if local_deps.is_dir():
        sys.path.append(str(local_deps))
import zmq


DEFAULT_PORTS = {'zmq': 5555, 'distributed_zmq': 15555}


def _encode(value):
    if isinstance(value, np.ndarray):
        stream = io.BytesIO()
        np.save(stream, value, allow_pickle=False)
        return {'__ndarray__': True, 'data': stream.getvalue()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported wire value {type(value).__name__}')


def _decode(value):
    if value.get('__ndarray__') is True:
        return np.load(io.BytesIO(value['data']), allow_pickle=False)
    return value


def _pack(value):
    return msgpack.packb(value, default=_encode, use_bin_type=True)


def _unpack(frame):
    return msgpack.unpackb(frame, object_hook=_decode, raw=False)


class ZmqClient:
    def __init__(self, host='127.0.0.1', port=None, transport='zmq',
                 timeout_s=120, ready_timeout_s=30):
        if transport not in DEFAULT_PORTS:
            raise ValueError(f'Unsupported inference transport {transport!r}. Use zmq or distributed_zmq.')
        self.transport = transport
        self.address = f'tcp://{host}:{int(DEFAULT_PORTS[transport] if port is None else port)}'
        self.timeout_s = timeout_s
        deadline = time.monotonic() + ready_timeout_s
        while time.monotonic() < deadline:
            timeout = min(1.0, deadline - time.monotonic())
            try:
                if self.transport == 'zmq':
                    self.metadata = self._single('get_status', {}, timeout)
                else:
                    _, self.metadata = self._distributed('status', {}, timeout)
                if self.metadata.get('status') == 'ready':
                    return
            except zmq.Again:
                pass
            time.sleep(min(.1, max(0, deadline - time.monotonic())))
        raise TimeoutError(f'No ready {transport} server at {self.address}')

    def _exchange(self, frames, timeout):
        with zmq.Context.instance().socket(zmq.REQ) as sock:
            sock.linger = 0
            sock.sndtimeo = sock.rcvtimeo = max(1, int(timeout * 1000))
            sock.connect(self.address)
            sock.send_multipart(frames)
            return sock.recv_multipart()

    def _single(self, endpoint, data, timeout):
        frame, = self._exchange([_pack(dict(endpoint=endpoint, data=data))], timeout)
        reply = _unpack(frame)
        if 'error' in reply:
            raise RuntimeError(f"FluxVLA {endpoint} failed: {reply['error']}")
        return reply

    def _distributed(self, endpoint, payload, timeout, **fields):
        request_id = uuid.uuid4().hex
        header = dict(version=1, type=endpoint, request_id=request_id, **fields)
        meta, data = self._exchange([_pack(header), _pack(payload)], timeout)
        reply = _unpack(meta)
        if reply.get('version') != 1 or reply.get('request_id') != request_id:
            raise ValueError(f'Invalid {endpoint} response header: {reply}')
        if not reply.get('ok'):
            raise RuntimeError(f"FluxVLA {endpoint} failed: {reply.get('error')}")
        expected = 'status_response' if endpoint == 'status' else 'predict_response'
        if reply['type'] != expected:
            raise ValueError(f"Unexpected response type {reply['type']}")
        return reply, _unpack(data)

    def predict(self, observation, rng_seed):
        if self.transport == 'zmq':
            obs = dict(observation, rng_seed=np.asarray(rng_seed, dtype=np.int64))
            reply = self._single('predict_action', {'obs_data': _pack(obs)}, self.timeout_s)
            actions = np.load(io.BytesIO(reply['action_data']), allow_pickle=False)
            elapsed = reply['infer_time']
        else:
            header, payload = self._distributed(
                'predict_action', observation, self.timeout_s,
                deployment_id=self.metadata['deployment_id'], policy_seed=int(rng_seed))
            actions, elapsed = payload['actions'], header['inference_time_s']
        return actions, elapsed

    def infer(self, image, wrist_image, state, prompt, rng_seed, noise=None):
        obs = dict(cam_high=image, cam_left_wrist=wrist_image, qpos=state,
                   task_description=str(prompt))
        if noise is not None:
            obs['noise'] = noise
        actions, elapsed = self.predict(obs, rng_seed)
        return dict(actions=actions, backend=self.metadata.get('backend', f'fluxvla-{self.transport}'),
                    policy_timing={'infer_ms': elapsed * 1000})


def get_model(args):
    client = ZmqClient(
        host=args.get('host', '127.0.0.1'), port=args.get('port'),
        transport=args.get('transport', 'zmq'),
        ready_timeout_s=float(args.get('load_timeout_s', 120)))

    client.action_steps = int(args.get('action_steps', 10))
    if not 1 <= client.action_steps <= 50:
        raise ValueError('action_steps must be in [1,50]')
    expected = str(Path(args['checkpoint_dir']).resolve())
    if client.metadata['checkpoint_dir'] != expected:
        raise ValueError(f'Checkpoint mismatch: {client.metadata}')
    client.calls = 0
    client.inference_seed = int(args.get('inference_seed', 0))
    return client


def reset_model(model):
    model.calls = 0


def eval(TASK_ENV, model, observation):
    state = np.asarray(observation['joint_action']['vector'], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError('Expected seven finite state values')
    seed = model.inference_seed + int(TASK_ENV.eval_seed) * 1000 + model.calls
    started = time.monotonic()
    response = model.infer(observation['observation']['head_camera']['rgb'],
                           observation['observation']['wrist_camera']['rgb'],
                           state, TASK_ENV.get_instruction(), seed)
    actions = np.asarray(response['actions'])
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError('Invalid action chunk')
    model.calls += 1
    if getattr(TASK_ENV, 'eval_result_dir', None) is not None:
        record = dict(call=model.calls, step=TASK_ENV.take_action_cnt, state=state.tolist(),
                      actions=actions[:model.action_steps].tolist(),
                      latency_s=time.monotonic() - started, policy_timing=response['policy_timing'],
                      rng_seed=seed, backend=response['backend'])
        with (Path(TASK_ENV.eval_result_dir) / f'episode{TASK_ENV.test_num}_actions.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
    for action in actions[:model.action_steps]:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type='qpos')
        TASK_ENV.get_obs()
