"""Check real checkpoint inference for finite outputs and seed reproducibility."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT.parent / 'openpi/packages/openpi-client/src'))
sys.path.insert(0, str(PROJECT.parent / 'FluxVLA/work_dirs/panthera_bridge_deps'))
from openpi_client.websocket_client_policy import WebsocketClientPolicy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
sample = PROJECT.parent / 'FluxVLA/work_dirs/openpi_panthera_2000/sample_0.npz'
with np.load(sample, allow_pickle=False) as data:
    request = {'observation/image': data['image'], 'observation/wrist_image': data['wrist_image'],
               'observation/state': data['state'], 'prompt': str(data['prompt'].item()), 'rng_seed': 100000000}
client = WebsocketClientPolicy(host='127.0.0.1', port=args.port)
a, b = client.infer(request), client.infer(request)
first, second = np.asarray(a['actions']), np.asarray(b['actions'])
assert first.shape == second.shape == (32, 7)
assert np.isfinite(first).all() and np.isfinite(second).all()
assert np.array_equal(first, second), np.max(np.abs(first - second))
report = dict(status='verified', metadata=client.get_server_metadata(), shape=list(first.shape),
              finite=True, repeated_seed_exactly_equal=True, sample=str(sample),
              first_action=first[0].tolist(), timings=[a['policy_timing'], b['policy_timing']])
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
