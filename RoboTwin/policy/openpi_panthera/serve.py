"""Run in the training OpenPI environment, independently of SAPIEN's environment."""

import argparse
import logging
from pathlib import Path

import torch
import numpy as np
from openpi.policies.policy_config import create_trained_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.config import get_config


class SeededPolicy:
    def __init__(self, policy, swap_input_rb=False):
        self.policy = policy
        self.swap_input_rb = swap_input_rb

    def infer(self, observation):
        observation = dict(observation)
        if self.swap_input_rb:
            for key in ("observation/image", "observation/wrist_image"):
                observation[key] = np.ascontiguousarray(observation[key][..., ::-1])
        seed = int(observation.pop("rng_seed"))
        torch.manual_seed(seed)
        return self.policy.infer(observation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", default="pi05_panthera_lora")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--diagnostic-swap-input-rb", action="store_true",
                        help="Legacy-checkpoint diagnostic only: swap RGB input red/blue once")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    torch.set_num_threads(4)
    config = get_config(args.config)
    policy = create_trained_policy(config, checkpoint)
    metadata = {
        "checkpoint_dir": str(checkpoint),
        "train_config": args.config,
        "action_horizon": 50,
        "action_dim": 7,
        "seeded_inference": True,
        "diagnostic_swap_input_rb": args.diagnostic_swap_input_rb,
        "rtc_max_prefix": config.model.pytorch_rtc_config.max_delay - 1 if config.model.pytorch_rtc_config else 0,
    }
    WebsocketPolicyServer(SeededPolicy(policy, args.diagnostic_swap_input_rb), "127.0.0.1", args.port, metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
