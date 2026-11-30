"""Replay a subset while retaining the source benchmark's language pool size."""
from pathlib import Path
import sys

ROBOTWIN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROBOTWIN / 'script'))
import eval_policy
from test_render import Sapien_TEST

if __name__ == '__main__':
    args = eval_policy.parse_args_and_config()
    description_count = int(args.pop('description_count', 30))
    original = eval_policy.generate_episode_descriptions
    eval_policy.generate_episode_descriptions = (
        lambda task, episodes, count: original(task, episodes, description_count))
    Sapien_TEST()
    eval_policy.main(args)
