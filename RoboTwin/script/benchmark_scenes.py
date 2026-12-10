"""Persist expert-solvable scenes independently of checkpoint performance."""

import json
from pathlib import Path

import numpy as np


def describe_scene(task):
    """Extract scene metadata for manifest verification.

    Currently supports pillbottle/pad tasks (`task.pillbottle` and `task.pad`);
    returns an empty dict for other tasks.
    """
    if not hasattr(task, "pillbottle"):
        return {}

    def pose(actor):
        value = actor.get_pose()
        return np.concatenate([value.p, value.q]).tolist()

    return {
        "bottle_id": int(task.pillbottle_id),
        "bottle_pose": pose(task.pillbottle),
        "target_pose": pose(task.pad),
        "table_z_bias": float(task.table_z_bias),
        "wall_texture": getattr(task, "wall_texture", None),
        "table_texture": getattr(task, "table_texture", None),
        "crazy_random_light": bool(task.crazy_random_light),
    }


class SceneManifest:
    def __init__(self, args, instruction_type, count):
        self.output = Path(args["scene_manifest_output"]) if args.get("scene_manifest_output") else None
        self.replaying = bool(args.get("scene_manifest_input"))
        self.protocol = {
            "task": args["task_name"],
            "task_config": args["task_config"],
            "instruction_type": instruction_type,
            "requested": count,
            "randomization": args["domain_randomization"],
        }
        self.scenes = []
        self.excluded = []
        if self.replaying:
            source = json.loads(Path(args["scene_manifest_input"]).read_text())
            if source["protocol"] != self.protocol or len(source["scenes"]) != count:
                raise ValueError("Scene manifest protocol or scene count mismatch")
            self.scenes = source["scenes"]
            if len({scene["seed"] for scene in self.scenes}) != count:
                raise ValueError("Scene manifest contains duplicate seeds")
        elif self.output and self.output.exists():
            raise FileExistsError(f"Scene manifest already exists: {self.output}")

    def save(self):
        if self.output:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.output.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {"protocol": self.protocol, "scenes": self.scenes, "excluded": self.excluded}, indent=2
                )
            )
            temporary.replace(self.output)

    def exclude(self, seed, reason, detail=None):
        self.excluded.append({"seed": seed, "reason": reason, "detail": detail})
        self.save()

    def record(self, index, seed, info, instruction, task):
        scene = describe_scene(task)
        item = {"seed": seed, "episode_info": info, "instruction": str(instruction), "scene": scene}
        if self.replaying:
            expected = self.scenes[index]
            if any(item[key] != expected[key] for key in ("seed", "episode_info", "instruction")):
                raise ValueError(f"Scene/instruction mismatch for seed {seed}")
            for key, value in scene.items():
                target = expected["scene"][key]
                if isinstance(value, (float, list)):
                    equal = np.allclose(value, target, atol=1e-6, rtol=0)
                else:
                    equal = value == target
                if not equal:
                    raise ValueError(f"Scene {seed} differs in {key}: {value} != {target}")
        else:
            self.scenes.append(item)
            self.save()
