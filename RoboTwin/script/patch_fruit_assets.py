"""Scale the nine fruit models and fill in missing side-grasp poses.

Run with the RoboTwin Python environment after downloading the assets:
    python script/patch_fruit_assets.py

The upright fruit pose maps local Y to world Z, so the maximum horizontal
width is max(local X extent, local Z extent). Measure the transformed visual
mesh rather than the approximate extents in the original metadata.
"""

import copy
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fruit_catalog import FRUIT_SPECIES, FRUIT_WIDTH_M

OBJECTS = ROOT / "assets" / "objects"


def main():
    template_path = OBJECTS / "035_apple" / "model_data0.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))["contact_points_pose"]
    if not template:
        raise ValueError(f"Missing grasp template: {template_path}")

    for species, models in FRUIT_SPECIES.items():
        for model, model_id in models:
            directory = OBJECTS / model
            visual = directory / "visual" / f"base{model_id}.glb"
            mesh = trimesh.load(visual, force="mesh", process=False)
            x, y, z = mesh.extents
            if not np.all(np.isfinite(mesh.extents) & (mesh.extents > 0)):
                raise ValueError(f"Invalid visual dimensions for {visual}: {mesh.extents}")
            scale = float(FRUIT_WIDTH_M[species] / max(x, z))

            path = directory / f"model_data{model_id}.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            data = dict(original, scale=[scale] * 3)
            if not data.get("contact_points_pose"):
                # For base4 (pineapple) the supplied center lies at the thin neck:
                # 3.45 cm across the visual / 4.27 cm across the collision mesh.
                contacts = copy.deepcopy(template)
                for contact in contacts:
                    for row, coordinate in zip(contact, data["center"]):
                        row[3] = coordinate
                data["contact_points_pose"] = contacts
                for field in ("contact_points_group", "contact_points_mask", "contact_points_discription"):
                    data.setdefault(field, [])
            changed = data != original
            if changed:
                path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
            print(f"{model}/base{model_id} {species}: "
                  f"width={max(x, z) * scale * 100:.2f} cm, height={y * scale * 100:.2f} cm "
                  f"({'patched' if changed else 'unchanged'})")


if __name__ == "__main__":
    main()
