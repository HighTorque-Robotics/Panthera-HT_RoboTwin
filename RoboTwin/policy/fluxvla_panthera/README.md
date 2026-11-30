# Panthera inference

RoboTwin uses the native FluxVLA single-process service by default (`transport: zmq`, TCP 5555).
For the distributed service, set `transport: distributed_zmq` (TCP 15555).
Override `host` and `port` when the server uses a different address.
The simulator needs NumPy, msgpack and pyzmq. The policy checks the checkpoint
reported by the server against the evaluation's `checkpoint_dir`.
For a shared simulator environment, the adapter also looks in `work/fluxvla_zmq_deps`
at the repository root. A private install can be made there with
`python -m pip install --no-deps --target work/fluxvla_zmq_deps pyzmq==27.1.0`.

## Historical step-2000 framework comparison

This adapter runs FluxVLA or merged OpenPI weights in their original model interpreters behind the native single-process ZMQ endpoint and reuses the existing RoboTwin simulator. It does not publish commands to real hardware.

Run run_comparison.py with --output NEW_DIRECTORY --gpu FREE_GPU_UUID --episodes 3 --port FREE_PORT using /data/panghaoyun/miniconda/envs/fluxvla/bin/python. Output directories must not exist. The default comparison is the first three scenes from the existing 30-scene manifest; --episodes 30 selects all scenes.

Both backends use the same source step-2000 merged weights, batch 1, action horizon 50, 10 flow steps and 10 executed actions per query. Explicit float32 noise comes from numpy.default_rng. The evaluation wrapper retains the source benchmark language pool size, and the original SceneManifest checks still enforce matching scenes and instructions.

The pipeline first compares three fixed observations and reports 15 warm inference timings per backend. It then performs fresh paired simulation rollouts and preserves videos, action logs, physical checks, environment metadata, commands and source hashes.

Validated run:
/data/panghaoyun/project/Panthera-HT_RoboTwin/work/framework_comparison/20261029_step2000_3a5ea218

See REPORT.txt and comparison_verified.json there. This is a three-scene pilot, not the full 30-scene benchmark. Runtime versions differ between frameworks; timing differences cannot be attributed to model code alone. Existing experiments and environments are left intact.
