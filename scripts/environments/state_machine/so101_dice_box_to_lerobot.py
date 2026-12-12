# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Turn demonstrations recorded by ``so101_dice_box_record.py`` into a LeRobot dataset.

Run it in the LeRobot environment (it imports ``lerobot``, which is not installed with Isaac Lab). The features
(names, types, shapes, video settings), the robot type and the task are copied from the real dataset, so that both
can be used together.

.. code-block:: bash

    source /mnt/ai/robotics/lerobot/env.sh
    python scripts/environments/state_machine/so101_dice_box_to_lerobot.py \\
        --demos logs/dice_box/demos/sim50 --repo_id local/so101_dice_box_sim

"""

import argparse
import glob
import json
import os
import time

import av
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

parser = argparse.ArgumentParser(description="Convert recorded SO-101 dice-box demonstrations to a LeRobot dataset.")
parser.add_argument(
    "--demos",
    required=True,
    nargs="+",
    help="Folders written by so101_dice_box_record.py or so101_dice_box_real_record.py (episodes are concatenated).",
)
parser.add_argument(
    "--front_mask",
    default="",
    help="Polygon 'x,y x,y ...' (pixels) painted black in every front image, e.g. where the operator and the leader "
    "arm show in the real recordings. Use the same polygon when evaluating.",
)
parser.add_argument(
    "--exclude", default="", help="Comma-separated episodes to leave out, as <folder name>/episode_NNNN."
)
parser.add_argument("--repo_id", default="local/so101_dice_box_sim", help="Dataset id (stored under HF_HOME/lerobot).")
parser.add_argument("--real_repo_id", default="local/so101_dice_box", help="Real dataset to copy the features from.")
parser.add_argument("--max_episodes", type=int, default=0, help="Convert at most this many episodes (0: all).")
args = parser.parse_args()

home = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "lerobot")
real_root = os.path.join(home, args.real_repo_id)
root = os.path.join(home, args.repo_id)
if os.path.exists(root):
    raise SystemExit(f"{root} exists already; choose another --repo_id or remove it first.")

info = json.load(open(os.path.join(real_root, "meta", "info.json")))
default_keys = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
features = {k: v for k, v in info["features"].items() if k not in default_keys}
import pandas as pd  # noqa: E402

task = pd.read_parquet(os.path.join(real_root, "meta", "tasks.parquet")).index[0]
print(f"[CONVERT] features {sorted(features)}, robot {info['robot_type']}, task {task!r}")

dataset = LeRobotDataset.create(
    repo_id=args.repo_id,
    fps=info["fps"],
    features=features,
    root=root,
    robot_type=info["robot_type"],
    use_videos=True,
    image_writer_threads=4,
)


front_mask = None
if args.front_mask:
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (640, 480), 0)
    ImageDraw.Draw(canvas).polygon([tuple(float(v) for v in pt.split(",")) for pt in args.front_mask.split()], fill=1)
    front_mask = np.array(canvas).astype(bool)
    print(f"[CONVERT] front mask: {front_mask.mean() * 100:.1f}% of the image painted black")


def frames(path: str):
    """RGB frames (H x W x 3, uint8) of a video file."""
    with av.open(path) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


exclude = {e.strip() for e in args.exclude.split(",") if e.strip()}
episodes = []
for folder in args.demos:
    found = sorted(glob.glob(os.path.join(folder, "episode_*.npz")))
    if not found:
        raise SystemExit(f"{folder}: no episode_*.npz")
    for npz in found:
        key = f"{os.path.basename(os.path.normpath(folder))}/{os.path.basename(npz)[: -len('.npz')]}"
        if key in exclude:
            print(f"[CONVERT] leaving out {key}")
            exclude.discard(key)
        else:
            episodes.append(npz)
if exclude:
    raise SystemExit(f"--exclude names not found: {sorted(exclude)}")
if args.max_episodes:
    episodes = episodes[: args.max_episodes]
t0 = time.time()
total = 0
for k, npz in enumerate(episodes):
    data = np.load(npz)
    state, action = data["state"].astype(np.float32), data["action"].astype(np.float32)
    stem = npz[: -len(".npz")]
    n = 0
    for front, wrist in zip(frames(f"{stem}_front.mp4"), frames(f"{stem}_wrist.mp4")):
        dataset.add_frame({
            "observation.state": state[n],
            "action": action[n],
            "observation.images.front": front if front_mask is None else np.where(front_mask[..., None], 0, front),
            "observation.images.wrist": wrist,
            "task": task,
        })
        n += 1
    if n != len(state):
        raise SystemExit(f"{npz}: {len(state)} states but {n} video frames")
    dataset.save_episode()
    total += n
    print(f"[CONVERT] {k + 1}/{len(episodes)} {os.path.basename(stem)}: {n} frames, {time.time() - t0:.0f} s")
dataset.finalize()
print(f"[CONVERT] done: {len(episodes)} episodes, {total} frames, {time.time() - t0:.0f} s -> {root}")
