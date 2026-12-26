"""Fit and check a box-to-robot-position map from saved mandarin samples."""

import argparse
import json
from pathlib import Path
import sys

# Support both direct execution and python -m from the repository root.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.3d_position"


import numpy as np

from .calibrate_mandarin import DIRECTORY, fruit_center, write_json
from src.rgb_common import HEIGHT, WIDTH


def box_features(boxes, use_size):
    cx, cy, width, height = np.asarray(boxes, dtype=float).T
    u = cx / WIDTH - 0.5
    v = cy / HEIGHT - 0.5
    if use_size:
        scale = np.sqrt(WIDTH * HEIGHT / (width * height))
        return np.column_stack((np.ones_like(u), u * scale, v * scale, scale))
    return np.column_stack((np.ones_like(u), u, v))


def predict_base(boxes, coefficients):
    """Predict robot-base XYZ in metres from pixel boxes (cx, cy, width, height)."""
    return box_features(boxes, use_size=True) @ coefficients


def leave_one_out(features, centers):
    residuals = []
    for index in range(len(centers)):
        train = np.arange(len(centers)) != index
        weights = np.linalg.lstsq(features[train], centers[train], rcond=None)[0]
        residuals.append(features[index] @ weights - centers[index])
    return np.asarray(residuals)


def samples(root):
    boxes, centers, identifiers = [], [], []
    for path in sorted(root.glob("*/sample.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        offset = sample["fruit_center_in_tcp_m"]
        paired = [frame for frame in sample["frames"] if frame["box"] and frame["tcp_in_base"]]
        if offset is None or not paired:
            continue
        boxes.append(np.median([
            frame["box"]["center_px"] + frame["box"]["size_px"] for frame in paired
        ], axis=0))
        centers.append(np.median([fruit_center(frame, offset) for frame in paired], axis=0))
        identifiers.append(path.parent.name)
    return np.asarray(boxes), np.asarray(centers), identifiers


def summarize(errors):
    absolute = np.abs(errors) * 100
    return {
        "mean_abs_xyz_cm": absolute.mean(axis=0).tolist(),
        "p95_abs_xyz_cm": np.quantile(absolute, 0.95, axis=0).tolist(),
        "max_abs_xyz_cm": absolute.max(axis=0).tolist(),
        "mean_3d_error_cm": float(np.linalg.norm(absolute, axis=1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DIRECTORY / "samples")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "box_position_map.json")
    args = parser.parse_args()

    boxes, centers, identifiers = samples(args.samples)
    if len(centers) < 5:
        parser.error("박스·TF·오프셋이 함께 저장된 지점이 5개 이상 필요합니다.")
    with_size = box_features(boxes, use_size=True)
    without_size = box_features(boxes, use_size=False)
    box_errors = leave_one_out(with_size, centers)
    baseline_errors = leave_one_out(without_size, centers)
    coefficients, _, rank, _ = np.linalg.lstsq(with_size, centers, rcond=None)
    if rank < with_size.shape[1]:
        parser.error("저장된 박스 변화만으로 좌표 변환의 계수를 구할 수 없습니다.")
    report = {
        "validation": "leave-one-location-out, using gripper-held fruit",
        "center_only": summarize(baseline_errors),
        "center_and_size": summarize(box_errors),
        "worst_base_x_sample": identifiers[int(np.argmax(np.abs(box_errors[:, 0])))],
    }
    write_json(args.output, {
        "base_frame": "openarm_body_link0",
        "image_size": [WIDTH, HEIGHT],
        "coefficients": coefficients.tolist(),
        "sample_count": len(centers),
        "sample_ids": identifiers,
        "sampled_bounds_m": [centers.min(axis=0).tolist(), centers.max(axis=0).tolist()],
        "validation": report,
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
