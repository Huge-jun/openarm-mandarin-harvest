"""Calibrate a fixed camera and estimate the base-frame center of a 7 cm sphere."""

import argparse
import json
from pathlib import Path
import sys

# Support both direct execution and python -m from the repository root.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.3d_position"


import cv2
import numpy as np

from src.rgb_common import ROOT

DIRECTORY = ROOT / "data" / "mandarin_3d"


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    print(path)


def intrinsics(args):
    cols, rows = args.inner_corners
    board = np.zeros((cols * rows, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * args.square_m
    object_points, pixels = [], []
    image_size = None
    folders_used = set()
    for path in sorted(args.images.rglob("*.png")):
        if path.parent in folders_used:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(path)
        size = image.shape[::-1]
        if image_size is not None and size != image_size:
            raise ValueError("체커보드 이미지의 해상도가 서로 다릅니다.")
        found, corners = cv2.findChessboardCornersSB(image, (cols, rows))
        if found:
            image_size = size
            object_points.append(board)
            pixels.append(corners)
            if (path.parent / "sample.json").is_file():
                folders_used.add(path.parent)
    if not pixels:
        raise ValueError("체커보드 내부 코너를 검출한 이미지가 없습니다.")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, pixels, image_size, None, None)
    write_json(args.output, {
        "image_size": image_size, "camera_matrix": matrix.tolist(),
        "distortion": distortion.ravel().tolist(), "reprojection_rms_px": rms,
        "checkerboard_images": len(pixels),
    })


def fruit_center(frame, offset):
    tcp = frame["tcp_in_base"]
    quaternion = np.asarray(tcp["quaternion_xyzw"])
    quaternion = quaternion / np.linalg.norm(quaternion)
    axis = quaternion[:3]
    cross = 2 * np.cross(axis, offset)
    rotated = offset + quaternion[3] * cross + np.cross(axis, cross)
    return np.asarray(tcp["translation_m"]) + rotated


def extrinsics(args):
    calibration = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    centers, pixels = [], []
    for path in sorted(args.samples.glob("*/sample.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        offset = sample["fruit_center_in_tcp_m"]
        if offset is None:
            offset = args.tcp_offset_m
        if offset is None:
            raise ValueError(f"{path}: TCP 기준 귤 중심 오프셋이 필요합니다.")
        frames = [frame for frame in sample["frames"] if frame["box"] and frame["tcp_in_base"]]
        if frames:
            centers.append(np.mean([fruit_center(frame, offset) for frame in frames], axis=0))
            pixels.append(np.mean([frame["box"]["center_px"] for frame in frames], axis=0))
    points = np.asarray(centers, dtype=np.float64)
    image_points = np.asarray(pixels, dtype=np.float64)
    camera_matrix = np.asarray(calibration["camera_matrix"])
    distortion = np.asarray(calibration["distortion"])
    ok, rotation, translation = cv2.solvePnP(points, image_points, camera_matrix, distortion)
    if not ok:
        raise ValueError("카메라 외부 보정을 계산하지 못했습니다.")
    projected, _ = cv2.projectPoints(points, rotation, translation, camera_matrix, distortion)
    error = projected.reshape(-1, 2) - image_points
    calibration.update({
        "base_to_camera_rotation_vector": rotation.ravel().tolist(),
        "base_to_camera_translation_m": translation.ravel().tolist(),
        "sphere_diameter_m": 0.07,
        "used_samples": len(points),
        "reprojection_rms_px": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
    })
    write_json(args.output, calibration)


def estimate_base(box, calibration):
    x, y = box["center_px"]
    half_w, half_h = np.asarray(box["size_px"]) / 2
    edges = np.array([[x - half_w, y], [x + half_w, y],
                      [x, y - half_h], [x, y + half_h], [x, y]], dtype=np.float64)
    normalized = cv2.undistortPoints(
        edges, np.asarray(calibration["camera_matrix"]), np.asarray(calibration["distortion"]),
    ).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    dots = [rays[0] @ rays[1], rays[2] @ rays[3]]
    half_angle = np.arccos(np.clip(dots, -1, 1)).mean() / 2
    radius = calibration["sphere_diameter_m"] / 2
    center_camera = rays[4] * (radius / np.sin(half_angle))
    rotation, _ = cv2.Rodrigues(np.asarray(calibration["base_to_camera_rotation_vector"], dtype=np.float64))
    translation = np.asarray(calibration["base_to_camera_translation_m"])
    return rotation.T @ (center_camera - translation)


def validate(args):
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    estimates = [estimate_base(frame["box"], calibration)
                 for frame in sample["frames"] if frame["box"]]
    if not estimates:
        raise ValueError("저장된 프레임에 귤 박스가 없습니다.")
    estimate = np.median(estimates, axis=0)
    measured = np.asarray(args.actual_base_m)
    print(json.dumps({
        "estimated_base_m": estimate.tolist(),
        "actual_base_m": measured.tolist(),
        "signed_error_base_cm": ((estimate - measured) * 100).tolist(),
        "used_frames": len(estimates),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    lens = commands.add_parser("intrinsics")
    lens.add_argument("--images", type=Path, required=True)
    lens.add_argument("--inner-corners", type=int, nargs=2, required=True)
    lens.add_argument("--square-m", type=float, required=True)
    lens.add_argument("--output", type=Path, default=DIRECTORY / "intrinsics.json")
    lens.set_defaults(run=intrinsics)

    pose = commands.add_parser("extrinsics")
    pose.add_argument("--samples", type=Path, default=DIRECTORY / "samples")
    pose.add_argument("--intrinsics", type=Path, default=DIRECTORY / "intrinsics.json")
    pose.add_argument("--tcp-offset-m", type=float, nargs=3)
    pose.add_argument("--output", type=Path, default=DIRECTORY / "calibration.json")
    pose.set_defaults(run=extrinsics)

    evaluation = commands.add_parser("validate")
    evaluation.add_argument("--sample", type=Path, required=True)
    evaluation.add_argument("--actual-base-m", type=float, nargs=3, required=True)
    evaluation.add_argument("--calibration", type=Path, default=DIRECTORY / "calibration.json")
    evaluation.set_defaults(run=validate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
