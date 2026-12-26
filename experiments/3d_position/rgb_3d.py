"""Shared conversion from RGB box and arm state to TCP-relative coordinates."""

import json
from pathlib import Path

import numpy as np

from .fit_mandarin_map import predict_base
from src.rgb_common import HEIGHT, JOINTS, ROOT, WIDTH

MAP_PATH = ROOT / "data/mandarin_3d/box_position_map.json"
KINEMATICS_PATH = Path(__file__).with_name("tcp_kinematics.json")
POSITION_NAMES = [f"target_{side}_tcp_{axis}_m" for side in ("left", "right") for axis in "xyz"]


def axis_rotation(axis, angle):
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.asarray(angle)[..., None, None]
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


class TargetPosition:
    def __init__(self, path=MAP_PATH, *, x_offset=0.0, y_offset=0.0, z_offset=0.0):
        self.x_offset = x_offset
        self.y_offset = y_offset
        self.z_offset = z_offset
        mapping = json.loads(Path(path).read_text(encoding="utf-8"))
        if mapping["base_frame"] != "openarm_body_link0" or mapping["image_size"] != [WIDTH, HEIGHT]:
            raise ValueError("좌표 맵의 기준 프레임 또는 해상도가 다릅니다.")
        self.coefficients = np.asarray(mapping["coefficients"])
        chains = json.loads(KINEMATICS_PATH.read_text(encoding="utf-8"))
        self.chains = {}
        for side, chain in chains.items():
            compiled = []
            for joint in chain:
                roll, pitch, yaw = joint["rpy"]
                rotation = (axis_rotation([0, 0, 1], yaw) @ axis_rotation([0, 1, 0], pitch)
                            @ axis_rotation([1, 0, 0], roll))
                index = None if joint["type"] == "fixed" else JOINTS.index(joint["name"])
                compiled.append((np.asarray(joint["xyz"]), rotation, index, joint.get("axis")))
            self.chains[side] = compiled

    def tcp(self, side, state):
        rotation = np.broadcast_to(np.eye(3), (len(state), 3, 3))
        translation = np.zeros((len(state), 3))
        for xyz, origin, index, axis in self.chains[side]:
            translation += (rotation @ xyz[:, None])[..., 0]
            rotation = rotation @ origin
            if index is not None:
                rotation = rotation @ axis_rotation(axis, state[:, index])
        return translation, rotation

    def extend(self, state):
        state = np.asarray(state, dtype=np.float32)
        batch = np.atleast_2d(state)
        boxes = batch[:, -4:] * [WIDTH, HEIGHT, WIDTH, HEIGHT]
        detected = np.all(boxes[:, 2:] > 0, axis=1)
        targets = np.zeros((len(batch), 6), dtype=np.float32)
        joints = batch[detected]
        if len(joints):
            centers = predict_base(boxes[detected], self.coefficients)
            centers[:, 0] += self.x_offset
            centers[:, 1] += self.y_offset
            centers[:, 2] += self.z_offset
            for index, side in enumerate(("left", "right")):
                translation, rotation = self.tcp(side, joints)
                relative = (rotation.transpose(0, 2, 1) @ (centers - translation)[..., None])[..., 0]
                targets[detected, 3 * index:3 * index + 3] = relative
        values = np.concatenate((batch, targets), axis=1)
        return values[0] if state.ndim == 1 else values
