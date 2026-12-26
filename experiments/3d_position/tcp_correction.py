"""Correct the policy's predicted TCP positions in the robot base frame."""

from src.rgb_common import ROOT

import numpy as np
import yaml


LIMITS_PATH = (ROOT.parent / "edu_openarm/src/openarm_safety"
               / "config/safety_filter.yaml")


class TCPCorrection:
    def __init__(self, kinematics, left_offset, right_offset):
        self.kinematics = kinematics
        self.offsets = {"left": np.asarray(left_offset), "right": np.asarray(right_offset)}
        params = yaml.safe_load(LIMITS_PATH.read_text())["safety_filter"]["ros__parameters"]
        self.limits = {
            side: np.deg2rad(params[side]["joint_limits_deg"]).reshape(7, 2)
            for side in self.offsets
        }

    def correct(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (16,) or not np.all(np.isfinite(action)):
            raise ValueError("유효한 16차원 모터 명령이 필요합니다.")
        result = action.copy()
        failed = []
        for side, start in (("left", 0), ("right", 8)):
            offset = self.offsets[side]
            if not np.any(offset):
                continue
            joints = slice(start, start + 7)
            low, high = self.limits[side].T
            seed = action.copy()
            seed[joints] = np.clip(seed[joints], low, high)
            p, r = self.kinematics.tcp(side, seed[None])
            goal = p[0] + offset
            rotation = r[0]
            q = seed.copy()
            # A damped least-squares step preserves position and orientation.
            for _ in range(20):
                batch = np.repeat(q[None], 8, axis=0)
                batch[1:, joints] += np.eye(7) * 1e-5
                p, r = self.kinematics.tcp(side, batch)
                pos_error = goal - p[0]
                rot_error = rotation - r[0]
                if np.linalg.norm(pos_error) <= 0.0005 and np.linalg.norm(rot_error) <= 0.005:
                    result[joints] = q[joints]
                    break
                error = np.concatenate((pos_error, 0.15 * rot_error.ravel()))
                jacobian = np.concatenate(((p[1:] - p[0]) / 1e-5,
                                           0.15 * (r[1:] - r[0]).reshape(7, 9) / 1e-5), axis=1).T
                step = np.linalg.solve(jacobian.T @ jacobian + 1e-5 * np.eye(7),
                                       jacobian.T @ error)
                q[joints] = np.clip(q[joints] + np.clip(step, -0.08, 0.08), low, high)
            else:
                failed.append(side)
        return result, failed
