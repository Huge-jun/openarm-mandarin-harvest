"""Velocity and acceleration limits for RGB policy position commands."""

import numpy as np

from src.rgb_common import FPS, JOINTS


class ActionSmoother:
    def __init__(self):
        gripper = np.array(["finger" in name for name in JOINTS])
        self.max_velocity = np.where(gripper, 0.04, 0.3)
        self.max_acceleration = np.where(gripper, 0.3, 2.0)
        self.position = None
        self.velocity = np.zeros(len(JOINTS))
        self.timestamp = None
        self.period = 1 / FPS

    def update(self, target, measured, now):
        target = np.asarray(target, dtype=np.float64)
        measured = np.asarray(measured, dtype=np.float64)
        if target.shape != self.velocity.shape or measured.shape != self.velocity.shape:
            raise ValueError("모터 명령과 실제 자세는 16차원이어야 합니다.")
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(measured)):
            raise ValueError("유효하지 않은 모터 위치입니다.")

        if self.timestamp is None or now - self.timestamp >= 0.3:
            self.position = measured.copy()
            self.velocity.fill(0)
            dt = self.period
        else:
            dt = min(now - self.timestamp, self.period)
            if dt <= 0:
                return self.position.copy()
        self.timestamp = now

        error = target - self.position
        # 근접할 때 감속해 목표 주변의 진동을 줄인다.
        braking_speed = np.sqrt(2 * self.max_acceleration * np.abs(error))
        desired_velocity = np.sign(error) * np.minimum(
            np.minimum(np.abs(error) / dt, braking_speed), self.max_velocity,
        )
        max_delta_velocity = self.max_acceleration * dt
        self.velocity += np.clip(
            desired_velocity - self.velocity, -max_delta_velocity, max_delta_velocity,
        )
        self.position += self.velocity * dt
        return self.position.copy()
