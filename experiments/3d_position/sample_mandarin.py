"""Show the top camera and save operator-selected mandarin calibration samples."""

import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import sys

# Support both direct execution and python -m from the repository root.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.3d_position"

import json
import threading
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener

from src.rgb_common import FPS, JOINTS, ROOT, STATE_TOPIC, Cameras
from src.target_box import mandarin_contours

BASE_FRAME = "openarm_body_link0"
TCP_FRAME = "openarm_right_hand_tcp"
RIGHT_JOINTS = JOINTS[8:]
FRAMES_PER_SAMPLE = 5
ORANGE_HUE_MAX = 22


def mandarin_box(rgb, selection):
    contours = mandarin_contours(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), hue_max=ORANGE_HUE_MAX)
    boxes = [cv2.boundingRect(contour) for contour in contours]
    if not boxes:
        return None
    if selection == "leftmost":
        return min(boxes, key=lambda box: box[0] + box[2] / 2)
    return boxes[0]


def transform_record(transform):
    translation = transform.transform.translation
    rotation = transform.transform.rotation
    return {
        "stamp_ns": Time.from_msg(transform.header.stamp).nanoseconds,
        "translation_m": [translation.x, translation.y, translation.z],
        "quaternion_xyzw": [rotation.x, rotation.y, rotation.z, rotation.w],
    }


class RobotState:
    def __init__(self, node):
        self.node = node
        self.tf = Buffer(node=node)
        self.listener = TransformListener(self.tf, node)
        self.joints = deque(maxlen=512)
        self.lock = threading.Lock()
        self.subscription = node.create_subscription(JointState, STATE_TOPIC, self.on_joints, 10)

    def on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions for name in RIGHT_JOINTS):
            stamp = Time.from_msg(msg.header.stamp).nanoseconds or self.node.get_clock().now().nanoseconds
            with self.lock:
                self.joints.append((stamp, [positions[name] for name in RIGHT_JOINTS]))

    def tcp_at(self, stamp=None):
        try:
            transform = self.tf.lookup_transform(
                BASE_FRAME, TCP_FRAME,
                Time() if stamp is None else Time(nanoseconds=stamp),
            )
        except TransformException:
            return None
        return transform_record(transform)

    def joints_at(self, stamp):
        with self.lock:
            pair = min(self.joints, key=lambda sample: abs(sample[0] - stamp), default=None)
        if pair is not None:
            joint_stamp, positions = pair
            return {"stamp_ns": joint_stamp, "position": positions}
        return None


def write_sample(output, frames, robot, offset):
    sample_dir = output / str(time.time_ns())
    sample_dir.mkdir(parents=True)
    records = []
    for index, (stamp, rgb, box) in enumerate(frames):
        filename = f"{index:02d}.png"
        if not cv2.imwrite(str(sample_dir / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"이미지 저장 실패: {sample_dir / filename}")
        box_record = None
        if box is not None:
            x, y, width, height = box
            box_record = {"center_px": [x + width / 2, y + height / 2],
                          "size_px": [width, height]}
        records.append({
            "image": filename, "camera_stamp_ns": stamp, "box": box_record,
            "joint_state": robot.joints_at(stamp), "tcp_in_base": robot.tcp_at(stamp),
        })
    (sample_dir / "sample.json").write_text(json.dumps({
        "diameter_m": 0.07, "base_frame": BASE_FRAME, "tcp_frame": TCP_FRAME,
        "right_joint_names": RIGHT_JOINTS, "fruit_center_in_tcp_m": offset,
        "frames": records,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sample_dir


class Preview:
    def __init__(self, window, camera, robot, args):
        self.window, self.camera, self.robot, self.args = window, camera, robot, args
        self.frames = deque(maxlen=FRAMES_PER_SAMPLE)
        self.last_timestamp = None
        self.saved = 0
        window.title("OpenArm 탑뷰 귤 샘플링")
        self.image = tk.Label(window)
        self.image.pack()
        self.status = tk.StringVar(window)
        self.saved_status = tk.StringVar(window, value="저장 0회")
        tk.Label(window, textvariable=self.status, justify="left").pack(anchor="w")
        tk.Label(window, textvariable=self.saved_status).pack(anchor="w")
        save_button = tk.Button(window, text="샘플 저장 (Space)", command=self.save)
        save_button.pack()
        save_button.bind("<space>", self.on_space)
        window.bind("<space>", self.on_space)
        self.refresh()

    def on_space(self, _event):
        self.save()
        return "break"

    def refresh(self):
        with self.camera.frame_lock:
            rgb, capture = self.camera.latest_frame, self.camera.latest_timestamp
        if rgb is not None and capture != self.last_timestamp:
            received = self.robot.node.get_clock().now().nanoseconds
            stamp = received - round((time.perf_counter() - capture) * 1e9)
            box = mandarin_box(rgb, self.args.target)
            self.frames.append((stamp, rgb, box))
            self.last_timestamp = capture
            display = rgb.copy()
            box_text = "박스 검출 없음"
            if box is not None:
                x, y, width, height = box
                cv2.rectangle(display, (x, y), (x + width - 1, y + height - 1), (0, 225, 255), 2)
                cv2.circle(display, (x + width // 2, y + height // 2), 3, (0, 225, 255), -1)
                box_text = f"중심 {x + width / 2:.1f}, {y + height / 2:.1f} px | 크기 {width} × {height} px"
            self.photo = ImageTk.PhotoImage(Image.fromarray(display))
            self.image.configure(image=self.photo)
            tcp = self.robot.tcp_at()
            tcp_text = "오른쪽 TCP TF 대기 중"
            if tcp is not None:
                tcp_text = "오른쪽 TCP (m) " + ", ".join(f"{v:.3f}" for v in tcp["translation_m"])
            self.status.set(f"{box_text}\n{tcp_text}")
        self.window.after(round(1000 / FPS), self.refresh)

    def save(self):
        if not self.frames:
            self.saved_status.set("아직 표시할 프레임이 없습니다.")
            return
        path = write_sample(self.args.output, list(self.frames), self.robot, self.args.tcp_offset_m)
        self.saved += 1
        self.saved_status.set(f"저장 {self.saved}회 | {path.name}")
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description="탑뷰를 보면서 귤 3D 보정 샘플을 수동 저장")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "mandarin_3d" / "samples")
    parser.add_argument("--target", choices=("single", "leftmost"), default="single",
                        help="single은 화면에서 가장 큰 귤 후보")
    parser.add_argument("--tcp-offset-m", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="오른쪽 TCP 기준 귤 중심 오프셋 (m)")
    args = parser.parse_args()

    with ExitStack() as stack:
        rclpy.init()
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node("mandarin_3d_sampler")
        stack.callback(node.destroy_node)
        robot = RobotState(node)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        worker = threading.Thread(target=executor.spin)
        worker.start()
        stack.callback(worker.join)
        stack.callback(executor.shutdown)
        cameras = stack.enter_context(Cameras(names=("top",)))
        window = tk.Tk()
        preview = Preview(window, cameras.devices["top"], robot, args)
        window.mainloop()


if __name__ == "__main__":
    main()
