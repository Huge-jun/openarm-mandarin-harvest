"""Shared RGB observations for dual-arm demonstration recording and ACT inference."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = {
    "top": "/dev/v4l/by-id/usb-CAMERA_ID-video-index0",
    "left_wrist": "/dev/v4l/by-path/pci-0000:06:00.3-usb-0:1.1:1.0-video-index0",
    "right_wrist": "/dev/v4l/by-path/pci-0000:06:00.3-usb-0:1.2:1.0-video-index0",
}
WIDTH, HEIGHT = 640, 480
FPS = 15
REPO_ID = "local/openarm_mandarin_rgb_box"
DATASET_ROOT = ROOT / "data" / "mandarin_rgb_box"
OUTPUT_ROOT = ROOT / "outputs" / "mandarin_rgb_box"
TASK = "Pick a mandarin from the tree."
STATE_TOPIC = "/joint_states"
COMMAND_TOPIC = "/safety_filter/command"
JOINTS = [
    name for arm in ("left", "right")
    for name in [*(f"openarm_{arm}_joint{i}" for i in range(1, 8)),
                 f"openarm_{arm}_finger_joint1"]
]

BOX_FEATURES = ["target_cx", "target_cy", "target_width", "target_height"]
STATE_FEATURES = JOINTS + BOX_FEATURES


def observation(state, images, target):
    return {
        "observation.state": np.concatenate((state, target.read(images["top"]))),
        **{image_key(name): image for name, image in images.items()},
    }


def image_key(name):
    return f"observation.images.{name}"


def features():
    joints = {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS}
    return {
        "observation.state": {"dtype": "float32", "shape": (len(STATE_FEATURES),),
                              "names": STATE_FEATURES},
        "action": joints.copy(),
        **{
            image_key(name): {
                "dtype": "video",
                "shape": (HEIGHT, WIDTH, 3),
                "names": ["height", "width", "channels"],
            }
            for name in CAMERAS
        },
    }


def joint_vector(message):
    positions = dict(zip(message.name, message.position, strict=True))
    if all(name in positions for name in JOINTS):
        return np.asarray([positions[name] for name in JOINTS], dtype=np.float32)
    return None


class Cameras:
    def __init__(self, names=CAMERAS):
        self.names = names
        self.devices = {}

    def __enter__(self):
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

        try:
            for name in self.names:
                path = CAMERAS[name]
                camera = OpenCVCamera(OpenCVCameraConfig(
                    index_or_path=path, width=WIDTH, height=HEIGHT, fourcc="YUYV",
                    fps=FPS if name == "top" else 25,
                ))
                self.devices[name] = camera
                camera.connect()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        for camera in self.devices.values():
            if camera.is_connected:
                camera.disconnect()

    def read(self):
        for name, camera in self.devices.items():
            yield name, camera.read_latest(max_age_ms=float("inf"))
