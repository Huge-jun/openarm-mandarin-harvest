"""Record operator-controlled, dual-arm RGB demonstration episodes."""

import argparse
from contextlib import ExitStack
import math
import multiprocessing
from pathlib import Path
import queue
import sys
import threading
import time

from src.rgb_common import (
    DATASET_ROOT, FPS, REPO_ID, TASK, Cameras, features, observation,
)

from src.target_box import TARGET_CHOICES, TargetBox


def terminal_commands(commands):
    for line in sys.stdin:
        commands.put(line.strip().lower())
    commands.put("q")


def main():
    parser = argparse.ArgumentParser(description="양팔 귤 따기 RGB 시연 기록")
    parser.add_argument("--target", choices=TARGET_CHOICES, required=True)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT, help="LeRobot 데이터셋 폴더")
    parser.add_argument("--episode-time-s", type=float, help="에피소드 최대 기록 시간(초)")
    parser.add_argument("--reset-time-s", type=float, default=0, help="에피소드 사이 대기 시간(초)")
    parser.add_argument("--num-episodes", type=int, help="이 실행에서 저장할 에피소드 수")
    args = parser.parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    if args.episode_time_s is not None and (
        not math.isfinite(args.episode_time_s) or args.episode_time_s <= 0
    ):
        parser.error("--episode-time-s에는 양수를 지정하세요.")
    if not math.isfinite(args.reset_time_s) or args.reset_time_s < 0:
        parser.error("--reset-time-s에는 0 이상의 값을 지정하세요.")
    if args.num_episodes is not None and args.num_episodes < 1:
        parser.error("--num-episodes에는 양의 정수를 지정하세요.")

    import rclpy
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset
    from src.rgb_ros import RobotIO

    multiprocessing.set_start_method("spawn")
    commands = queue.SimpleQueue()
    threading.Thread(target=terminal_commands, args=(commands,), daemon=True).start()

    with ExitStack() as stack:
        from rclpy.signals import SignalHandlerOptions

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.try_shutdown)
        robot = RobotIO(recording=True)
        stack.callback(robot.destroy_node)
        cameras = stack.enter_context(Cameras())
        encoder = RGBEncoderConfig(g=10, crf=30)
        if dataset_root.exists():
            dataset = LeRobotDataset.resume(
                REPO_ID, root=dataset_root, image_writer_threads=6, rgb_encoder=encoder,
            )
        else:
            dataset = LeRobotDataset.create(
                REPO_ID, FPS, features(), root=dataset_root, robot_type="openarm_v1",
                image_writer_threads=6, rgb_encoder=encoder,
            )

        recording = False
        episode_started = None
        next_episode_at = None
        saved = 0
        print(f"저장 경로 {dataset_root} (기존 에피소드 {dataset.meta.total_episodes}개)")
        print("Enter: 기록 시작/저장 또는 대기 건너뛰기 | r + Enter: 현재 기록 취소 | q + Enter: 끝내기")
        try:
            while True:
                started = time.monotonic()
                robot.receive()
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    command = None
                if command == "q":
                    break
                if command == "r" and recording:
                    dataset.clear_episode_buffer()
                    recording = False
                    print("현재 기록을 취소했습니다.")
                timed_out = (
                    args.episode_time_s is not None and episode_started is not None
                    and started - episode_started >= args.episode_time_s
                )
                if recording and (command == "" or timed_out):
                    recording = False
                    if dataset.has_pending_frames():
                        dataset.save_episode()
                        saved += 1
                        print(f"이번 실행에서 {saved}개 저장 완료 (데이터셋 총 {dataset.meta.total_episodes}개)")
                        if saved == args.num_episodes:
                            break
                        if args.episode_time_s is not None:
                            next_episode_at = time.monotonic() + args.reset_time_s
                            print(f"다음 기록까지 {args.reset_time_s:g}초 대기합니다. Enter로 건너뜁니다.")
                elif not recording and (
                    command == ""
                    or (next_episode_at is not None and started >= next_episode_at)
                ):
                    next_episode_at = None
                    episode_started = None
                    target = TargetBox(args.target)
                    recording = True
                    print("기록 중. 양팔의 자세와 리더 명령이 모두 들어오면 프레임을 저장합니다.")

                if recording and robot.state is not None and robot.action is not None:
                    if episode_started is None:
                        episode_started = started
                    dataset.add_frame({
                        **observation(robot.state, dict(cameras.read()), target),
                        "action": robot.action,
                        "task": TASK,
                    })
                time.sleep(max(0, 1 / FPS - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            try:
                if dataset.has_pending_frames():
                    dataset.clear_episode_buffer()
            finally:
                dataset.finalize()


if __name__ == "__main__":
    main()
