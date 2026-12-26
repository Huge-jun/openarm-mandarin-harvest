"""Run the trained RGB ACT policy using the project's three RGB cameras and the target box."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
import sys

# Support both direct execution and python -m from the repository root.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.3d_position"


from src.action_smoothing import ActionSmoother
from src.rgb_common import FPS, OUTPUT_ROOT, STATE_FEATURES, TASK, Cameras, observation
from src.target_box import TARGET_CHOICES, TargetBox


def main():
    parser = argparse.ArgumentParser(description="양팔 귤 따기 RGB ACT 추론")
    parser.add_argument("--policy", type=Path,
                        default=OUTPUT_ROOT / "checkpoints" / "last" / "pretrained_model")
    parser.add_argument("--target", choices=TARGET_CHOICES, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--position-map", type=Path, help="3D 확장 모델에 사용한 좌표 맵 JSON")
    parser.add_argument("--x-offset", type=float, default=-0.01,
                        help="3D 목표 좌표의 로봇 기준 X축 보정량(m, 기본값 -0.01)")
    parser.add_argument("--y-offset", type=float, default=-0.0026,
                        help="3D 목표 좌표의 로봇 기준 Y축 보정량(m, 기본값 -0.0026)")
    parser.add_argument("--z-offset", type=float, default=0.01,
                        help="3D 목표 좌표의 로봇 기준 Z축 보정량(m, 기본값 0.01)")
    parser.add_argument("--left-tcp-offset", type=float, nargs=3, default=(0.0, -0.01, 0.0),
                        metavar=("X", "Y", "Z"), help="왼팔 TCP 목표 위치 보정량(m)")
    parser.add_argument("--right-tcp-offset", type=float, nargs=3, default=(-0.02, 0.0, 0.0),
                        metavar=("X", "Y", "Z"), help="오른팔 TCP 목표 위치 보정량(m)")
    args = parser.parse_args()
    if not (args.policy / "config.json").is_file():
        parser.error(f"학습된 모델이 없습니다: {args.policy}")
    if args.position_map is None:
        parser.error("TCP 보정 추론에는 --position-map이 필요합니다.")

    import rclpy
    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors
    from rclpy.signals import SignalHandlerOptions

    from src.rgb_ros import RobotIO

    device = torch.device(args.device)
    config = PreTrainedConfig.from_pretrained(args.policy)
    state_feature = config.input_features.get("observation.state")
    position = None
    state_size = len(STATE_FEATURES)
    if args.position_map is not None:
        from .tcp_correction import TCPCorrection
        from .rgb_3d import POSITION_NAMES, TargetPosition

        position = TargetPosition(args.position_map, x_offset=args.x_offset,
                                  y_offset=args.y_offset, z_offset=args.z_offset)
        tcp_correction = TCPCorrection(position, args.left_tcp_offset, args.right_tcp_offset)
        state_size += len(POSITION_NAMES)
    if state_feature is None or tuple(state_feature.shape) != (state_size,):
        parser.error(f"이 실행 설정에는 {state_size}차원 상태 입력 모델이 필요합니다. --position-map 설정을 확인하세요.")
    config.device = str(device)
    policy = get_policy_class(config.type).from_pretrained(args.policy, config=config)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    with ExitStack() as stack:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.try_shutdown)
        robot = RobotIO(recording=False)
        stack.callback(robot.destroy_node)
        cameras = stack.enter_context(Cameras())
        try:
            input("리더 teleop을 종료한 뒤 Enter로 추론 시작, Ctrl+C로 종료: ")
            policy.reset()
            target = TargetBox(args.target)
            smoother = ActionSmoother()
            while True:
                started = time.monotonic()
                robot.receive()
                if robot.state is not None:
                    values = observation(robot.state, dict(cameras.read()), target)
                    if position is not None:
                        values["observation.state"] = position.extend(values["observation.state"])
                    action = predict_action(
                        values, policy, device, preprocessor, postprocessor,
                        use_amp=False, task=TASK, robot_type="openarm_v1",
                    )
                    corrected, failed = tcp_correction.correct(action.squeeze(0).cpu().numpy())
                    if failed:
                        robot.get_logger().warning(
                            f"TCP 보정 미수렴: {', '.join(failed)} (원래 ACT 목표 사용)",
                            throttle_duration_sec=1.0,
                        )
                    command = smoother.update(corrected, robot.state, time.monotonic())
                    robot.publish(command)
                time.sleep(max(0, 1 / FPS - (time.monotonic() - started)))
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
