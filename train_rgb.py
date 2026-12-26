"""Train the local three-camera, dual-arm RGB ACT policy."""

import argparse
import sys

from src.rgb_common import DATASET_ROOT, OUTPUT_ROOT, REPO_ID


def main():
    parser = argparse.ArgumentParser(description="귤 따기 RGB ACT 학습")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not (DATASET_ROOT / "meta" / "info.json").is_file():
        parser.error("시연 데이터가 없습니다. record_rgb.py에서 에피소드를 먼저 저장하세요.")

    from lerobot.scripts.lerobot_train import main as train

    sys.argv = [
        sys.argv[0], f"--dataset.repo_id={REPO_ID}", f"--dataset.root={DATASET_ROOT}",
        "--policy.type=act", f"--policy.device={args.device}", "--policy.push_to_hub=false",
        f"--output_dir={OUTPUT_ROOT}", f"--steps={args.steps}", f"--batch_size={args.batch_size}",
    ]
    train()


if __name__ == "__main__":
    main()
