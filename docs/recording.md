# 양팔 귤 따기 RGB ACT

탑뷰는 C920의 `/dev/v4l/by-id` 경로, 왼손과 오른손은 허브의 USB 포트별
`/dev/v4l/by-path` 경로를 사용한다. 카메라를 다른 허브 포트로 옮기면
`src/rgb_common.py`의 손목 카메라 경로를 갱신한다. 왼팔 8개·오른팔 8개의 자세 및
리더 명령을 기록한다.

```bash
cd ~/dev_ws/openarm-mandarin-harvest
source scripts/setup.bash
```

1. 양팔 리더 추종을 실행한다. 탑뷰 기준 목표 귤을 지정해
   `python record_rgb.py --target leftmost`를 실행한다. 귤 후보가 하나면 해당 후보를 사용한다.
2. Enter로 기록을 시작하고 Enter로 저장한다. `r` + Enter로 현재 기록을 취소하고
   `q` + Enter로 기록기를 종료한다. 시연은 `data/mandarin_rgb_box/`에 저장한다.
   `python record_rgb.py --target leftmost --episode-time-s 20 --reset-time-s 30 --num-episodes 20`을 실행하면
   첫 Enter 이후 최대 20초 기록과 30초 대기를 반복하고 이번 실행에서 20개를 저장한 뒤 종료한다.
   대기 중 Enter를 누르면 다음 에피소드를 바로 시작한다.
3. `python train_rgb.py --steps 10000 --batch-size 8`로 학습한다. 숫자는 실행 예시다.
   모델은 `outputs/mandarin_rgb_box/checkpoints/last/pretrained_model/`에 저장한다.
4. 팔로워의 위치 제어와 기존 명령 수신 노드를 실행한 상태에서 리더 명령 발행을
   종료한다. `python run_rgb.py --target leftmost`를 실행하고 Enter를 누르면 모델이
   양팔 명령을 보낸다. 종료는 Ctrl+C다.

카메라 세 대의 영상은 배경 마스킹이나 블러 없이 저장한다. 모델의 상태 입력은
관절·그리퍼 값 16개와 탑뷰 목표 박스 `(cx/W, cy/H, w/W, h/H)` 4개다.
출력은 양팔 명령 16개다. 에피소드 시작 때 지정한 기준으로 목표를 선택하고
이후에는 직전 박스와 겹치는 후보를 연결한다. 일치하는 박스가 없는 프레임은
`(0, 0, 0, 0)`으로 기록한다. 귤끼리 크게 겹치면 박스가 다른 대상으로 이동할 수 있다.

기록·추론 Python 코드는 ROS 메시지로 팔 제어기와 통신하며 프로젝트 바깥의
OpenArm Python 파일을 불러오지 않는다. 토픽은 `/joint_states`와
`/safety_filter/command`다.
