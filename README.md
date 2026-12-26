# OpenArm | 양팔 로봇의 귤 수확

여러 귤이 한 화면에 들어올 때 로봇이 어떤 귤을 집어야 할까요? 이 프로젝트는 탑뷰에서 선택한 귤의 위치와 크기를 양팔 관절 상태에 더해 ACT(Action Chunking Transformer) 정책에 전달합니다. 두 손목 카메라는 각 팔이 귤에 접근하는 과정을 촬영합니다.

![왼팔이 줄기를 잡고 오른팔이 귤을 아래로 당겨 수확하는 모습](docs/media/harvest.gif)

**최종 수확 시연** · [전체 영상 보기 또는 다운로드 · MP4](docs/media/harvest.mp4)

왼팔이 줄기를 고정하는 동안 오른팔이 귤을 잡아 아래로 당깁니다. GIF는 동작을 빠르게 볼 수 있도록 편집했습니다. 아래 MP4는 현장 소리를 제외하고 원래 재생 속도를 유지했습니다.

**시스템 아키텍처 설계 · 박태준**

탑뷰에서 선택한 목표와 두 손목 영상, 양팔 관절 상태를 ACT 정책에 전달하고 출력 명령을 ROS 2 제어기로 보내는 구조를 설계했습니다.

## 시연 위치가 달라졌을 때

첫 실험에서는 나무 모형 세 개에서 귤 위치 네 곳을 골라 각 위치에서 20회씩 시연했습니다. 아래 두 영상은 같은 초기 모델이 익숙한 위치와 처음 보는 나무에서 어떻게 움직였는지 보여 줍니다.

| 시연에 사용한 위치 | 새로운 나무에서의 실패 |
|---|---|
| [초기 모델 수확 영상](docs/media/training-position.mp4) | [초기 모델 실패 영상](docs/media/first-miss.mp4) |
| 그리퍼가 귤을 잡아 아래로 당깁니다. | 그리퍼가 귤 근처까지 접근하지만 귤은 가지에 남습니다. |

![초기 모델이 귤을 놓치는 장면](docs/media/first-miss.gif)

### 거리 오차를 줄이기 위한 실험

초기 시연에서 귤과 로봇 사이의 거리가 비슷했습니다. 영상 속 귤의 크기만으로 깊이 차이를 학습하기 어려웠을 가능성을 검토하기 위해, 오른쪽 그리퍼로 귤을 여러 방향으로 움직이며 영상 속 경계 상자와 로봇 끝단의 좌표를 함께 기록했습니다.

| 기준 위치 | 화면 왼쪽 위 | 화면 아래 | 화면 오른쪽 |
|---|---|---|---|
| ![좌표 샘플 1](docs/media/sample-01.png) | ![좌표 샘플 2](docs/media/sample-02.png) | ![좌표 샘플 3](docs/media/sample-03.png) | ![좌표 샘플 4](docs/media/sample-04.png) |

이 대응 관계로 귤의 3차원 위치를 추정하고 기존 시연에 양팔 끝단과 귤 사이의 상대 좌표를 추가했습니다. [3D 실험 코드](experiments/3d_position/)에서 변환 과정을 확인할 수 있습니다.

**추가 시연** · [귤을 놓친 장면](docs/media/near-miss.mp4) · [수확에 성공한 장면](docs/media/success.mp4)

각 영상은 개별 시도입니다. 영상만으로 모델별 성공률을 비교하거나 특정 보정 방식이 성공 원인이라고 단정할 수 없습니다.

## 탑뷰에서 목표 귤 찾기

![탑뷰에서 검출한 귤 두 개의 윤곽과 경계 상자](docs/detection.png)

## 로봇 없이 귤 검출하기

저장소 최상위 폴더에서 실행합니다. 데모에는 ROS 2나 학습된 모델이 필요하지 않습니다.

```bash
python -m pip install numpy opencv-python
python demo.py
```

[샘플 사진](docs/top.png)에서 HSV 색상 범위로 후보를 찾고 면적이 큰 순서로 두 개를 선택합니다. 출력은 왼쪽 위 좌표와 폭·높이이며 단위는 픽셀입니다.

```text
x, y, width, height = (385, 99, 102, 105)
x, y, width, height = (356, 189, 126, 104)
```

위 사진은 별도로 저장한 검출 예시입니다. 실제 추적에서는 직전 상자와 겹치는 후보를 연결합니다. 조명이 달라지거나 귤이 겹치면 대상을 놓칠 수 있습니다.

## 코드 구성

| 경로 | 역할 |
|---|---|
| [demo.py](demo.py) | 샘플 사진에서 귤 검출 |
| [record_rgb.py](record_rgb.py) | 카메라 3대의 영상, 양팔 상태와 리더 명령 기록 |
| [train_rgb.py](train_rgb.py) | LeRobot ACT 학습 |
| [run_rgb.py](run_rgb.py) | 목표 귤 선택과 양팔 정책 추론 |
| [src/target_box.py](src/target_box.py) | OpenCV 기반 후보 검출과 추적 |
| [src/rgb_common.py](src/rgb_common.py) | 장치 경로, 관절 순서, 데이터 경로와 입력 형식 |
| [src/rgb_ros.py](src/rgb_ros.py) | ROS 2 관절 상태 수신과 명령 발행 |
| [src/action_smoothing.py](src/action_smoothing.py) | 관절 명령의 속도 및 가속도 제한 |
| [experiments/3d_position/](experiments/3d_position/) | 좌표 추정, 데이터셋 확장과 로봇 끝단 보정 |
| [scripts/](scripts/) | ROS 2 환경 설정 및 외부 CAN·모터 점검 스크립트 연결 |
| [docs/](docs/) | 시연 영상, 좌표 수집 사진과 기록 절차 |

## 시연 수집과 학습

실험 환경은 Linux, ROS 2 Jazzy, OpenArm 제어 워크스페이스와 카메라 3대를 사용합니다. 저장소와 edu_openarm을 같은 상위 폴더에 두고 [환경 스크립트](scripts/setup.bash)의 가상 환경 및 워크스페이스 경로를 확인하세요. 탑뷰 카메라 ID는 예시 값이므로 실제 장치에 맞춰 [카메라 설정](src/rgb_common.py)을 수정해야 합니다.

[requirements.txt](requirements.txt)는 Python 의존성 목록입니다. 버전은 고정하지 않았습니다. 기존 실험 환경과 호환되는 LeRobot API가 필요하며 ROS 2 패키지와 Tk는 별도로 준비합니다.

```bash
source scripts/setup.bash
python -m pip install -r requirements.txt
python record_rgb.py --target leftmost
python train_rgb.py --steps 10000 --batch-size 8
```

녹화와 학습은 순서대로 진행합니다. 기본 녹화 위치는 `data/mandarin_rgb_box/`, 학습 결과는 `outputs/mandarin_rgb_box/`입니다. 로컬 최종 데이터셋 `mandarin_rgb_box_final`에는 시연 80회, 27,967프레임이 기록돼 있습니다. 이 별도 데이터셋과 가중치는 저장소에 포함하지 않습니다.

[기록 및 제어 절차](docs/recording.md)에 따라 팔로워 설정과 명령 발행 노드를 확인한 뒤 추론을 시작합니다. 실제 장비에서 Enter를 누르면 양팔 명령이 발행됩니다.

```bash
python run_rgb.py --target leftmost
```

기본 모델 경로는 `outputs/mandarin_rgb_box/checkpoints/last/pretrained_model/`입니다. 다른 체크포인트는 `--policy`로 지정합니다.

## 3D 좌표 실험

| 모델 | 영상 외 상태 입력 | 실행 옵션 |
|---|---|---|
| 기본 RGB 및 최종 모델 | 양팔 관절·그리퍼 16개 + 정규화된 목표 상자 4개 | 20차원 모델 사용 |
| 3D 확장 | 기본 20개 + 양팔 끝단에서 목표까지의 상대 좌표 6개 | 26차원 모델과 `--position-map` 지정 |

1. [샘플 수집](experiments/3d_position/sample_mandarin.py)과 [카메라 보정](experiments/3d_position/calibrate_mandarin.py)을 거쳐 [좌표 맵](experiments/3d_position/fit_mandarin_map.py)을 구합니다.
2. [3D 변환](experiments/3d_position/rgb_3d.py)은 같은 폴더의 [기구학 설정](experiments/3d_position/tcp_kinematics.json)을 읽습니다. [데이터 확장](experiments/3d_position/extend_rgb_3d_dataset.py)은 기본적으로 data/mandarin_rgb_box_final을 읽어 data/mandarin_rgb_box_3d를 만듭니다.
3. [TCP 보정 추론](experiments/3d_position/run_rgb_tcp.py)은 [끝단 보정 코드](experiments/3d_position/tcp_correction.py)와 외부 관절 제한 설정 `../edu_openarm/src/openarm_safety/config/safety_filter.yaml`을 사용합니다.

다음 명령으로 실험 옵션을 확인할 수 있습니다.

```bash
python experiments/3d_position/fit_mandarin_map.py --help
python experiments/3d_position/run_rgb_tcp.py --help
```

3D 추론에는 실험 환경에서 만든 `data/mandarin_3d/box_position_map.json`과 해당 맵으로 학습한 정책이 필요합니다.
