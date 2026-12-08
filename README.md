# dVRK Si 스테레오 구체 깊이 영상

100-mm 동적 구체의 좌우 영상 1,331쌍으로 OpenCV StereoSGBM 깊이맵을 재현하는 폴더입니다. 결과를 먼저 보려면 `examples/sphere_middle_depth_h264.mp4`를 여세요. 원본 좌안·구체 박스 및 측정 위치와 대조하려면 같은 폴더의 3패널 영상을 여세요.

## 실행

아래 명령은 Linux에서 이 README가 있는 폴더를 기준으로 실행합니다. Python 3.12.9, OpenCV 4.11.0, FFmpeg 6.1.1에서 확인했습니다. CPU로 실행하며, H.264 영상을 쓰기 위해 시스템의 FFmpeg에 libx264 인코더가 있어야 합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 opencv-python==4.11.0.86
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264
python -B render_sphere.py
```

`outputs/`에 가운데 패널 영상(`sphere_middle_depth_h264.mp4`, 960×620), 3패널 영상(`sphere_box_and_roi_3panel_h264.mp4`, 2880×620), 대표 4프레임(`sphere_3panel_samples.png`)이 생성됩니다. 영상은 30 FPS, 44.37초입니다. 다시 실행할 때는 `python -B render_sphere.py --output outputs_run2`로 별도 폴더를 지정하세요.

## 파일 구성

폴더 전체를 함께 복사하면 다른 컴퓨터에서도 같은 상대경로로 입력을 찾습니다.

```text
sphere_depth_handoff/
├── README.md
├── render_sphere.py                     구체 영상 전용 실행 파일
├── examples/                            바로 재생할 수 있는 결과 영상
│   ├── sphere_middle_depth_h264.mp4      가운데 깊이 패널, 제목 및 mm 컬러바
│   └── sphere_box_and_roi_3panel_h264.mp4  좌안·깊이·측정 위치를 함께 보여 주는 원본 결과
├── inputs/drive_followup/sphere/100-mm/
│   ├── left_0000.mp4                     원본 좌안 영상
│   └── right_0000.mp4                    같은 프레임 순서의 원본 우안 영상
└── results/
    ├── instrument00_depth_b5p804/
    │   └── calibration_b5p804.json       좌우 카메라 보정 및 정렬 행렬, 기선 길이
    ├── 261201_triangulation_vs_fs/
    │   ├── geometry.py                   보정값 일관성 확인, 정렬 좌표계 정의
    │   ├── contours.py                   정렬된 윤곽 좌표를 실루엣 마스크로 복원
    │   └── task2_dynamic/100-mm/
    │       └── contours.npz              이 영상 전용 윤곽 좌표(xy)와 프레임 경계 인덱스(starts)
    ├── 261202_realtime_local_depth/
    │   ├── realtime_depth.py             좌우 정렬, 밝기 정규화, 블러, SGBM 설정
    │   └── survey.py                     동기 프레임 읽기, 윤곽 캐시 로드, 보정 초기화
    ├── 261202_tool_sphere_joint_eval/
    │   ├── architectures.py              기존 깊이 추출 구조 비교 모듈, 위치 규칙 로드
    │   ├── quadrants.py                  구체 중심에서 좌하단 경계 및 측정점 탐색
    │   └── selected.json                 기존 실험에서 선택한 좌하단 경계 안쪽 10 px 규칙
    ├── 261202_patch_bias_and_margin/
    │   └── margin_benchmark.py           원래 렌더러가 불러오는 마진 비교 모듈
    └── 261202_meeting_visuals/
        └── make_visuals.py               movie(), box_depth(), depth_colors() 및 패널 조립
```

## 가운데 패널 읽기

1. 좌우 프레임을 보정 파일로 정렬하고 960×540으로 줄입니다. 저장된 구체 윤곽에서 매 프레임의 외접 사각형을 구합니다. YOLO 가중치는 사용하지 않습니다.
2. 밝기·대비 정렬과 3×3 블러를 적용한 뒤, 박스 왼쪽 208 px·나머지 방향 24 px까지 포함한 좌우 크롭에서 SGBM을 계산합니다. 왼쪽 여백은 192 px 시차 탐색에 사용합니다.
3. 유효 시차를 `Z_mm = 871.465703 × 5.804 / d_px`로 변환해 박스 안에 표시합니다. 색 범위는 영상 전체에서 80~160 mm로 고정합니다. 박스 밖의 검정은 표시 마스크이고, 박스 안의 검정은 시차 결측입니다. MP4 색상은 시각화용이며 수치 분석에는 `box_depth()`가 반환하는 시차 배열을 사용하세요.

같은 영상으로 색 범위나 매칭 방식을 비교할 때는 제공된 윤곽 캐시를 그대로 쓸 수 있습니다. 다른 영상을 넣을 때는 새 프레임 순서에 맞는 정렬 좌표계의 윤곽 또는 박스와 해당 촬영 장비의 보정이 필요합니다.
