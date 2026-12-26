# aruco_explorer

TurtleBot4가 자율 탐색하며 ArUco 마커 3개를 찾아 지도에 표시하는 ROS 2 Jazzy 패키지.
(운영체제의 실제 기말 프로젝트, 3조)

## 구조

```
/oakd 영상 ─┐
/scan ──────┼─▶ [aruco_detector] ──/aruco/observations──▶ [aruco_mission] ──▶ Nav2 (navigate_to_pose, spin)
TF ─────────┘                                             ▲      │
                                           /map (SLAM) ───┘      ├─▶ /aruco/markers  (RViz MarkerArray)
                                                                 ├─▶ /aruco/coverage (RViz Map, 본 벽 표시)
                                                                 ├─▶ /aruco/state    (상태 JSON)
                                                                 └─▶ ~/aruco_out/markers.csv, map.pgm, map.yaml
```

| 파일 | 역할 |
|---|---|
| `core/detect.py` | 다중 패스 ArUco 검출(원본, 대비 보정, 2배 확대) + ID 못 읽은 후보 검출 |
| `core/geometry.py` | 카메라 방향선과 LiDAR 교점, 벽 법선, 삼각측량 |
| `core/grid.py` | 지오펜스 격자, 카메라 커버리지, 다음 관측 지점(NBV) 계산, 접근 지점 계산 |
| `core/markers.py` | 관측 누적, 확정 판정, 위치(중앙값) 계산 |
| `core/mission.py` | 상태 머신 SPIN → SEARCH ⇄ APPROACH → CONFIRM → DONE |
| `detector_node.py`, `mission_node.py` | ROS 연결부 |

`core/`는 ROS 없이 동작해서 노트북만으로 시험할 수 있음.

## 설치

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
# 이 폴더(aruco_explorer)를 여기에 복사
cd ~/ros2_ws
colcon build --packages-select aruco_explorer --symlink-install
source install/setup.bash
```

## 실행 순서

1. 로봇 전원 재시작, 멀티캐스트 경로, `/odom` 확인, `~/tb4_timesync.sh` (수업과 동일)
2. SLAM: `ros2 launch turtlebot4_navigation slam.launch.py params:=$HOME/tb4_config/slam.yaml`
3. Nav2: `ros2 launch turtlebot4_navigation nav2.launch.py params_file:=$HOME/tb4_config/nav2.yaml`
4. RViz: `ros2 launch turtlebot4_viz view_navigation.launch.py`
   - Add → MarkerArray → `/aruco/markers`
   - Add → Map → `/aruco/coverage` (Durability: Transient Local)
   - Add → Image → `/aruco/debug_image`
5. 임무: `ros2 launch aruco_explorer explore.launch.py`

기본은 실행 즉시 출발(`auto_start: true`). 신호를 받고 출발하려면 `auto_start: false`로 두고

```bash
ros2 service call /aruco_mission/start std_srvs/srv/Trigger
```

수동 정지 후 저장: `ros2 service call /aruco_mission/stop std_srvs/srv/Trigger`

결과물은 `~/aruco_out/`에 30초마다, 그리고 종료 시 저장됨.

## 현장에서 고칠 값 (`config/params.yaml`의 ★)

| 값 | 의미 | 정하는 법 |
|---|---|---|
| `studio.*` | 지오펜스 방법 A: 스튜디오 크기 + 시작 자세 | 크기는 미리 재두고, 당일에 `start_x`, `start_y`, `start_yaw_deg`만 입력. `enable: true` |
| `bounds.*` | 지오펜스 방법 B: map 좌표로 직접 (원점 = 시작 위치) | 시작 위치를 모르면 사방으로 대각선 길이만큼. 어디서 시작해도 동작 |
| `image_topic`, `camera_info_topic` | 쓸 영상 | `ros2 topic list \| grep oakd`. 해상도 높은 것 우선 |
| `camera_hfov_deg` | 그 영상의 가로 시야각 | camera_info로 계산: `2*atan(width/(2*fx))` |
| `r_far`, `r_near` | 큰/작은 마커 인식 거리 | 크기별 마커를 인쇄해 bag 녹화 후 실측 |
| `w_level1` | 0에 가까우면 먼저 넓게 훑음, 1에 가까우면 처음부터 가까이서 봄 | 작은 마커가 예상되면 크게 |

## ROS 없이 시험

```bash
python3 test/test_core.py        # 검출기, 기하 계산
python3 test/sim_test.py 10      # 랜덤 맵 10개로 탐색 로직 시뮬레이션
python3 tools/gen_markers.py 7 23 42     # 인쇄용 마커
python3 tools/detect_file.py 사진.jpg     # 사진/영상으로 검출만 시험
```

bag으로 검출 노드만 시험:

```bash
ros2 bag record /oakd/rgb/preview/image_raw /oakd/rgb/preview/camera_info /scan /tf /tf_static /odom /map
ros2 bag play <bag> --clock
ros2 launch aruco_explorer explore.launch.py mission:=false
ros2 topic echo /aruco/observations
```

## 동작 요약

- **커버리지**: 벽 셀마다 "카메라가 본 가장 가까운 거리"를 기록. `r_far` 안이면 멀리서 봄, `r_near` 안이면 가까이서 봄. 벽 정면 기준 `max_incidence_deg` 안에서 봐야 인정.
- **다음 목표**: 후보 지점마다 360도 레이캐스트로 "새로 볼 벽 양 + 미탐색 경계"를 계산해 `이득 × exp(-λ × 주행거리)`가 가장 큰 곳과 방향을 선택.
- **후보/미확정 마커**: 멀리서 ID가 읽혔거나 사각형만 잡힌 경우, 벽 정면 약 1m 지점으로 접근해 `confirm_range` 안에서 `confirm_obs`번 읽히면 확정.
- **다 봤는데 3개 미만**: `r_near`를 줄여 더 가까이서 재탐색, 그래도 없으면 커버리지를 지우고 재순찰.
- **종료**: 3개 확정 즉시, 또는 `time_limit` 경과 시 정지 후 저장. 미확정 마커도 관측이 충분하면 목록에 포함.

## 알려진 한계

- ROS 노드(`detector_node.py`, `mission_node.py`)는 실제 로봇에서 아직 돌려보지 않음. `core/`만 오프라인 시험을 통과한 상태.
- 고해상도 영상에서 3패스 검출은 프레임당 수백 ms가 걸릴 수 있음. 느리면 `upscale: 1.0` 또는 `use_clahe: false`.
- 주행 속도와 회전 속도는 Nav2 설정(`nav2.yaml`)을 따름. 회전이 빠르면 영상이 흐려져 검출이 떨어짐.
- 유리벽 너머로 LiDAR가 새면 지오펜스 밖은 무시되지만, 지오펜스 안쪽 오검출은 막지 못함.
