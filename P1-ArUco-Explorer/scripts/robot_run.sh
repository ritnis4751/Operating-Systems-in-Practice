#!/bin/bash
# 실제 로봇 한 번에 실행 (리허설/시연). 노트북에서 실행한다.
#   scripts/robot_run.sh            # SLAM + Nav2 + RViz + 탐색 (바로 출발)
#   scripts/robot_run.sh --bag      # 위 + bag 녹화 (스캔·TF·지도·검출 결과. 영상은 camera.avi로 따로 저장)
#   scripts/robot_run.sh --wait     # 탐색 노드는 대기, 시작 신호 때 Enter로 출발
#   scripts/robot_run.sh --n 3      # 3개 찾으면 종료 (기본: params 값, v9.1은 0 = 시간 끝까지 최대한 많이)
#   scripts/robot_run.sh --time 570 # 시간 한계 [s] (기본: params 값 570)
# 정지: scripts/robot_stop.sh
# 결과: out/run_<시각>/ (markers.csv, map.pgm/yaml, coverage.png, explore.log, camera.avi = 노트북에서 녹화한 카메라 영상)
#
# 로봇은 시작 위치에 놓고, 로봇 쪽 bringup(TB4)은 켜져 있어야 한다.
# 매 실행마다 SLAM을 새로 시작한다 (지도 원점 = 시작 위치).
ROOT=~/ArUco_Explorer_handong
PKG=$ROOT/ws/src/aruco_explorer
source $ROOT/env.sh >/dev/null
BAG=0; WAIT=0; NMARK=-1; TLIM=-1.0; prev=
for a in "$@"; do
  case $prev in --n) NMARK=$a;; --time) TLIM=$a;; esac
  case $a in --bag) BAG=1;; --wait) WAIT=1;; esac
  prev=$a
done
GOAL="n_markers:=$NMARK time_limit:=$TLIM"
OUT=${OUT:-$ROOT/out/run_$(date +%m%d_%H%M)}   # rehearsal.sh가 넘겨주면 그 폴더 사용
mkdir -p $OUT
echo "결과 폴더: $OUT"
git -C $ROOT log --oneline -1 > $OUT/version.txt
git -C $ROOT describe --tags --always >> $OUT/version.txt 2>/dev/null

# 0. 같은 DOMAIN에 다른 SLAM/Nav2가 떠 있으면 중단 (12/10: 다른 기기의 Nav2와 섞인 적 있음)
ros2 daemon stop >/dev/null 2>&1
other=$(timeout 10 ros2 node list 2>/dev/null | grep -E "^/(slam_toolbox|bt_navigator|controller_server|aruco_mission)$")
if [ -n "$other" ]; then
  echo "!! DOMAIN $ROS_DOMAIN_ID 에 이미 떠 있는 노드: $(echo $other)"
  echo "!! 이전 실행이 남았으면 scripts/robot_stop.sh, 다른 사람 것이면 꺼 달라고 한 뒤 다시 실행"
  exit 1
fi

# 0. 카메라 설정 자동 선택: preview 토픽이 있으면 params.yaml, 없으면 1280x720 압축 영상(params_hd.yaml)
# v9: 항상 1280x720 + thkcs 검출(params_hd.yaml). 옛 v8 설정을 쓰려면 PARAMS_V8=1
if [ "${PARAMS_V8:-0}" = 1 ] && timeout 6 ros2 topic echo --once /oakd/rgb/preview/image_raw >/dev/null 2>&1; then
  PARAMS=$PKG/config/params.yaml;    CAM="/oakd/rgb/preview/image_raw /oakd/rgb/preview/camera_info"
else
  PARAMS=$PKG/config/params_hd.yaml; CAM="/oakd/rgb/image_raw/compressed /oakd/rgb/camera_info"
fi
echo "설정: $(basename $PARAMS)  (카메라: ${CAM%% *})"
echo "$(basename $PARAMS)" >> $OUT/version.txt

# 0. 토픽 확인 (로봇 연결)
echo "[0] 로봇 토픽 확인..."
for t in /scan /odom ${CAM%% *}; do
  if timeout 8 ros2 topic echo --once $t >/dev/null 2>&1; then echo "  $t OK"
  else echo "  $t 안 들어옴! (ROS_DOMAIN_ID=$ROS_DOMAIN_ID, 로봇 bringup·네트워크 확인)"; MISSING=1; fi
done
[ "$MISSING" = 1 ] && { echo "!! 로봇 토픽이 없어 중단. ~/tb4_connect.sh 로 연결부터 확인"; exit 1; }

# 0. 시계 차이 확인, 어긋나면 다시 맞추고 재확인 (12/10: 0.5초 차이로 Nav2가 목표를 다 버렸음)
echo "[0] 로봇-노트북 시계 확인..."
$ROOT/scripts/clock_check.sh

# 12/11: 로봇 데이터는 유선으로만 (Wi-Fi로도 중복 전송돼 1~2초씩 밀렸음). config/fastdds_lan.xml
LANXML=$ROOT/config/fastdds_lan.xml
if ip -br addr | grep -q "192.168.185.5/"; then
  export FASTDDS_DEFAULT_PROFILES_FILE=$LANXML FASTRTPS_DEFAULT_PROFILES_FILE=$LANXML  # Fast DDS 2.14(Jazzy)는 FASTRTPS_ 이름을 읽음
  echo "통신: 유선(192.168.185.5)만 사용"
else
  LANXML=""; echo "!! 유선 주소 192.168.185.5 가 없음 (랜선·tb4-wired 확인). Wi-Fi 제한 없이 진행"
fi
ros2 daemon stop >/dev/null 2>&1
T() { gnome-terminal --title="$1" -- bash -c "source $ROOT/env.sh; ${LANXML:+export FASTDDS_DEFAULT_PROFILES_FILE=$LANXML FASTRTPS_DEFAULT_PROFILES_FILE=$LANXML;} $2; echo; echo '[끝났음] Enter로 창 닫기'; read" ; }

# 1. SLAM
echo "[1] SLAM 시작"
T "1 SLAM" "ros2 launch turtlebot4_navigation slam.launch.py params:=$PKG/config/slam_robot.yaml 2>&1 | tee $OUT/slam.log"
for i in $(seq 1 30); do ros2 topic list 2>/dev/null | grep -q '^/map$' && break; sleep 2; done

# 2. Nav2 (우리 설정: 장애물 여유 0.25m)
echo "[2] Nav2 시작"
# 12/11: Nav2 11개 노드를 프로세스 하나로 (로봇이 /tf·/scan·/odom을 11번씩 보내지 않게)
T "2 Nav2" "ros2 launch aruco_explorer nav2_composed.launch.py params_file:=$PKG/config/nav2_aruco.yaml 2>&1 | tee $OUT/nav2.log"
ok=0
for i in $(seq 1 60); do
  ros2 action list 2>/dev/null | grep -q '^/navigate_to_pose$' && { ok=1; break; }; sleep 2
done
[ $ok = 1 ] && echo "  Nav2 준비됨" || echo "  Nav2가 아직 안 뜸 (창 2 확인). 계속 진행"

# 3. RViz
T "3 RViz" "rviz2 -d $PKG/config/aruco_nav.rviz"

# 4. bag (선택)
if [ $BAG = 1 ]; then
  T "4 bag" "ros2 bag record -o $OUT/bag /scan /odom /tf /tf_static /map /aruco/state /aruco/observations /aruco/markers"
fi

# 5. 탐색
if [ $WAIT = 1 ]; then
  T "5 탐색" "ros2 launch aruco_explorer explore.launch.py params_file:=$PARAMS output_dir:=$OUT video_path:=$OUT/camera.avi $GOAL auto_start:=false 2>&1 | tee $OUT/explore.log"
  echo "준비되면 시작 신호에 맞춰 Enter"; read
  ros2 service call /aruco_mission/start std_srvs/srv/Trigger
else
  T "5 탐색" "ros2 launch aruco_explorer explore.launch.py params_file:=$PARAMS output_dir:=$OUT video_path:=$OUT/camera.avi $GOAL 2>&1 | tee $OUT/explore.log"
fi
echo "실행 중. 정지: $ROOT/scripts/robot_stop.sh   결과: $OUT"
