#!/usr/bin/env bash
# 가제보 시뮬레이션 한 번 실행 (창 3개: 가제보+SLAM+Nav2 / RViz / 탐색 로그)
#   ~/ArUco_Explorer_handong/scripts/sim_gz.sh            # 새 랜덤 월드
#   ~/ArUco_Explorer_handong/scripts/sim_gz.sh 1234       # 시드 고정
#   SIZES="0.10 0.15" ~/ArUco_Explorer_handong/scripts/sim_gz.sh   # 마커 크기 범위 [m]
#   GZ_ARGS=--corner ~/ArUco_Explorer_handong/scripts/sim_gz.sh     # 마커 하나를 방 구석에
# 끝내기: ~/ArUco_Explorer_handong/scripts/sim_stop.sh
set -e
ROOT=~/ArUco_Explorer_handong
PKG=$ROOT/ws/src/aruco_explorer
source $ROOT/env.sh >/dev/null
SEED=${1:-$((RANDOM * 32 + RANDOM % 32))}
SIZES=${SIZES:-"0.10 0.15"}
OUT=$ROOT/out/gz_$SEED
mkdir -p $OUT

python3 $PKG/tools/make_gz_studio.py --seed $SEED --size-range $SIZES --rtf ${RTF:-1.0} $GZ_ARGS | tail -3
cp ~/gz_aruco/studio/truth.json $OUT/truth.json

GPU="__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia"
gnome-terminal --title="1 Gazebo+SLAM+Nav2 (seed $SEED)" -- bash -c "
  source $ROOT/env.sh; cd ~/gz_aruco/studio
  env $GPU ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py world:=studio slam:=true nav2:=false rviz:=false 2>&1 | tee $OUT/gz.log"
$(dirname "$0")/remove_dock.sh
for i in $(seq 1 60); do ros2 topic list 2>/dev/null | grep -q '^/odom$' && break; sleep 2; done
gnome-terminal --title="1b Nav2 (nav2_aruco.yaml)" -- bash -c "
  source $ROOT/env.sh
  ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true params_file:=$PKG/config/nav2_aruco.yaml 2>&1 | tee $OUT/nav2.log"

echo "Nav2 준비 기다리는 중..."
for i in $(seq 1 120); do
  ros2 action list 2>/dev/null | grep -q '^/navigate_to_pose$' && break; sleep 2
done
# 실제 시험처럼 독 없이 출발 (undock 생략)

gnome-terminal --title="2 RViz" -- bash -c "
  source $ROOT/env.sh
  env $GPU rviz2 -d $PKG/config/aruco_nav.rviz --ros-args -p use_sim_time:=true"

gnome-terminal --title="3 탐색 (seed $SEED)" -- bash -c "
  source $ROOT/env.sh
  ros2 launch aruco_explorer explore.launch.py use_sim_time:=true \
    params_file:=$PKG/config/params_gz.yaml output_dir:=$OUT 2>&1 | tee $OUT/explore.log
  echo; echo '=== 채점 ==='; python3 $PKG/tools/score_run.py $OUT $OUT/truth.json | tee $OUT/score.txt
  exec bash"
echo "실행 중. 결과: $OUT"
