#!/usr/bin/env bash
# 2D 시뮬레이터 월드를 가제보로 차례로 돌리고 채점한다 (창: 가제보 + RViz).
#   scripts/gz_batch.sh [--until HH:MM] 시드...
#   예) scripts/gz_batch.sh --until 20:45 2 7 0 3
# 결과: out/s2d_<시드>/ (explore.log, markers.csv, score.txt), 요약: out/gz_batch_summary.txt
ROOT=~/ArUco_Explorer_handong
PKG=$ROOT/ws/src/aruco_explorer
UNTIL=""
if [ "$1" = "--until" ]; then UNTIL=$2; shift 2; fi
source $ROOT/env.sh >/dev/null
export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
SUM=$ROOT/out/gz_batch_summary.txt
RUN_MIN=12   # 한 번에 걸리는 최대 시간 [분]

# 이 시뮬레이션이 띄우는 프로세스 전부 (SLAM·Nav2가 다음 판으로 남지 않게)
PAT="turtlebot4_gz|ros_gz|parameter_bridge|gz sim|slam_toolbox|controller_server|planner_server|\
behavior_server|bt_navigator|smoother_server|velocity_smoother|waypoint_follower|collision_monitor|\
docking_server|route_server|lifecycle_manager|map_saver|robot_state_publisher|joint_state_publisher|\
turtlebot4_node|create3_|lib/aruco_explorer/(detector|mission)|rviz2 -d .*aruco_nav|launch aruco_explorer explore"
cleanup() {
  for p in $PIDS; do kill -INT -- -$p 2>/dev/null; done
  pkill -INT -f "$PAT" 2>/dev/null
  for i in $(seq 1 15); do pgrep -f "$PAT" >/dev/null || break; sleep 1; done
  pkill -KILL -f "$PAT" 2>/dev/null
  for i in $(seq 1 10); do pgrep -f "$PAT" >/dev/null || break; sleep 1; done
  if pgrep -f "$PAT" >/dev/null; then echo "경고: 남은 프로세스 $(pgrep -f "$PAT" | wc -l)개" | tee -a $SUM; fi
  ros2 daemon stop >/dev/null 2>&1      # 이전 판 노드 목록 캐시 제거
  rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null   # 남은 공유 메모리
  sleep 2
}
trap 'cleanup; exit 1' INT TERM

declare -A RETRIED
QUEUE=("$@")
while [ ${#QUEUE[@]} -gt 0 ]; do
  SEED=${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}")
  if [ -n "$UNTIL" ]; then
    now=$(date +%s); lim=$(date -d "$UNTIL" +%s)
    if [ $((now + RUN_MIN * 60)) -gt $lim ]; then echo "시간 제한 $UNTIL: 시드 $SEED부터 중단" | tee -a $SUM; break; fi
  fi
  OUT=$ROOT/out/s2d_$SEED; rm -rf $OUT; mkdir -p $OUT
  python3 $PKG/tools/sim2d_to_gz.py $SEED | tee $OUT/world.txt
  cp ~/gz_aruco/s2d/truth.json $OUT/
  PIDS=""
  cleanup                                # 시작 전에도 깨끗한지 확인
  ros2 daemon start >/dev/null 2>&1
  cd ~/gz_aruco/s2d
  # 가제보 launch는 Nav2 설정 파일을 못 넘겨서, Nav2는 우리 설정(nav2_aruco.yaml)으로 따로 띄운다
  setsid ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py \
     world:=s2d slam:=true nav2:=false rviz:=false > $OUT/gz.log 2>&1 &
  PIDS="$!"
  cd - >/dev/null
  $(dirname "$0")/remove_dock.sh >> $OUT/gz.log 2>&1      # 실제 시험처럼 독 없이 출발
  for i in $(seq 1 60); do ros2 topic list 2>/dev/null | grep -q '^/odom$' && break; sleep 2; done
  # 로봇 컨트롤러가 안 뜨면(/odom 메시지 없음) 로봇이 못 움직임 -> 한 번 다시 실행
  if ! timeout 60 bash -c 'until timeout 5 ros2 topic echo --once /odom >/dev/null 2>&1; do sleep 2; done'; then
    echo "$(date +%H:%M) 시드 $SEED: 로봇 컨트롤러 안 뜸(/odom 없음) -> 다시 실행" | tee -a $SUM
    cleanup
    if [ -z "${RETRIED[$SEED]}" ]; then RETRIED[$SEED]=1; QUEUE=("$SEED" "${QUEUE[@]}"); fi
    continue
  fi
  setsid ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true \
     params_file:=$PKG/config/nav2_aruco.yaml > $OUT/nav2.log 2>&1 &
  PIDS="$PIDS $!"
  ok=0
  for i in $(seq 1 120); do
    ros2 action list 2>/dev/null | grep -q '^/navigate_to_pose$' && { ok=1; break; }; sleep 2
  done
  if [ $ok = 0 ]; then echo "시드 $SEED: Nav2가 안 뜸" | tee -a $SUM; cleanup; continue; fi
  # 독이 없으므로 undock 생략
  setsid rviz2 -d $PKG/config/aruco_nav.rviz --ros-args -p use_sim_time:=true > /dev/null 2>&1 &
  PIDS="$PIDS $!"
  setsid ros2 launch aruco_explorer explore.launch.py use_sim_time:=true \
     params_file:=$PKG/config/params_gz.yaml output_dir:=$OUT > $OUT/explore.log 2>&1 &
  PIDS="$PIDS $!"
  t0=$(date +%s); crashed=0
  while [ $(( $(date +%s) - t0 )) -lt 660 ]; do
    grep -q '"final": true' $OUT/markers_detail.json 2>/dev/null && break
    # 가제보 GUI가 죽으면 시뮬레이션 전체가 멈춤 -> 감지해서 한 번 다시
    if ! pgrep -f "bin/gz sim" >/dev/null; then crashed=1; break; fi
    sleep 5
  done
  if [ $crashed = 1 ]; then
    echo "$(date +%H:%M) 시드 $SEED: 가제보 비정상 종료 -> 다시 실행" | tee -a $SUM
    cleanup
    if [ -z "${RETRIED[$SEED]}" ]; then RETRIED[$SEED]=1; QUEUE=("$SEED" "${QUEUE[@]}"); fi
    continue
  fi
  timeout 8 ros2 service call /aruco_mission/stop std_srvs/srv/Trigger >/dev/null 2>&1
  sleep 3
  python3 $PKG/tools/score_run.py $OUT $OUT/truth.json > $OUT/score.txt 2>&1
  res=$(grep "^결과" $OUT/score.txt); el=$(grep -o "경과 [0-9]*s" $OUT/score.txt)
  fp=$(grep -c "오검출" $OUT/score.txt)
  echo "$(date +%H:%M) 시드 $SEED (2D: $(grep "^seed $SEED:" $ROOT/out/sim2d_seeds_x10.txt | awk '{print $3}')) -> 가제보 $res $el 오검출 $fp" | tee -a $SUM
  cleanup
done
echo "끝" | tee -a $SUM
