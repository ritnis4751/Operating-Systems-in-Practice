#!/bin/bash
# 리허설/시연 한 번에: 연결 → 실행 → 끝날 때까지 대기 → 정지 → 결과 출력
#   scripts/rehearsal.sh               랜선 연결 확인(~/tb4_connect.sh) + 바로 출발 (영상은 camera.avi로 저장)
#   scripts/rehearsal.sh --wait        다 띄운 뒤 Enter로 출발 (시작 신호용)
#   scripts/rehearsal.sh --bag         bag도 녹화 (스캔·TF·지도. 로봇 데이터를 한 번 더 받으므로 기본은 끔)
#   scripts/rehearsal.sh --noconnect   tb4_connect.sh 건너뜀 (이미 연결했을 때)
#   scripts/rehearsal.sh --n 3         3개 찾으면 종료 (기본: 시간 끝까지 최대한 많이)
#   scripts/rehearsal.sh --time 570    시간 한계 [s]
# 도중에 멈추려면 이 터미널에서 Ctrl+C → 자동으로 정지·저장·정리
ROOT=~/ArUco_Explorer_handong
CONNECT=1; ARGS=(); prev=
for a in "$@"; do
  case $prev in --n|--time) ARGS+=("$prev" "$a");; esac
  prev=$a
  case $a in
    --wait) ARGS+=(--wait);;
    --bag) ARGS+=(--bag);;
    --noconnect) CONNECT=0;;
  esac
done
source $ROOT/env.sh >/dev/null   # ROS_DOMAIN_ID=3, FastRTPS

echo "===== [A] 이전 실행 정리 ====="
$ROOT/scripts/robot_stop.sh >/dev/null 2>&1

if [ $CONNECT = 1 ]; then
  echo "===== [B] 로봇 연결 ====="
  # 로봇 멀티캐스트 경로(재부팅하면 사라짐)가 없으면 새 터미널에서 추가 (로봇 비밀번호 turtlebot4)
  if ! ssh -o BatchMode=yes -o ConnectTimeout=5 ubuntu@192.168.185.3 "ip route get 225.0.0.1" 2>/dev/null | grep -q "dev eth0"; then
    $ROOT/scripts/term_run.sh "로봇 멀티캐스트 경로 추가 (로봇 비밀번호 turtlebot4)" \
      "ssh -t ubuntu@192.168.185.3 'sudo ip route replace 224.0.0.0/4 dev eth0'"
  fi
  # 점검만 (시간 맞추기는 robot_run.sh의 clock_check.sh가 함. tb4_timesync.sh는 방향이 반대라 안 씀)
  ~/tb4_connect.sh --check || { echo "연결 실패 → 위 메시지대로 고친 뒤 다시 실행"; exit 1; }
fi

export OUT=$ROOT/out/run_$(date +%m%d_%H%M)
finish() {
  trap - INT TERM
  echo; echo "===== [D] 정지·정리 ====="
  $ROOT/scripts/robot_stop.sh
  echo; echo "===== 결과: $OUT ====="
  grep -h "\[mission\] 종료" $OUT/explore.log 2>/dev/null | tail -1
  [ -f $OUT/markers.csv ] && cat $OUT/markers.csv || echo "(markers.csv 없음)"
  [ -f $OUT/coverage.png ] && xdg-open $OUT/coverage.png >/dev/null 2>&1 &
  exit 0
}
trap finish INT TERM

echo "===== [C] 실행 ====="
$ROOT/scripts/robot_run.sh "${ARGS[@]}" || { echo "실행 중단"; exit 1; }

echo "탐색 끝날 때까지 대기 (목표 개수 확정 또는 시간 한계). 중간에 멈추려면 Ctrl+C"
sleep 10
end=$((SECONDS + 720))
while [ $SECONDS -lt $end ]; do
  grep -q "\[mission\] 종료" $OUT/explore.log 2>/dev/null && { sleep 3; break; }
  pgrep -f "launch aruco_explorer explore" >/dev/null || { echo "탐색 창이 닫힘"; break; }
  sleep 2
done
finish
