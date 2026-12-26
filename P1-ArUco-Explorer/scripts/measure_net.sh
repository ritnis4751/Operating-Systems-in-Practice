#!/usr/bin/env bash
# 네트워크·토픽 측정 (21시). 결과는 out/measure_<시각>.txt
#   ~/ArUco_Explorer_handong/scripts/measure_net.sh <로봇 IP>
IP=${1:?로봇 IP를 주세요}
source ~/ArUco_Explorer_handong/env.sh >/dev/null
OUT=~/ArUco_Explorer_handong/out/measure_$(date +%H%M).txt
mkdir -p $(dirname $OUT)
{
echo "== 모델"; timeout 5 ros2 param get /turtlebot4_node model 2>&1
echo "== 카메라 토픽"; ros2 topic list | grep -E "oakd|scan"
for t in $(ros2 topic list | grep -E "oakd/.*camera_info$"); do
  echo "-- $t"; timeout 5 ros2 topic echo --once $t 2>/dev/null | grep -E "^width|^height" | tr '\n' ' '
  timeout 5 ros2 topic echo --once $t 2>/dev/null | grep -A1 "^k:" | tail -1 | sed 's/^/ fx=/'
done
echo "== ping 100회 (0.1s 간격)"; ping -c 100 -i 0.1 $IP | tail -2
echo "== 주파수 (각 6초)"
for t in /scan /odom /oakd/rgb/preview/image_raw /oakd/rgb/image_raw/compressed /oakd/rgb/preview/image_raw/compressed; do
  echo "-- $t"; timeout 6 ros2 topic hz $t 2>&1 | tail -2
done
echo "== 대역폭 (각 6초)"
for t in /scan /oakd/rgb/preview/image_raw /oakd/rgb/image_raw/compressed /oakd/rgb/preview/image_raw/compressed; do
  echo "-- $t"; timeout 6 ros2 topic bw $t 2>&1 | tail -1
done
echo "== 스캔 지연 (header 기준, 시간 동기화 후 의미 있음)"; timeout 6 ros2 topic delay /scan 2>&1 | tail -2
} 2>&1 | tee $OUT
echo "저장: $OUT"
