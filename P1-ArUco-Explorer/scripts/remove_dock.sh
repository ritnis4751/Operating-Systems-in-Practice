#!/bin/bash
# 가제보 TB4는 항상 독 위에서 시작한다. 실제 시험에는 출발 위치에 독이 없으므로
# 독 모델이 생기자마자 지운다 (SLAM이 독을 지도에 그리기 전에).
for i in $(seq 1 120); do
  W=$(timeout 5 gz service -l 2>/dev/null | sed -n 's#^/world/\([^/]*\)/remove$#\1#p' | head -1)
  if [ -n "$W" ] && timeout 5 gz model --list 2>/dev/null | grep -q standard_dock; then
    timeout 10 gz service -s /world/$W/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
      --timeout 3000 --req 'name: "standard_dock" type: MODEL' >/dev/null 2>&1
    sleep 1
    timeout 5 gz model --list 2>/dev/null | grep -q standard_dock || { echo "독 제거 완료 ($W)"; exit 0; }
  fi
  sleep 0.5
done
echo "독 제거 실패"; exit 1
