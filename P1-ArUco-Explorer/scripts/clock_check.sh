#!/bin/bash
# 로봇-노트북 시계 차이 확인. 차이가 있으면 다시 맞추고 재확인 (최대 6번).
#   scripts/clock_check.sh
# 12/10: 로봇 재부팅 뒤 Pi가 인터넷 시간으로 바뀌어 노트북과 0.5초 벌어짐
#        -> Nav2가 목표를 1초 만에 버리고 로봇이 거의 못 움직였음.
# 맞추는 방법:
#   Pi가 인터넷 시간(chrony)을 쓰고 있으면 -> 노트북도 인터넷 시간(NTP) 켜기
#     (Pi를 노트북에 맞춰도 chrony가 몇 초 만에 되돌리기 때문)
#   아니면 -> ~/tb4_timesync.sh (노트북을 Create3에, Pi를 노트북에 맞춤)
# 비밀번호가 필요하면 새 터미널 창을 띄우고 알림음을 냄 (scripts/term_run.sh).
ROOT=~/ArUco_Explorer_handong
ROBOT=ubuntu@192.168.185.3
TOL=0.15            # 허용 차이 [s] (12/12: 맞춘 직후에도 전송 지연으로 /odom 0.12s 정도)
source ~/ArUco_Explorer_handong/env.sh >/dev/null
eval "$(sed -n '/^measure()/,/^}/p' ~/tb4_timesync.sh)"   # measure <topic> : 노트북 시각 - 메시지 시각

# 참고용: SSH 접속(키 교환) 시간 때문에 +0.3~0.5s 정도 크게 나옴 (12/10 확인). 판정에는 쓰지 않음.
#   실제 판정은 /scan(Pi가 찍은 시각)과 /odom(Create3가 찍은 시각) 지연으로 한다.
pi_offset() {   # 로봇(Pi) 시각 - 노트북 시각 [s], 3번 잰 중앙값
  for i in 1 2 3; do
    a=$(date +%s.%N); r=$(ssh -o BatchMode=yes -o ConnectTimeout=3 $ROBOT 'date +%s.%N' 2>/dev/null); b=$(date +%s.%N)
    [ -n "$r" ] && python3 -c "print($r - ($a + $b) / 2)"
  done | sort -g | sed -n 2p
}
# 12/12: 로봇 시계는 건드리지 않는다 (Pi를 옮기면 Create3가 천천히 따라와 /scan과 /odom이
#        로봇 안에서 어긋나고 SLAM이 스캔을 버림). 확인만 하고, 로봇 안 두 센서가 어긋나 있으면
#        맞춰질 때까지 기다린다. 로봇 전체가 노트북과 조금 차이 나는 것은 Nav2 허용치(0.3s) 안이면 괜찮음.
INTERNAL=0.08       # /odom - /scan 차이 허용 [s]
NAV_TOL=0.30        # 로봇-노트북 차이 경고 기준 [s]
for n in $(seq 1 20); do
  od=$(measure /odom); sd=$(measure /scan)
  printf "  [%d] /odom 지연 %ss, /scan 지연 %ss\n" $n "$od" "$sd"
  if [ -z "$od" ] || [ -z "$sd" ]; then sleep 3; continue; fi
  if python3 -c "import sys; sys.exit(0 if abs($od - $sd) <= $INTERNAL else 1)"; then
    python3 -c "import sys; sys.exit(0 if max(abs($od), abs($sd)) <= $NAV_TOL else 1)" \
      && echo "  ✓ 시계 정상 (로봇 안 차이 ≤ ${INTERNAL}s, 노트북과 ≤ ${NAV_TOL}s)" \
      || echo "  !! 로봇-노트북 차이가 ${NAV_TOL}s 넘음 -> Nav2가 목표를 버릴 수 있음 (로봇 시계는 건드리지 않음)"
    exit 0
  fi
  echo "  -> 로봇 안 /odom-/scan 차이가 ${INTERNAL}s 넘음: 맞춰질 때까지 대기"
  sleep 6
done
echo "  !! 2분 기다렸지만 로봇 안 시계 차이가 남음 (SLAM이 스캔을 버릴 수 있음)"
exit 0
