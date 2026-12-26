#!/bin/bash
# Pi 인터넷 시간이 끊겼을 때: Pi 시계를 노트북(인터넷 시간)에 맞추고 Create3도 Pi에 다시 맞춘다.
#   scripts/pi_time_fix.sh <지연[s]>   지연 = 노트북 시각 - 로봇 메시지 시각 (/scan 기준)
# 시각 계산은 Pi에서 sudo 인증이 끝난 뒤에 한다 (12/12: 노트북에서 미리 계산했다가 비밀번호
# 입력 시간만큼 어긋남).
ROBOT=${TB4_ROBOT:-ubuntu@192.168.185.3}   # TurtleBot4 유선 기본 주소
D=$1
[ -z "$D" ] && { echo "사용법: TB4_SUDO_PW=<로봇 sudo 비밀번호> $0 <지연[s]>"; exit 1; }
PW=${TB4_SUDO_PW:?로봇 sudo 비밀번호를 TB4_SUDO_PW 환경 변수로 주세요}
ssh -o BatchMode=yes -o ConnectTimeout=5 $ROBOT \
  "printf '%s\\n' '$PW' | sudo -S -p '' true && sudo date -s @\$(python3 -c 'import time; print(time.time() + ($D))') >/dev/null && echo '  Pi 시계 이동 $D s' && curl -s -m 5 -X POST http://192.168.186.2/api/restart-ntpd >/dev/null && echo '  Create3 ntpd 재시작'" 2>&1 | grep -v setlocale
