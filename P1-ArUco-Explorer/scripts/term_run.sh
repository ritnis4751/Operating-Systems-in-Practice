#!/bin/bash
# 비밀번호 입력이 필요한 명령 실행: 터미널이 있으면 그 자리에서, 없으면(백그라운드 실행)
# 새 터미널 창을 띄우고 알림음을 낸 뒤 그 창이 닫힐 때까지 기다린다.
#   scripts/term_run.sh "창 제목" "명령"
TITLE=$1; CMD=$2
if [ -t 0 ]; then
  bash -c "$CMD"; exit $?
fi
RC=$(mktemp)
pw-play /usr/share/sounds/freedesktop/stereo/dialog-information.oga >/dev/null 2>&1 &
gnome-terminal --wait --title="$TITLE" -- bash -c "echo '== $TITLE =='; $CMD; echo \$? > $RC; echo; read -p '끝. Enter로 창 닫기'"
r=$(cat $RC 2>/dev/null); rm -f $RC
exit ${r:-1}
