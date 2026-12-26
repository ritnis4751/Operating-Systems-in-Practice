#!/bin/bash
# 버전 백업: git 태그 + 소스/설정/스크립트를 backups/<이름>/ 에 그대로 복사 (빌드 산출물 제외)
# 사용: scripts/backup_version.sh v3 "설명"
set -e
cd "$(dirname "$0")/.."
NAME="$1"; DESC="${2:-}"
[ -n "$NAME" ] || { echo "사용: $0 <버전이름> [설명]"; exit 1; }
DST="backups/$(date +%m%d_%H%M)_$NAME"
mkdir -p "$DST"
cp -r ws/src/aruco_explorer scripts docs env.sh "$DST"/
find "$DST" -name __pycache__ -prune -exec rm -rf {} +
git rev-parse --short HEAD > "$DST/COMMIT"
echo "$DESC" > "$DST/설명.txt"
git tag -f "ver-$NAME" >/dev/null
echo "백업: $DST (태그 ver-$NAME, 커밋 $(cat $DST/COMMIT))"
