#!/bin/bash
# 로봇(Pi) 카메라 부하 최소화: 우리가 쓰는 250x250 preview만 남기고 나머지 영상 출력을 끈다.
#   scripts/robot_camera_light.sh          적용 (원본 백업 후 수정, turtlebot4 서비스 재시작)
#   scripts/robot_camera_light.sh --undo   백업한 원본으로 되돌림
# 바꾸는 값 (/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml):
#   i_pipeline_type: RGB       깊이(스테레오) 계산 끔        (12/10 22:16 이미 적용)
#   i_enable_preview: true     250x250 preview (검출에 사용)  (12/10 22:16 이미 적용)
#   i_publish_topic: false     1280x720 영상과 그 압축본(compressed/theora/zstd) 발행 끔
# 로봇 sudo 비밀번호를 물을 수 있음 (turtlebot4).
ROBOT=ubuntu@192.168.185.3
F=/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml
B=/home/ubuntu/oakd_pro.yaml.bak_1210      # 처음 바꾸기 전 원본 (RGBD, preview 끔, publish 켬)

if [ "$1" = "--undo" ]; then
  ssh -t $ROBOT "sudo cp $B $F && sudo systemctl restart turtlebot4 && echo '원본으로 되돌림, 서비스 재시작'"
  exit
fi
ssh -t $ROBOT "
  [ -f $B ] || cp $F $B
  sudo sed -i -e 's/^\(\s*i_pipeline_type:\) RGBD/\1 RGB/' \
              -e 's/^\(\s*i_enable_preview:\) false/\1 true/' \
              -e '0,/^\(\s*i_publish_topic:\) true/s//\1 false/' $F
  echo '--- 원본과 차이:'; diff $B $F
  sudo systemctl restart turtlebot4 && echo '서비스 재시작 (카메라·LiDAR 다시 뜨는 데 30초~1분)'
"
