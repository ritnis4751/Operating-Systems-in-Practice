#!/usr/bin/env bash
# 시뮬레이션 정지: 탐색 정지 서비스(목표 취소 + 저장) 후 가제보·SLAM·Nav2·RViz를 모두 끄고 확인
source ~/ArUco_Explorer_handong/env.sh >/dev/null
timeout 5 ros2 service call /aruco_mission/stop std_srvs/srv/Trigger >/dev/null 2>&1 || true
pkill -INT -f "scripts/gz_batch.sh" 2>/dev/null
for p in $(pgrep -f "^/usr/bin/env bash .*scripts/sim_gz.sh|^bash .*scripts/sim_gz.sh"); do kill $p 2>/dev/null; done   # 12/11: Nav2 대기 중인 이전 실행 스크립트가 다음 시뮬에 창을 또 띄웠음
PAT="turtlebot4_gz|ros_gz|parameter_bridge|gz sim|slam_toolbox|controller_server|planner_server|\
behavior_server|bt_navigator|smoother_server|velocity_smoother|waypoint_follower|collision_monitor|\
docking_server|route_server|lifecycle_manager|map_saver|robot_state_publisher|joint_state_publisher|\
turtlebot4_node|create3_|static_transform_publisher .*turtlebot4/|lib/aruco_explorer/(detector|mission)|rviz2 -d .*aruco_nav|launch aruco_explorer explore"
pkill -INT -f "$PAT"; for i in $(seq 1 15); do pgrep -f "$PAT" >/dev/null || break; sleep 1; done
pkill -KILL -f "$PAT"; sleep 1
ros2 daemon stop >/dev/null 2>&1
n=$(pgrep -f "$PAT" | wc -l); echo "정지 완료 (남은 프로세스 $n개)"
