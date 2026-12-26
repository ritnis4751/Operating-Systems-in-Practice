#!/bin/bash
# 실제 로봇 정지: 먼저 탐색 정지(Nav2 목표 취소) -> 노트북에서 띄운 노드 종료.
# 로봇 쪽 bringup은 건드리지 않는다.
source ~/ArUco_Explorer_handong/env.sh >/dev/null
timeout 5 ros2 service call /aruco_mission/stop std_srvs/srv/Trigger >/dev/null 2>&1 && echo "탐색 정지 요청 보냄"
sleep 2
pkill -INT -f "launch aruco_explorer explore" 2>/dev/null
pkill -INT -f "ros2 bag record" 2>/dev/null
sleep 2
pkill -INT -f "turtlebot4_navigation nav2.launch|aruco_explorer nav2_composed.launch" 2>/dev/null
pkill -INT -f "turtlebot4_navigation slam.launch" 2>/dev/null
pkill -f "rviz2 -d .*aruco_nav" 2>/dev/null
sleep 3
left=$(pgrep -fc "lib/aruco_explorer/(detector|mission)|slam_toolbox|controller_server|bt_navigator|planner_server")
echo "남은 노드: ${left:-0}개 (남아 있으면 다시 실행)"
