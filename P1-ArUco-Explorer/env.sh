# 터미널마다 실행: source ~/ArUco_Explorer_handong/env.sh
source /opt/ros/jazzy/setup.bash
source ~/ArUco_Explorer_handong/ws/install/setup.bash
export ROS_DOMAIN_ID=3
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
echo "aruco_explorer: $(ros2 pkg prefix aruco_explorer)"
