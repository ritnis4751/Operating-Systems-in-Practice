"""검출 노드 + 임무 노드 실행. SLAM과 Nav2는 수업 때처럼 따로 먼저 켜 둘 것.

  ros2 launch aruco_explorer explore.launch.py
  ros2 launch aruco_explorer explore.launch.py params_file:=/경로/params.yaml
  ros2 launch aruco_explorer explore.launch.py mission:=false   # 검출만 (bag 테스트용)
  ros2 launch aruco_explorer explore.launch.py use_sim_time:=true   # Gazebo 시뮬레이션
  ros2 launch aruco_explorer explore.launch.py output_dir:=~/aruco_out_run2   # 결과 폴더
  ros2 launch aruco_explorer explore.launch.py n_markers:=3 time_limit:=570   # 3개 찾으면 종료
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.parameter_descriptions import ParameterValue
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default = os.path.join(get_package_share_directory('aruco_explorer'),
                           'config', 'params.yaml')
    params = LaunchConfiguration('params_file')
    sim = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    out = {'output_dir': LaunchConfiguration('output_dir'),
           'auto_start': ParameterValue(LaunchConfiguration('auto_start'), value_type=bool),
           # 실행할 때 바꾸기 (-1 = params 파일 값 그대로)
           'n_markers_override': ParameterValue(LaunchConfiguration('n_markers'), value_type=int),
           'time_limit_override': ParameterValue(LaunchConfiguration('time_limit'),
                                                 value_type=float)}
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default),
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('output_dir', default_value='~/aruco_out'),
        DeclareLaunchArgument('auto_start', default_value='true'),
        DeclareLaunchArgument('video_path', default_value=''),
        DeclareLaunchArgument('n_markers', default_value='-1',
                              description='0 = 시간 끝까지 최대한 많이, N = N개 찾으면 종료'),
        DeclareLaunchArgument('time_limit', default_value='-1.0', description='[s]'),
        Node(package='aruco_explorer', executable='detector', name='aruco_detector',
             parameters=[params, sim, {'video_path': LaunchConfiguration('video_path')}],
             output='screen'),
        Node(package='aruco_explorer', executable='mission', name='aruco_mission',
             parameters=[params, sim, out], output='screen',
             condition=IfCondition(LaunchConfiguration('mission'))),
    ])
