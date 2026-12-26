"""Nav2를 프로세스 하나(컴포넌트 컨테이너)로 띄운다.

turtlebot4_navigation/nav2.launch.py는 use_composition=False라 Nav2 노드 11개가 각각 프로세스로 뜬다.
프로세스마다 로봇의 /tf, /scan, /odom을 따로 받아서 로봇(Pi)이 같은 데이터를 11번씩 보내야 한다.
12/11 리허설에서 Pi의 create3_repub가 CPU 115%를 쓰며 /scan이 최대 2.5초 늦게 와서 Nav2가 목표를
계속 버렸다. 한 프로세스로 묶으면 로봇이 보내는 횟수가 1번으로 줄어든다.

  ros2 launch aruco_explorer nav2_composed.launch.py params_file:=.../nav2_aruco.yaml
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    # 행동 트리 파일은 설치 위치에 따라 경로가 달라서 실행할 때 패키지 경로로 채운다
    bt = PathJoinSubstitution([FindPackageShare('aruco_explorer'), 'config', 'bt_no_backup.xml'])
    params = RewrittenYaml(source_file=LaunchConfiguration('params_file'),
                           param_rewrites={'default_nav_to_pose_bt_xml': bt}, convert_types=True)
    sim = LaunchConfiguration('use_sim_time')
    nav = PathJoinSubstitution([FindPackageShare('nav2_bringup'), 'launch', 'navigation_launch.py'])
    return LaunchDescription([
        DeclareLaunchArgument('params_file'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        GroupAction([
            # turtlebot4 nav2.launch.py와 같은 리맵 (비용 지도의 scan -> /scan)
            SetRemap('/global_costmap/scan', '/scan'),
            SetRemap('/local_costmap/scan', '/scan'),
            Node(package='rclcpp_components', executable='component_container_isolated',
                 name='nav2_container', output='screen',
                 parameters=[params, {'autostart': True, 'use_sim_time': sim}],
                 arguments=['--ros-args', '--log-level', 'info']),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav),
                launch_arguments=[('use_sim_time', sim), ('params_file', params),
                                  ('use_composition', 'True'),
                                  ('container_name', 'nav2_container'),
                                  ('autostart', 'true')]),
        ]),
    ])
