from glob import glob

from setuptools import find_packages, setup

package_name = 'aruco_explorer'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'tools']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz') + glob('config/*.xml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team3',
    maintainer_email='user@example.com',
    description='TurtleBot4 autonomous exploration + ArUco marker search',
    license='MIT',
    entry_points={
        'console_scripts': [
            'detector = aruco_explorer.detector_node:main',
            'mission = aruco_explorer.mission_node:main',
        ],
    },
)
