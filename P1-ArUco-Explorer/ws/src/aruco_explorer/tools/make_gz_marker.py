#!/usr/bin/env python3
"""Gazebo(Harmonic)용 ArUco 마커 패널 모델 생성.

바닥부터 올라오는 판(LiDAR에 잡힘) 앞면에 ArUco 마커를 붙인 모델을 만든다.

  python3 tools/make_gz_marker.py --id 7 --size 0.15 --out ~/gz_markers
  python3 tools/make_gz_marker.py --id 23 --size 0.08 --height 0.25 --out ~/gz_markers

출력: ~/gz_markers/aruco_7/model.sdf, aruco_7.png
스폰 (Gazebo가 켜진 상태에서):
  ros2 run ros_gz_sim create -file ~/gz_markers/aruco_7/model.sdf -name aruco_7 -x 2.0 -y 1.0 -Y 3.14
  -Y: 마커 면이 바라보는 방향 [rad]. 마커는 모델의 +x 쪽 면에 붙음 → 로봇 쪽을 향하게 돌릴 것
마커가 거울처럼 뒤집혀 보여서 인식이 안 되면 --mirror 를 붙여 다시 만들 것.
"""
import argparse
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--id', type=int, required=True)
ap.add_argument('--size', type=float, default=0.15, help='마커 한 변 [m] (검은 테두리 포함)')
ap.add_argument('--height', type=float, default=0.30, help='마커 중심 높이 [m]')
ap.add_argument('--out', default='~/gz_markers')
ap.add_argument('--mirror', action='store_true', help='텍스처 좌우 반전')
a = ap.parse_args()

aru = cv2.aruco
d = (aru.getPredefinedDictionary(aru.DICT_ARUCO_ORIGINAL)
     if hasattr(aru, 'getPredefinedDictionary') else aru.Dictionary_get(aru.DICT_ARUCO_ORIGINAL))
img = (aru.generateImageMarker(d, a.id, 512) if hasattr(aru, 'generateImageMarker')
       else aru.drawMarker(d, a.id, 512))
pad = 64                                    # 흰 여백 (마커 둘레 1/8)
tex = np.full((512 + 2 * pad, 512 + 2 * pad), 255, np.uint8)
tex[pad:-pad, pad:-pad] = img
if a.mirror:
    tex = tex[:, ::-1]

name = f'aruco_{a.id}'
out = os.path.join(os.path.expanduser(a.out), name)
os.makedirs(out, exist_ok=True)
png = os.path.abspath(os.path.join(out, name + '.png'))
cv2.imwrite(png, tex)

s = a.size * (512 + 2 * pad) / 512          # 흰 여백 포함한 텍스처 한 변
panel_w = s + 0.10
panel_h = max(a.height + s / 2 + 0.10, 0.5)
t = 0.04                                    # 판 두께
sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="panel_col">
        <pose>0 0 {panel_h / 2:.4f} 0 0 0</pose>
        <geometry><box><size>{t} {panel_w:.4f} {panel_h:.4f}</size></box></geometry>
      </collision>
      <visual name="panel">
        <pose>0 0 {panel_h / 2:.4f} 0 0 0</pose>
        <geometry><box><size>{t} {panel_w:.4f} {panel_h:.4f}</size></box></geometry>
        <material><diffuse>0.75 0.75 0.75 1</diffuse><ambient>0.75 0.75 0.75 1</ambient></material>
      </visual>
      <visual name="marker">
        <pose>{t / 2 + 0.001:.4f} 0 {a.height:.4f} 0 0 0</pose>
        <geometry><box><size>0.001 {s:.4f} {s:.4f}</size></box></geometry>
        <material>
          <diffuse>1 1 1 1</diffuse>
          <ambient>1 1 1 1</ambient>
          <pbr><metal>
            <albedo_map>file://{png}</albedo_map>
            <metalness>0.0</metalness>
            <roughness>1.0</roughness>
          </metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
'''
with open(os.path.join(out, 'model.sdf'), 'w') as f:
    f.write(sdf)
print(os.path.join(out, 'model.sdf'))
print(f'ros2 run ros_gz_sim create -file {os.path.join(out, "model.sdf")} -name {name} '
      f'-x 2.0 -y 0.0 -z 0.0 -Y 3.1416')
