#!/usr/bin/env python3
"""Gazebo(Harmonic)용 '자율주행스튜디오 흉내' 월드 생성.

  python3 tools/make_gz_studio.py                  # 매번 새 랜덤 월드 -> ~/gz_aruco/studio/studio.sdf
  python3 tools/make_gz_studio.py --seed 1234      # 같은 월드 다시 만들기 (시드는 truth.json에 기록됨)
  python3 tools/make_gz_studio.py --no-clutter --size-range 0.15 0.25

구성 (월드 좌표 = 로봇 시작 위치가 원점, 시작 방향 +x = SLAM map 좌표와 같음):
  - 20.2 x 11.4 m 외벽 (높이 1m)
  - 랜덤 박스 6~10개 (시작 위치 2.5m 안에는 안 놓음)
  - 시작 위치 옆 책상 1개 + 의자 2개 (다리 = 가는 기둥)  -> --no-clutter로 끔
  - ArUco 마커 3개 (DICT_ARUCO_ORIGINAL, ID·크기·위치 랜덤) : 벽 2개 + 박스 면 1개, 안쪽을 향함
  - truth.json: 마커 ID와 정답 위치 (채점용, tools/score_run.py)

가제보 카메라는 320x240이라 실제 고해상도 카메라보다 훨씬 가까이서만 읽힌다.
그래서 기본 마커 크기를 20~30cm로 키워 실제 '10cm 마커 + 고해상도'와 비슷한 인식 거리로 맞춘다.
월드 이름은 항상 --name(기본 studio)이라 실행 명령이 매번 같다:
  cd ~/gz_aruco/studio && ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py world:=studio slam:=true nav2:=true
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=None, help='생략하면 매번 랜덤')
ap.add_argument('--size-range', type=float, nargs=2, default=(0.20, 0.30),
                help='마커 크기 범위 [m] (마커마다 랜덤)')
ap.add_argument('--sizes', type=float, nargs=3, default=None, help='마커 크기를 직접 지정')
ap.add_argument('--boxes', type=int, default=None, help='박스 개수 (생략하면 6~10 랜덤)')
ap.add_argument('--name', default='studio', help='월드 이름 = 폴더 이름')
ap.add_argument('--no-clutter', action='store_true')
ap.add_argument('--rtf', type=float, default=1.0, help='가제보 실시간 비율 목표 (12/11, 2.0이면 2배속 시도)')
ap.add_argument('--lwall', action='store_true', help='ㄱ자 칸막이를 두고 마커 하나를 튀어나온 모서리 옆면(윗면)에 붙인다 (12/11)')
ap.add_argument('--corner', action='store_true', help='벽 마커 하나를 방 구석 0.3~0.8m 안에 둔다 (12/11)')
ap.add_argument('--out', default='~/gz_aruco')
ap.add_argument('--mirror', action='store_true', help='마커 텍스처 좌우 반전 (거울상으로 보일 때)')
a = ap.parse_args()

if a.seed is None:
    a.seed = int(np.random.SeedSequence().entropy % 1_000_000)
rng = np.random.default_rng(a.seed)
if a.boxes is None:
    a.boxes = int(rng.integers(6, 11))
if a.sizes is None:
    a.sizes = [round(float(v), 3) for v in rng.uniform(*a.size_range, 3)]
name = a.name
out = os.path.join(os.path.expanduser(a.out), name)
os.makedirs(out, exist_ok=True)
for f in os.listdir(out):                       # 이전 월드의 마커 그림 정리
    if f.startswith('aruco_') and f.endswith('.png'):
        os.remove(os.path.join(out, f))

# 스튜디오: 로봇 시작점(0,0)이 왼쪽 아래 모서리에서 (4, 3)m 들어온 곳
X0, Y0, LX, LY = -4.0, -3.0, 20.2, 11.4
X1, Y1 = X0 + LX, Y0 + LY
WALL_T, WALL_H = 0.1, 1.0

parts = []


def box(nm, x, y, yaw, sx, sy, sz, rgb=(0.8, 0.8, 0.8), z=None):
    z = sz / 2 if z is None else z
    c = ' '.join(f'{v:.3f}' for v in rgb)
    parts.append(f'''
    <model name="{nm}"><static>true</static><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>
          <material><diffuse>{c} 1</diffuse><ambient>{c} 1</ambient></material></visual>
      </link></model>''')


def cyl(nm, x, y, r, h):
    parts.append(f'''
    <model name="{nm}"><static>true</static><pose>{x:.3f} {y:.3f} {h / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>
          <material><diffuse>0.3 0.3 0.3 1</diffuse><ambient>0.3 0.3 0.3 1</ambient></material></visual>
      </link></model>''')


# 외벽
box('wall_s', (X0 + X1) / 2, Y0 - WALL_T / 2, 0, LX + 2 * WALL_T, WALL_T, WALL_H)
box('wall_n', (X0 + X1) / 2, Y1 + WALL_T / 2, 0, LX + 2 * WALL_T, WALL_T, WALL_H)
box('wall_w', X0 - WALL_T / 2, (Y0 + Y1) / 2, 0, WALL_T, LY, WALL_H)
box('wall_e', X1 + WALL_T / 2, (Y0 + Y1) / 2, 0, WALL_T, LY, WALL_H)

# 박스
boxes = []
tries = 0
while len(boxes) < a.boxes and tries < 1000:
    tries += 1
    sx, sy = rng.uniform(0.5, 1.2, 2)
    x = rng.uniform(X0 + 1.5, X1 - 1.5)
    y = rng.uniform(Y0 + 1.5, Y1 - 1.5)
    if math.hypot(x, y) < 2.5:
        continue
    if any(abs(x - b[0]) < (sx + b[2]) / 2 + 1.2 and abs(y - b[1]) < (sy + b[3]) / 2 + 1.2
           for b in boxes):
        continue
    boxes.append((x, y, sx, sy))
    box(f'box_{len(boxes)}', x, y, 0, sx, sy, 0.8, (0.65, 0.5, 0.35))

# ㄱ자 칸막이: 윗변(가로 3m)과 오른변(세로 2.5m), 튀어나온 모서리 = 오른쪽 위 (lx, ly)
lwall = None
if a.lwall:
    for _ in range(500):
        lx = rng.uniform(X0 + 5.0, X1 - 2.0)
        ly = rng.uniform(Y0 + 4.0, Y1 - 2.0)
        if math.hypot(lx - 1.5, ly + 1.25) < 4.0:
            continue
        if all(not (lx - 3.0 - 1.2 < b[0] < lx + 1.2 and ly - 2.5 - 1.2 < b[1] < ly + 1.2) for b in boxes):
            break
    box('lwall_top', lx - 1.5, ly - WALL_T / 2, 0, 3.0, WALL_T, WALL_H, (0.7, 0.7, 0.75))
    box('lwall_right', lx - WALL_T / 2, ly - 1.25, 0, WALL_T, 2.5, WALL_H, (0.7, 0.7, 0.75))
    lwall = (lx, ly)

# 책상·의자 (다리 사이에서 출발). 독이 +x 쪽에 있으므로 뒤쪽(-x)과 옆에 둔다
if not a.no_clutter:
    def desk(cx, cy, w, d, h, top, nm):
        for k, (dx, dy) in enumerate(((-w / 2, -d / 2), (w / 2, -d / 2), (-w / 2, d / 2), (w / 2, d / 2))):
            cyl(f'{nm}_leg{k}', cx + dx, cy + dy, 0.025, h)
        box(f'{nm}_top', cx, cy, 0, w + 0.1, d + 0.1, 0.04, (0.55, 0.45, 0.3), z=h + 0.02)
        _ = top
    desk(-0.6, 0.75, 1.2, 0.6, 0.72, True, 'desk')
    desk(-0.7, -0.75, 0.4, 0.4, 0.45, True, 'chair1')
    desk(0.5, -0.8, 0.4, 0.4, 0.45, True, 'chair2')

# 마커
aru = cv2.aruco
D = (aru.getPredefinedDictionary(aru.DICT_ARUCO_ORIGINAL)
     if hasattr(aru, 'getPredefinedDictionary') else aru.Dictionary_get(aru.DICT_ARUCO_ORIGINAL))
ids = []
while len(ids) < 3:
    i = int(rng.integers(1, 1023))                  # 0, 1023은 오검출과 헷갈려서 시험에서 뺌
    if i not in ids:
        ids.append(i)


def marker(mid, size, x, y, yaw):
    """(x,y)에 바닥까지 닿는 판을 세우고, yaw 방향(+x면)으로 마커를 붙인다."""
    img = (aru.generateImageMarker(D, mid, 512) if hasattr(aru, 'generateImageMarker')
           else aru.drawMarker(D, mid, 512))
    pad = 64
    tex = np.full((512 + 2 * pad, 512 + 2 * pad), 255, np.uint8)
    tex[pad:-pad, pad:-pad] = img
    if a.mirror:
        tex = tex[:, ::-1]
    png = os.path.join(out, f'aruco_{mid}.png')
    cv2.imwrite(png, tex)
    s = size * (512 + 2 * pad) / 512
    t = 0.03
    ph = max(0.35 + s / 2 + 0.1, 0.6)
    pw = s + 0.1
    hz = max(0.3, s / 2 + 0.05)                      # 마커 중심 높이
    parts.append(f'''
    <model name="aruco_{mid}"><static>true</static><pose>{x:.3f} {y:.3f} 0 0 0 {yaw:.4f}</pose>
      <link name="link">
        <collision name="c"><pose>0 0 {ph / 2:.3f} 0 0 0</pose>
          <geometry><box><size>{t} {pw:.3f} {ph:.3f}</size></box></geometry></collision>
        <visual name="panel"><pose>0 0 {ph / 2:.3f} 0 0 0</pose>
          <geometry><box><size>{t} {pw:.3f} {ph:.3f}</size></box></geometry>
          <material><diffuse>0.85 0.85 0.85 1</diffuse><ambient>0.85 0.85 0.85 1</ambient></material></visual>
        <visual name="marker"><pose>{t / 2 + 0.001:.4f} 0 {hz:.3f} 0 0 0</pose>
          <geometry><box><size>0.001 {s:.4f} {s:.4f}</size></box></geometry>
          <material><diffuse>1 1 1 1</diffuse><ambient>1 1 1 1</ambient>
            <pbr><metal><albedo_map>file://{png}</albedo_map><metalness>0.0</metalness>
            <roughness>1.0</roughness></metal></pbr></material></visual>
      </link></model>''')
    fx, fy = x + (t / 2) * math.cos(yaw), y + (t / 2) * math.sin(yaw)
    return {'id': mid, 'size': size, 'x': round(fx, 3), 'y': round(fy, 3)}


truth = []
walls = [('s', (X0 + 1.5, X1 - 1.5), Y0 + 0.02, math.pi / 2),
         ('n', (X0 + 1.5, X1 - 1.5), Y1 - 0.02, -math.pi / 2),
         ('w', (Y0 + 1.5, Y1 - 1.5), X0 + 0.02, 0.0),
         ('e', (Y0 + 1.5, Y1 - 1.5), X1 - 0.02, math.pi)]
order = rng.permutation(4)[:2]
for k, wi in enumerate(order):
    nm, (lo, hi), c, yaw = walls[wi]
    if lwall is not None and k == 0:     # 윗면(+y를 향함), 모서리에서 0.3~0.8m
        d = rng.uniform(0.3, 0.8)
        truth.append(marker(ids[k], a.sizes[k], lwall[0] - d, lwall[1] + 0.02, math.pi / 2))
        continue
    for _ in range(100):
        v = rng.uniform(lo, hi)
        if a.corner and k == 0:          # 구석: 벽 끝(모서리)에서 0.3~0.8m
            e0, e1 = lo - 1.5, hi + 1.5
            d = rng.uniform(0.3, 0.8)
            v = e0 + d if rng.random() < 0.5 else e1 - d
        x, y = (v, c) if nm in 'sn' else (c, v)
        if a.corner and k == 0 and all(math.hypot(x - b[0], y - b[1]) > 1.0 for b in boxes):
            break
        if math.hypot(x, y) > 4.0 and all(math.hypot(x - b[0], y - b[1]) > 1.5 for b in boxes):
            break
    truth.append(marker(ids[k], a.sizes[k], x, y, yaw))
bx, by, bsx, bsy = boxes[int(rng.integers(len(boxes)))]
side = int(rng.integers(4))
x, y, yaw = [(bx + bsx / 2 + 0.02, by, 0.0), (bx - bsx / 2 - 0.02, by, math.pi),
             (bx, by + bsy / 2 + 0.02, math.pi / 2), (bx, by - bsy / 2 - 0.02, -math.pi / 2)][side]
truth.append(marker(ids[2], a.sizes[2], x, y, yaw))

sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{name}">
    <physics type="ode"><max_step_size>0.003</max_step_size><real_time_factor>{a.rtf}</real_time_factor></physics>
    <plugin name="gz::sim::systems::Physics" filename="gz-sim-physics-system" />
    <plugin name="gz::sim::systems::UserCommands" filename="gz-sim-user-commands-system" />
    <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system" />
    <plugin name="gz::sim::systems::Contact" filename="gz-sim-contact-system" />
    <scene><ambient>1 1 1 1</ambient><background>0.8 0.8 0.85 1</background>
      <shadows>0</shadows><grid>false</grid></scene>
    <model name="ground_plane"><static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>
          <material><diffuse>0.55 0.55 0.55 1</diffuse><ambient>0.55 0.55 0.55 1</ambient></material></visual>
      </link></model>
{''.join(parts)}
  </world>
</sdf>
'''
path = os.path.join(out, name + '.sdf')
with open(path, 'w') as f:
    f.write(sdf)
with open(os.path.join(out, 'truth.json'), 'w') as f:
    json.dump({'world': name, 'seed': a.seed, 'boxes': a.boxes, 'markers': truth}, f, indent=2)
print(path)
print(f'시드 {a.seed}, 박스 {a.boxes}개 (같은 월드: --seed {a.seed})')
for m in truth:
    print(f"  ID {m['id']:4d}  {m['size'] * 100:.0f}cm  ({m['x']:.2f}, {m['y']:.2f})")
print(f"실행: cd {out} && ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py "
      f"world:={name} slam:=true nav2:=true")
