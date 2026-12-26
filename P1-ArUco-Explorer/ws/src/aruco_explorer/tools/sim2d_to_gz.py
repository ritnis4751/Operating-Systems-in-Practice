#!/usr/bin/env python3
"""2D 시뮬레이터(test/sim_test.py)의 월드를 같은 시드 그대로 가제보 월드로 만든다.

  python3 tools/sim2d_to_gz.py 13            # -> ~/gz_aruco/s2d/s2d.sdf + truth.json
2D 시뮬레이터와 같게: 방 18.6 x 9.1 m, 시작 위치 무작위, 벽 돌출부 14개, 박스 9개,
시작 위치 옆 책상·의자 다리, 마커 3개(ID 10/11/12, 크기 SIM_SIZES 기본 10/15/20cm).
map 원점 = 시작 위치, 시작 방향 = +x (2D 시뮬레이터와 같음).
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'test'))
sys.path.insert(0, os.path.join(HERE, '..'))
import sim_test as S                                  # noqa: E402
from aruco_explorer.core.grid import OCC              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('seed', type=int)
ap.add_argument('--room', type=float, nargs=2, default=(18.6, 9.1))
ap.add_argument('--name', default='s2d')
ap.add_argument('--out', default='~/gz_aruco')
a = ap.parse_args()

# sim_test.run과 같은 순서로 난수를 써야 같은 월드가 나온다
rng = np.random.default_rng(a.seed)
truth = S.build_world(rng, tuple(a.room), clutter=True)
reach = truth.distance_field(0.0, 0.0, min_clear=0.3)
spots = S.pick_surface(truth, rng, 5, reach)
markers = [dict(id=10 + k, size=S.SIZES[k], **spots[k]) for k in range(3)]

out = os.path.join(os.path.expanduser(a.out), a.name)
os.makedirs(out, exist_ok=True)
for f in os.listdir(out):
    if f.startswith('aruco_') and f.endswith('.png'):
        os.remove(os.path.join(out, f))

parts = []


def box(nm, x, y, sx, sy, sz, rgb=(0.75, 0.72, 0.68)):
    c = ' '.join(f'{v:.3f}' for v in rgb)
    parts.append(f'''
    <model name="{nm}"><static>true</static><pose>{x:.3f} {y:.3f} {sz / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>
          <material><diffuse>{c} 1</diffuse><ambient>{c} 1</ambient></material></visual>
      </link></model>''')


def cyl(nm, x, y, r=0.025, h=0.6):
    parts.append(f'''
    <model name="{nm}"><static>true</static><pose>{x:.3f} {y:.3f} {h / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>
          <material><diffuse>0.3 0.3 0.3 1</diffuse><ambient>0.3 0.3 0.3 1</ambient></material></visual>
      </link></model>''')


# ---- 장애물: 방 안쪽 + 테두리 2칸만 사각형으로 묶어서 만든다 ----
occ = truth.cls == OCC
free = ~occ
fi, fj = np.nonzero(free)
i0, i1, j0, j1 = fi.min() - 2, fi.max() + 3, fj.min() - 2, fj.max() + 3
sub = occ[i0:i1, j0:j1].copy()
res = truth.res
# 다리(작은 점)는 원기둥으로 따로
n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
for k in range(1, n_lab):
    if stats[k, cv2.CC_STAT_AREA] <= 2:
        ii, jj = np.nonzero(lab == k)
        x, y = truth.c2w(ii.mean() + i0, jj.mean() + j0)
        cyl(f'leg_{k}', float(x), float(y))
        sub[lab == k] = False
# 나머지는 가로 줄 단위 → 같은 줄 구간이 이어지면 세로로 합침
rects = []
open_runs = {}
for i in range(sub.shape[0] + 1):
    runs = set()
    if i < sub.shape[0]:
        row = np.concatenate([[False], sub[i], [False]])
        d = np.diff(row.astype(np.int8))
        runs = set(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
    nxt = {}
    for r, start in open_runs.items():
        if r in runs:
            nxt[r] = start
        else:
            rects.append((start, i, r[0], r[1]))
    for r in runs:
        if r not in nxt:
            nxt[r] = i
    open_runs = nxt
for k, (ra, rb, ca, cb) in enumerate(rects):
    x0, y0 = truth.c2w(ra + i0, ca + j0)
    x1, y1 = truth.c2w(rb - 1 + i0, cb - 1 + j0)
    box(f'blk_{k}', (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + res, y1 - y0 + res, 0.8)

# ---- 마커 ----
aru = cv2.aruco
D = (aru.getPredefinedDictionary(aru.DICT_ARUCO_ORIGINAL)
     if hasattr(aru, 'getPredefinedDictionary') else aru.Dictionary_get(aru.DICT_ARUCO_ORIGINAL))
tr = []
for m in markers:
    mid, size = m['id'], m['size']
    nx, ny = m['n']
    yaw = math.atan2(ny, nx)
    img = (aru.generateImageMarker(D, mid, 512) if hasattr(aru, 'generateImageMarker')
           else aru.drawMarker(D, mid, 512))
    pad = 64
    tex = np.full((512 + 2 * pad, 512 + 2 * pad), 255, np.uint8)
    tex[pad:-pad, pad:-pad] = img
    png = os.path.join(out, f'aruco_{mid}.png')
    cv2.imwrite(png, tex)
    s = size * (512 + 2 * pad) / 512
    t = 0.03
    ph = max(0.35 + s / 2 + 0.1, 0.6)
    pw = s + 0.1
    hz = max(0.3, s / 2 + 0.05)
    # 판 뒷면이 장애물 표면에 닿게: 2D 표면점은 셀 중심 + 3cm (셀 경계에서 약 0.5cm 밖)
    x, y = m['xy'][0] + (t / 2 - 0.005) * nx, m['xy'][1] + (t / 2 - 0.005) * ny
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
    fx, fy = x + (t / 2) * nx, y + (t / 2) * ny
    tr.append({'id': mid, 'size': size, 'x': round(fx, 3), 'y': round(fy, 3)})

sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{a.name}">
    <physics type="ode"><max_step_size>0.003</max_step_size><real_time_factor>1.0</real_time_factor></physics>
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
with open(os.path.join(out, a.name + '.sdf'), 'w') as f:
    f.write(sdf)
with open(os.path.join(out, 'truth.json'), 'w') as f:
    json.dump({'world': a.name, 'seed': a.seed, 'source': 'sim2d', 'markers': tr}, f, indent=2)
print(f'2D 시드 {a.seed}: 사각형 {len(rects)}개, 마커 ' +
      ', '.join(f"ID {m['id']} {m['size'] * 100:.0f}cm ({m['x']:.2f}, {m['y']:.2f})" for m in tr))
