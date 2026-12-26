#!/usr/bin/env python3
"""ROS 없이 탐색 로직을 검증하는 간이 시뮬레이터.

실행: python3 test/sim_test.py [시드 개수] [--room 가로 세로] [--clutter] [--people] [--flicker]
울퉁불퉁한 벽 + 랜덤 박스 + 크기가 다른 마커 3개 + 가짜 후보 2개를 놓고
Mission/SearchGrid/MarkerBook이 10분 안에 3개를 찾는지 본다.

  --clutter  시작 위치 주변에 책상·의자 다리 (11/16 실제 주행처럼 다리 사이에서 출발)
  --people   가장자리에 사람 다리 + SLAM 잔상 (지도에만 나타나고, 사람은 알아서 피한다고 가정)
  --flicker  지도 갱신마다 벽 표면 셀 일부가 미탐색으로 깜빡임 (실제 SLAM 지도 흉내)
  --jobs N   병렬 실행 수
  환경변수 SIM_PKG=<경로>  다른 버전의 aruco_explorer 패키지로 실행 (수정 전후 비교용)
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get('SIM_PKG') or os.path.join(os.path.dirname(__file__), '..'))
from aruco_explorer.core.grid import FREE, OCC, SearchGrid, unknown_start_region   # noqa: E402
from aruco_explorer.core.markers import MarkerBook            # noqa: E402
from aruco_explorer.core.mission import DONE, Mission          # noqa: E402
from aruco_explorer.core.geometry import wrap                  # noqa: E402

BOUNDS = (-2.0, 12.0, -5.0, 5.0)
RES = 0.05
V, W_MAX, DT = 0.25, 1.0, 0.2
SPIN_W = 0.45          # Nav2 spin 동작 속도 (영상 번짐 때문에 낮춤)
# SIM_SMOOTH=1: Nav2처럼 가면서 방향을 틂 (기본은 5cm 칸마다 멈춰서 회전)
SMOOTH = os.environ.get('SIM_SMOOTH') == '1'
# SIM_SIZES=0.10,0.14,0.18: 마커 크기 [m]
# SIM_PLANNER=frontier|frontier_spin: 탐색 방식을 frontier(explore_lite 방식)로 바꿔 비교
PLANNER = os.environ.get('SIM_PLANNER', 'nbv')
SIZES = [float(v) for v in os.environ.get('SIM_SIZES', '0.10,0.15,0.20').split(',')]  # 명세: 최소 10cm
READ_K = float(os.environ.get('SIM_READ_K', '10'))   # 판독 거리 = 크기 x READ_K


def add_clutter(g, occ, rng):
    """시작 위치 바로 옆에 책상 1개 + 의자 2개의 다리(5cm 점)를 놓는다."""
    th = rng.uniform(-math.pi, math.pi)
    c, s_ = math.cos(th), math.sin(th)
    legs = []
    for lx in (-0.55, 0.55):                    # 책상 1.2 x 0.6, 로봇은 책상 옆
        for ly in (0.3, 0.9):
            legs.append((lx, ly))
    for cx, cy in ((0.55, -0.55), (-0.6, -0.5)):  # 의자 0.4 x 0.4
        for dx in (-0.2, 0.2):
            for dy in (-0.2, 0.2):
                legs.append((cx + dx, cy + dy))
    for lx, ly in legs:
        x, y = c * lx - s_ * ly, s_ * lx + c * ly
        i, j = g.w2c(x, y)
        occ[i, j] = True


def build_world(rng, room=None, clutter=False):
    """room=(가로, 세로)를 주면 그 크기의 방에서 시작 위치를 무작위로 잡는다 (map 원점 = 시작)."""
    if room is None:
        x0, x1, y0, y1 = -1.0, 11.0, -4.0, 4.0
        bounds = BOUNDS
    else:
        sx = rng.uniform(1.0, room[0] - 1.0)
        sy = rng.uniform(1.0, room[1] - 1.0)
        x0, x1, y0, y1 = -sx, room[0] - sx, -sy, room[1] - sy
        bounds = (x0 - 1.0, x1 + 1.0, y0 - 1.0, y1 + 1.0)
    g = SearchGrid(bounds=bounds, res=RES)
    occ = np.ones((g.H, g.W), bool)
    i0, j0 = g.w2c(x0, y0)
    i1, j1 = g.w2c(x1, y1)
    occ[i0:i1, j0:j1] = False
    for _ in range(14):                      # 벽의 울퉁불퉁한 돌출부
        side = rng.integers(4)
        d = int(rng.uniform(0.2, 0.7) / RES)
        L = int(rng.uniform(0.4, 1.5) / RES)
        if side < 2:
            j = rng.integers(j0, j1 - L)
            if side == 0:
                occ[i0:i0 + d, j:j + L] = True
            else:
                occ[i1 - d:i1, j:j + L] = True
        else:
            i = rng.integers(i0, i1 - L)
            if side == 2:
                occ[i:i + L, j0:j0 + d] = True
            else:
                occ[i:i + L, j1 - d:j1] = True
    for _ in range(5 if room is None else 9):   # 박스 장애물
        w, h = (int(rng.uniform(0.4, 1.0) / RES) for _ in range(2))
        j = rng.integers(j0 + 30, j1 - 30 - w)
        i = rng.integers(i0 + 20, i1 - 20 - h)
        occ[i:i + h, j:j + w] = True
    si, sj = g.w2c(0.0, 0.0)
    occ[si - 12:si + 13, sj - 12:sj + 13] = False     # 시작 지점은 비움
    if clutter:
        add_clutter(g, occ, rng)
    g.cls = np.where(occ, OCC, FREE).astype(np.uint8)
    g._derive()
    g.has_map = True
    return g


def pick_surface(truth, rng, n, reach):
    """로봇이 정면 0.8m 지점에 설 수 있는 벽 셀 n개."""
    out = []
    import cv2
    edge = cv2.dilate((truth.cls == FREE).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ii, jj = np.nonzero((truth.cls == OCC) & edge & (np.hypot(truth.nx, truth.ny) > 0.5))
    order = rng.permutation(len(ii))
    for k in order:
        i, j = int(ii[k]), int(jj[k])
        x, y = (float(v) for v in truth.c2w(i, j))
        n_ = np.array([truth.nx[i, j], truth.ny[i, j]], float)
        fx, fy = x + 0.8 * n_[0], y + 0.8 * n_[1]
        fi, fj = truth.w2c(fx, fy)
        if not truth.inside(fi, fj) or not np.isfinite(reach[fi, fj]):
            continue
        if any(math.hypot(x - o['xy'][0], y - o['xy'][1]) < 2.0 for o in out):
            continue
        out.append({'xy': np.array([x, y]) + 0.03 * n_, 'n': n_})
        if len(out) == n:
            break
    return out


class SimNav:
    def __init__(self, truth, pose):
        self.truth, self.pose = truth, list(pose)
        self.mode, self._st = None, 'idle'
        self.path_len = 0.0

    def status(self):
        return self._st

    def cancel(self):
        self.mode, self._st = None, 'idle'

    def spin(self, angle):
        self.mode, self.remaining, self._st = 'spin', angle, 'active'
        return True

    def backup(self, dist):
        self.mode, self.remaining, self._st = 'backup', dist, 'active'
        return True

    def goto(self, x, y, yaw):
        self.goal = (x, y, yaw)
        self.df = self.truth.distance_field(x, y, min_clear=0.2)
        self.mode, self._st, self.t_fail = 'goto', 'active', 0.0

    def step(self):
        if self.mode == 'spin':
            d = math.copysign(min(SPIN_W * DT, abs(self.remaining)), self.remaining)
            self.pose[2] = wrap(self.pose[2] + d)
            self.remaining -= d
            if abs(self.remaining) <= 1e-6:
                self.mode, self._st = None, 'succeeded'
        elif self.mode == 'backup':
            d = min(0.1 * DT, self.remaining)
            x, y, yaw = self.pose
            nx, ny = x - d * math.cos(yaw), y - d * math.sin(yaw)
            i, j = self.truth.w2c(nx, ny)
            if not self.truth.inside(i, j) or self.truth.clear[i, j] < 0.17:
                self.mode, self._st = None, 'failed'     # 뒤도 막힘
                return
            self.pose[0], self.pose[1] = nx, ny
            self.path_len += d
            self.remaining -= d
            if self.remaining <= 1e-6:
                self.mode, self._st = None, 'succeeded'
        elif self.mode == 'goto':
            x, y, yaw = self.pose
            gx, gy, gyaw = self.goal
            if math.hypot(gx - x, gy - y) < 0.08:
                e = wrap(gyaw - yaw)
                if abs(e) < 0.05:
                    self.mode, self._st = None, 'succeeded'
                else:
                    self.pose[2] = wrap(yaw + max(-W_MAX * DT, min(W_MAX * DT, e)))
                return
            i, j = self.truth.w2c(x, y)
            best, bd = None, self.df[i, j] if self.truth.inside(i, j) else np.inf
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if self.truth.inside(a, b) and self.df[a, b] < bd:
                        best, bd = (a, b), self.df[a, b]
            if best is None:
                self.t_fail += DT
                if self.t_fail > 2.0:
                    self.mode, self._st = None, 'failed'
                return
            nx, ny = (float(v) for v in self.truth.c2w(*best))
            hd = math.atan2(ny - y, nx - x)
            if SMOOTH:                       # 6칸(30cm) 앞을 보고 방향을 잡음
                a, b = best
                for _ in range(6):
                    nb, nd = None, self.df[a, b]
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            u, v = a + di, b + dj
                            if self.truth.inside(u, v) and self.df[u, v] < nd:
                                nb, nd = (u, v), self.df[u, v]
                    if nb is None:
                        break
                    a, b = nb
                lx, ly = (float(v) for v in self.truth.c2w(a, b))
                hd = math.atan2(ly - y, lx - x)
            e = wrap(hd - yaw)
            if abs(e) > (1.0 if SMOOTH else 0.5):   # 크게 틀어야 할 때만 제자리 회전
                self.pose[2] = wrap(yaw + max(-W_MAX * DT, min(W_MAX * DT, e)))
                return
            self.path_len += math.hypot(nx - x, ny - y)
            new_yaw = wrap(yaw + max(-W_MAX * DT, min(W_MAX * DT, e))) if SMOOTH else hd
            self.pose = [nx, ny, new_yaw]


HARSH = os.environ.get('SIM_HARSH') == '1'   # 실제 SLAM 지도처럼 구멍 난 지도로 시험


def lidar_update(truth, known, pose, rmax=8.0):
    ang = np.arange(360) * math.pi / 180.0
    typ, r, hi, hj = truth.raycast(pose[0], pose[1], ang, rmax)
    typ, r, hi, hj = typ[0], r[0], hi[0], hj[0]
    step = RES * 0.7
    rs = np.arange(1, int(rmax / step) + 1) * step
    m = rs[None, :] < r[:, None] - 1e-6
    m[typ == FREE] = not HARSH               # 실제 SLAM은 반사 없는 광선을 빈칸으로 칠하지 않음
    xs = pose[0] + np.cos(ang)[:, None] * rs[None, :]
    ys = pose[1] + np.sin(ang)[:, None] * rs[None, :]
    j = np.floor((xs - truth.xmin) / RES).astype(int)[m]
    i = np.floor((ys - truth.ymin) / RES).astype(int)[m]
    ok = (i >= 0) & (i < truth.H) & (j >= 0) & (j < truth.W)
    known[i[ok], j[ok]] = 0
    h = typ == OCC
    known[hi[h], hj[h]] = 100


class People:
    """가장자리(벽 0.3~1.2m 안쪽)에 선 사람들의 다리. 가끔 옮겨 서고, SLAM에는 잔상이 남는다."""

    def __init__(self, truth, rng, n=10, trail=20.0):
        self.truth, self.rng, self.trail = truth, rng, trail
        band = (truth.cls == FREE) & (truth.clear > 0.3) & (truth.clear < 1.2)
        self.cand = np.argwhere(band)
        self.pos = [self._pick() for _ in range(n)]
        self.marks = []                          # (i, j, 만료 시각)

    def _pick(self):
        return tuple(self.cand[self.rng.integers(len(self.cand))])

    def step(self, t):
        for k in range(len(self.pos)):
            if self.rng.random() < 0.02:         # 평균 50초에 한 번 자리 이동
                self.pos[k] = self._pick()
        for i, j in self.pos:                    # 다리 두 개, 20cm 간격
            for dj in (0, 4):
                self.marks.append((i, j + dj, t + self.trail))
        self.marks = [m for m in self.marks if m[2] > t]

    def apply(self, fed):
        for i, j, _ in self.marks:
            if 0 <= i < fed.shape[0] and 0 <= j < fed.shape[1] and fed[i, j] == 0:
                fed[i, j] = 100


def flicker(fed, rng, rate=0.3):
    """빈칸과 맞닿은 벽 셀 일부를 미탐색으로 (SLAM 벽 표면 깜빡임)."""
    import cv2
    occ = fed == 100
    edge = occ & (cv2.dilate((fed == 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    fed[edge & (rng.random(fed.shape) < rate)] = -1


def visible(truth, pose, xy, n, hfov, max_inc_deg=60.0):
    dx, dy = xy[0] - pose[0], xy[1] - pose[1]
    rng_ = math.hypot(dx, dy)
    if rng_ < 0.3 or abs(wrap(math.atan2(dy, dx) - pose[2])) > hfov / 2:
        return None
    if (-dx * n[0] - dy * n[1]) / rng_ < math.cos(math.radians(max_inc_deg)):
        return None
    typ, r, _, _ = truth.raycast(pose[0], pose[1], np.array([math.atan2(dy, dx)]), rng_ + 0.3)
    if typ[0, 0] != FREE and r[0, 0] < rng_ - 0.15:
        return None
    return rng_


def run(seed, verbose=False, grid_kw=None, mission_kw=None, room=None,
        clutter=False, people=False, flick=False, frame_cb=None):
    rng = np.random.default_rng(seed)
    truth = build_world(rng, room, clutter)
    wrng = np.random.default_rng(seed + 1000)     # 사람·깜빡임용 (마커 배치와 분리)
    crowd = People(truth, wrng) if people else None
    reach = truth.distance_field(0.0, 0.0, min_clear=0.3)
    spots = pick_surface(truth, rng, 5, reach)
    sizes = SIZES
    markers = [dict(id=10 + k, size=sizes[k], **spots[k]) for k in range(3)]
    decoys = spots[3:]

    GridCls, MissionCls, mkw = SearchGrid, Mission, dict(mission_kw or {})
    # 커버리지 "봤다" 거리 = 실제 판독 거리 (작은 마커 / 큰 마커)
    grid_kw = dict({'r_near': min(SIZES) * READ_K, 'r_far': max(SIZES) * READ_K},
                   **(grid_kw or {}))
    if PLANNER != 'nbv':
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from frontier_baseline import FrontierGrid, FrontierMission
        GridCls, MissionCls = FrontierGrid, FrontierMission
        mkw['spin_at_goal'] = PLANNER == 'frontier_spin'
    if room is None:
        grid = GridCls(bounds=BOUNDS, res=RES, **(grid_kw or {}))
    else:                                    # 크기만 알고 시작 위치는 모르는 방식
        b, reach = unknown_start_region(room[0], room[1])
        grid = GridCls(bounds=b, reach_radius=reach, res=RES, **(grid_kw or {}))
    import json as _json
    book = MarkerBook(**_json.loads(os.environ.get('SIM_BOOK', '{}')))   # 예: SIM_BOOK='{"confirm_range": 2.0}'
    nav = SimNav(truth, (0.0, 0.0, 0.0))
    t = [0.0]
    logs = []
    mission = MissionCls(grid, book, nav, clock=lambda: t[0],
                         log=(print if verbose else logs.append), **mkw)
    known = np.full((truth.H, truth.W), -1, np.int8)
    lidar_update(truth, known, nav.pose)
    grid.update_map(known, (truth.xmin, truth.ymin), RES)
    mission.start()
    step = 0
    t_depart = None                  # 시작점에서 1m 벗어난 시각
    visit = {}                       # 0.5m 칸 -> 처음 지나간 시각
    revisit = 0.0                    # 30초 이상 지난 칸을 다시 지난 거리
    prev = list(nav.pose)
    st_time = {}                     # 상태별 시간, SEARCH는 이동/회전/정지로 나눔
    while mission.state != DONE and t[0] < 700.0:
        p0 = list(nav.pose)
        nav.step()
        t[0] += DT
        step += 1
        p = nav.pose
        mv = math.hypot(p[0] - prev[0], p[1] - prev[1])
        if mv > 0:
            key = (int(math.floor(p[0] / 0.5)), int(math.floor(p[1] / 0.5)))
            first = visit.setdefault(key, t[0])
            if t[0] - first > 30.0:
                revisit += mv
        prev = list(p)
        key2 = mission.state
        if key2 == 'SEARCH':
            key2 += ('-이동' if mv > 1e-6 else ('-회전' if abs(wrap(p[2] - p0[2])) > 1e-6
                                                  else '-정지'))
        st_time[key2] = st_time.get(key2, 0.0) + DT
        if t_depart is None and math.hypot(p[0], p[1]) > 1.0:
            t_depart = t[0]
        lidar_update(truth, known, nav.pose)
        if step % 5 == 0:
            fed = known
            if HARSH or crowd or flick:
                fed = known.copy()
            if HARSH:                         # 빈 셀의 15%를 미탐색 구멍으로
                holes = (np.random.default_rng(7).random(known.shape) < 0.15) & (known == 0)
                fed[holes] = -1
            if crowd is not None:
                crowd.step(t[0])
                crowd.apply(fed)
            if flick:
                flicker(fed, wrng)
            grid.update_map(fed, (truth.xmin, truth.ymin), RES)
        p = nav.pose
        for m in markers:
            r = visible(truth, p, m['xy'], m['n'], grid.hfov)
            if r is None:
                continue
            m['min_r'] = min(m.get('min_r', 9e9), r)
            if r <= m['size'] * READ_K and 'seen_t' not in m:
                m['seen_t'] = t[0]
            noisy = m['xy'] + rng.normal(0, 0.02, 2)
            if r <= m['size'] * READ_K:
                d = (m['xy'] - np.array(p[:2])) / r
                book.add_marker_obs(m['id'], noisy, m['n'], r, ((p[0], p[1]), d), m['size'],
                                    flat=True)
            elif r <= m['size'] * READ_K * 1.5:
                book.add_suspect_obs(noisy, m['n'], 0.5)
        for d_ in decoys:
            r = visible(truth, p, d_['xy'], d_['n'], grid.hfov)
            if r is not None and r <= 3.0:
                book.add_suspect_obs(d_['xy'] + rng.normal(0, 0.02, 2), d_['n'], 0.3)
        mission.tick(tuple(p))
        if frame_cb is not None and frame_cb(t[0], truth, grid, nav, markers, book, mission) is False:
            break                             # 보기 창에서 q를 누름
    rep = book.report()
    errs = []
    for m in markers:
        e = [math.hypot(r['x'] - m['xy'][0], r['y'] - m['xy'][1])
             for r in rep if r['id'] == m['id'] and r['confirmed']]
        errs.append(e[0] if e else None)
    found = sum(e is not None for e in errs)
    text = [str(x) for x in logs]
    return {'seed': seed, 'found': found, 'time': mission.elapsed(),
            'path': nav.path_len, 'errs': errs, 'reason': mission.reason,
            'cov': grid.stats(), 'sweeps': mission.sweeps,
            'depart': t_depart, 'revisit': revisit,
            'n_tighten': sum('남은 벽 없음' in x for x in text),
            'n_stuck': sum('정체 감지' in x for x in text),
            'n_turns': getattr(mission, 'n_turns', 0),
            'n_escapes': getattr(mission, 'n_escapes', 0), 'st_time': st_time,
            'mk': [{'size': m['size'], 'found': e is not None, 'seen_t': m.get('seen_t'),
                    'min_r': m.get('min_r'),
                    'count': book.markers.get(m['id'], {}).get('count', 0),
                    'attempts': book.markers.get(m['id'], {}).get('attempts', 0)}
                   for m, e in zip(markers, errs)]}


def _run_kw(kw):
    return run(**kw)


def summarize(rs, label=''):
    n = len(rs)
    ok = sum(r['found'] == 3 for r in rs)
    t3 = [r['time'] for r in rs if r['found'] == 3]
    dep = [r['depart'] for r in rs]
    nodep = sum(d is None for d in dep)
    dep_ok = [d for d in dep if d is not None]
    print(f"[{label}] 3개 모두 {ok}/{n} | 찾은 마커 평균 {np.mean([r['found'] for r in rs]):.2f} | "
          f"성공 시 평균 {np.mean(t3) if t3 else float('nan'):.0f}s | "
          f"출발(1m) 평균 {np.mean(dep_ok) if dep_ok else float('nan'):.0f}s, 못 떠남 {nodep} | "
          f"이동 {np.mean([r['path'] for r in rs]):.0f}m, 되돌아감 "
          f"{np.mean([r['revisit'] / max(r['path'], 1e-6) for r in rs]):.0%} | "
          f"기준조이기 {np.mean([r['n_tighten'] for r in rs]):.1f}회, 재순찰 "
          f"{np.mean([r['sweeps'] for r in rs]):.1f}회, 정체 {np.mean([r['n_stuck'] for r in rs]):.1f}회")
    for sz in sorted({m['size'] for r in rs for m in r['mk']}):
        ms = [m for r in rs for m in r['mk'] if m['size'] == sz]
        miss = [m for m in ms if not m['found']]
        never = sum(m['min_r'] is None for m in miss)          # 시야에 한 번도 안 들어옴
        far = sum(m['min_r'] is not None and m['seen_t'] is None for m in miss)  # 들어왔지만 못 읽을 거리
        read = sum(m['seen_t'] is not None for m in miss)       # ID는 읽혔는데 확정 실패
        print(f"    {sz * 100:.0f}cm 마커: 확정 {len(ms) - len(miss)}/{len(ms)} | 놓친 것 중 "
              f"시야에 한 번도 없음 {never}, 보였지만 읽기엔 멀었음 {far}, 읽혔는데 확정 실패 {read}")
    keys = sorted({k for r in rs for k in r['st_time']})
    tot = sum(sum(r['st_time'].values()) for r in rs)
    print('    시간 비율: ' + ', '.join(
        f"{k} {sum(r['st_time'].get(k, 0) for r in rs) / tot:.0%}" for k in keys))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('n', nargs='?', type=int, default=6)
    ap.add_argument('room_w', nargs='?', type=float)      # 옛 사용법 호환: sim_test.py 8 18.6 9.1
    ap.add_argument('room_h', nargs='?', type=float)
    ap.add_argument('--room', nargs=2, type=float)
    ap.add_argument('--clutter', action='store_true')
    ap.add_argument('--people', action='store_true')
    ap.add_argument('--flicker', action='store_true')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--label', default='')
    ap.add_argument('--read-k', type=float, default=10.0,
                    help='판독 거리 = 마커 크기 x 이 값 (실측 근거: 가제보 x10, 이전 모델 x30은 낙관적)')
    ap.add_argument('--grid', nargs='*', default=[], help='SearchGrid 인자 덮어쓰기, 예: w_heading=0.3')
    a = ap.parse_args()
    READ_K = a.read_k
    room = tuple(a.room) if a.room else ((a.room_w, a.room_h) if a.room_h else None)
    gkw = {k: float(v) for k, v in (x.split('=') for x in a.grid)} or None
    kws = [dict(seed=s, verbose=(a.n == 1 and a.jobs == 1), room=room, clutter=a.clutter,
                people=a.people, flick=a.flicker, grid_kw=gkw) for s in range(a.n)]
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.jobs) as ex:
            rs = list(ex.map(_run_kw, kws))
    else:
        rs = [run(**k) for k in kws]
    for r in rs:
        e = ', '.join('-' if v is None else f'{v * 100:.0f}cm' for v in r['errs'])
        dep = '-' if r['depart'] is None else f"{r['depart']:.0f}s"
        print(f"seed {r['seed']}: {r['found']}/3  {r['time']:.0f}s  이동 {r['path']:.0f}m  "
              f"출발 {dep}  되돌아감 {r['revisit']:.0f}m  오차[{e}]  "
              f"벽 커버 far {r['cov']['far']:.0%} near {r['cov']['near']:.0%}  ({r['reason']})")
    summarize(rs, a.label)
