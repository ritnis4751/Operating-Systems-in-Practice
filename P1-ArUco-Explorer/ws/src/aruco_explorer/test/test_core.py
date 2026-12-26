#!/usr/bin/env python3
"""검출기/기하 계산 단위 시험 (ROS 불필요). 실행: python3 test/test_core.py"""
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from aruco_explorer.core.detect import ArucoDetector           # noqa: E402
from aruco_explorer.core.geometry import ray_hit, triangulate, wall_normal  # noqa: E402
from aruco_explorer.core.grid import FREE, OCC, SearchGrid  # noqa: E402

a = cv2.aruco
DICT = (a.getPredefinedDictionary(a.DICT_ARUCO_ORIGINAL) if hasattr(a, 'getPredefinedDictionary')
        else a.Dictionary_get(a.DICT_ARUCO_ORIGINAL))


def marker_img(i, n=280):
    m = (a.generateImageMarker(DICT, i, n) if hasattr(a, 'generateImageMarker')
         else a.drawMarker(DICT, i, n))
    out = np.full((n + 80, n + 80), 255, np.uint8)
    out[40:-40, 40:-40] = m
    return out


def scene(items, w=1280, h=720, seed=0):
    """items: [(id 또는 None, 중심 x, y, 한 변 px, 좌우 기울기)]. None이면 무늬 없는 검은 사각형."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 150, np.uint8)
    cv2.rectangle(img, (0, 500), (w, h), 90, -1)
    for mid, cx, cy, side, skew in items:
        if mid is None:
            src = np.full((360, 360), 255, np.uint8)
            src[40:-40, 40:-40] = 0
        else:
            src = marker_img(mid)
        s = side * 360 / 280 / 2
        k = 1.0 - skew
        dst = np.float32([[cx - s * k, cy - s], [cx + s * k, cy - s * (1 - 0.3 * skew)],
                          [cx + s * k, cy + s * (1 - 0.3 * skew)], [cx - s * k, cy + s]])
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]), dst)
        warped = cv2.warpPerspective(src, M, (w, h), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(src, 255), M, (w, h))
        img[mask > 127] = (warped[mask > 127] * 0.75 + 30).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_detect():
    det = ArucoDetector()
    img = scene([(7, 200, 300, 80, 0.0), (23, 500, 280, 36, 0.3), (42, 800, 320, 20, 0.0),
                 (99, 1000, 300, 13, 0.0), (None, 1150, 300, 50, 0.0)])
    t = time.time()
    markers, suspects = det.detect(img)
    ms = (time.time() - t) * 1000
    ids = sorted(m['id'] for m in markers)
    print(f'  OpenCV {cv2.__version__}: {ms:.0f}ms  ids={ids}  후보 {len(suspects)}개 '
          f'{[(round(float(s["corners"][:,0].mean())), round(s["side_px"])) for s in suspects]}')
    assert {7, 23, 42} <= set(ids), ids
    assert all(abs(s['corners'][:, 0].mean() - 1150) > 60 for s in suspects), \
        '무늬 없는 사각형이 후보로 잡힘'
    base = ArucoDetector(upscale=1.0, use_clahe=False, min_perimeter_rate=0.03,
                         thresh_win_max=23, suspect_enable=False)
    ids0 = sorted(m['id'] for m in base.detect(img)[0])
    print(f'  (기본 설정 한 번만 돌리면 ids={ids0})')
    # 멀어서 ID가 안 읽히는 크기에서 후보로라도 잡히는지
    for side in (16, 13, 11, 9):
        im = scene([(7, 400, 300, side, 0.0), (23, 800, 300, side, 0.0)], seed=side)
        mk, sp = det.detect(im)
        print(f'  한 변 {side}px: ID {sorted(m["id"] for m in mk)}, 후보 {len(sp)}')


def test_geometry():
    wall = np.stack([np.full(41, 2.0), np.linspace(-1, 1, 41)], axis=1)   # x=2 벽
    d = np.array([math.cos(0.2), math.sin(0.2)])
    t, xy = ray_hit(wall, (0, 0), d)
    assert abs(xy[0] - 2.0) < 0.03 and abs(xy[1] - 2 * math.tan(0.2)) < 0.05, xy
    n = wall_normal(wall, xy, (0, 0))
    assert n is not None and n[0] < -0.98, n
    assert ray_hit(wall, (0, 0), np.array([-1.0, 0.0])) is None
    target = np.array([3.0, 1.0])
    origins = [(0, 0), (1, -1), (2, 2.5)]
    dirs = [(target - np.array(o)) / np.linalg.norm(target - np.array(o)) for o in origins]
    p, rms = triangulate(origins, dirs)
    assert np.linalg.norm(p - target) < 1e-6 and rms < 1e-6
    assert triangulate(origins[:1] * 3, dirs[:1] * 3) is None
    print('  기하 계산 OK')


def _room_map(free_rects, legs=(), size=8.0, res=0.05):
    """원점이 가운데인 size x size m 지도. free_rects 안은 빈칸, 테두리는 벽, legs는 5cm 점."""
    n = int(size / res)
    m = np.full((n, n), -1, np.int8)
    o = -size / 2
    for x0, y0, x1, y1 in free_rects:
        j0, j1 = int((x0 - o) / res), int((x1 - o) / res)
        i0, i1 = int((y0 - o) / res), int((y1 - o) / res)
        m[i0 - 2:i1 + 2, j0 - 2:j1 + 2] = 100
        m[i0:i1, j0:j1] = 0
    for x, y in legs:
        m[int((y - o) / res), int((x - o) / res)] = 100
    return m, (o, o)


def test_grid():
    res = 0.05
    # 다리(5cm 점)는 작은 장애물로 분류되고 커버리지 대상에서 빠짐
    legs = [(0.5, 0.4), (0.5, -0.4), (-0.5, 0.4), (-0.5, -0.4)]
    m, o = _room_map([(-3, -2, 3, 2)], legs)
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res)
    g.update_map(m, o, res)
    i, j = g.w2c(0.5, 0.4)
    assert g.cls[i, j] == OCC and g.minor[i, j], '다리가 작은 장애물로 분류되지 않음'
    i, j = g.w2c(3.0, 0.0)
    assert not g.minor[g.w2c(3.03, 0.0)], '벽이 작은 장애물로 분류됨'
    # 점선처럼 끊긴 벽(SLAM 깜빡임)도 벽으로 남아야 함, 20cm 간격 사람 다리 두 개는 작은 장애물
    m2 = m.copy()
    o_i = int((2.0 - o[1]) / res)                      # y=2 위쪽 벽의 안쪽 면
    for jj in range(m2.shape[1]):
        if jj % 3 == 0:
            m2[o_i, jj] = -1
            m2[o_i + 1, jj] = -1
    m2[int((1.0 - o[1]) / res), int((-1.0 - o[0]) / res)] = 100
    m2[int((1.0 - o[1]) / res), int((-0.8 - o[0]) / res)] = 100
    g.update_map(m2, o, res)
    wall = (g.cls == OCC) & (np.arange(g.H)[:, None] >= g.w2c(0, 2.0)[0])
    frac = g.minor[wall].mean()
    assert frac < 0.05, f'점선 벽의 {frac:.0%}가 작은 장애물로 분류됨'
    assert g.minor[g.w2c(-1.0, 1.0)] and g.minor[g.w2c(-0.8, 1.0)], '사람 다리가 벽으로 분류됨'
    g.update_map(m, o, res)
    # 다리 사이에서 시작해도 목표가 나옴 (11/16 증상: 출발 안 함)
    p = g.plan(0.0, 0.0, 0.0)
    assert p is not None, '다리 사이에서 목표가 없음'
    assert p.get('turn') or math.hypot(p['x'], p['y']) >= g.min_goal_dist - 1e-6, p
    # 폭 0.6m 통로: 일반 후보는 없어도 미탐색 경계로 감
    m, o = _room_map([(-0.5, -0.3, 2.0, 0.3)])
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res)
    g.update_map(m, o, res)
    m[(m == 100)] = 100
    p = g.plan(0.0, 0.0, 0.0, allow_turn=False)
    assert p is None or p.get('frontier') or math.hypot(p['x'], p['y']) >= g.min_goal_dist - 1e-6
    # 커버리지 이어받기: 벽 표면 한 줄이 깜빡여도 기록 유지
    m, o = _room_map([(-3, -2, 3, 2)])
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res)
    g.update_map(m, o, res)
    for yaw in np.arange(0, 2 * math.pi, 0.2):
        g.observe(0.0, 0.0, yaw)
    seen = int(np.isfinite(g.best_dist).sum())
    m2 = m.copy()
    m2[(m == 100) & (np.roll(m, 1, 0) == 0)] = -1        # 벽 표면 한 줄 사라짐
    g.update_map(m2, o, res)
    g.update_map(m, o, res)                                # 다시 나타남
    kept = int(np.isfinite(g.best_dist).sum())
    assert kept >= 0.95 * seen, (seen, kept)
    for _ in range(20):                                    # 같은 지도 반복 수신: 번지면 안 됨
        g.update_map(m, o, res)
    after = int(np.isfinite(g.best_dist).sum())
    assert after <= 1.2 * seen, f'커버리지가 안 본 벽으로 번짐: {seen} -> {after}'
    kept = after
    print(f'  격자: 다리 분류 OK, 다리 사이 목표 OK, 깜빡임 후 커버리지 {kept}/{seen}')


def test_spread():
    """두께 2칸 벽: 바깥 면을 보면 안쪽 칸도 봤다, 벽 너머 반대편 면은 안 봄."""
    res = 0.05
    m, o = _room_map([(-3, -2, 3, 2)], [])
    # x=0 부근에 세로로 두께 2칸짜리 얇은 벽 (양쪽이 모두 방)
    j0 = int((0.0 - o[0]) / res)
    for ii in range(int((-1.0 - o[1]) / res), int((1.0 - o[1]) / res)):
        m[ii, j0] = 100
        m[ii, j0 + 1] = 100
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res, spread_cells=1)
    g.update_map(m, o, res)
    g.observe(-0.6, 0.0, 0.0)               # 왼쪽에서 오른쪽(+x)을 봄
    ci = g.w2c(0.0, 0.0)[0]
    a = g.w2c(o[0] + (j0 + 0.5) * res, 0.0)
    b = g.w2c(o[0] + (j0 + 1.5) * res, 0.0)
    assert g.best_dist[a] <= 1.0, '앞면 칸을 못 봄'
    near_far = [g.best_dist[ci + d, b[1]] for d in (-2, 0, 2)]
    assert all(v > g.r_far for v in near_far), f'얇은 벽 반대편 면이 전염됨 {near_far}'
    # 두꺼운 벽(바깥 벽 y=-2 아래): 2칸 두께 안쪽 칸이 전염되는지
    g2 = SearchGrid(bounds=(-4, 4, -4, 4), res=res, spread_cells=1)
    g2.update_map(m, o, res)
    g2.observe(1.5, -1.3, -math.pi / 2)    # 아래쪽 벽을 0.7m에서 정면으로
    wi, wj = g2.w2c(1.5, -2.0)
    col = g2.best_dist[:, wj]
    occ_rows = [i for i in range(wi - 3, wi + 3) if g2.cls[i, wj] == OCC]
    seen = [i for i in occ_rows if col[i] <= g2.r_near]
    assert len(seen) >= min(2, len(occ_rows)), f'두꺼운 벽 안쪽 칸이 안 보임 {occ_rows} {seen}'
    print('  이웃 전염 OK (안쪽 칸 O, 얇은 벽 반대편 X)')


def test_corner():
    """상자 꼭짓점: 정면(옆면)에서 보면 안 봄, 대각선에서 보면 봄. 방 모서리(오목)는 꼭짓점 아님."""
    res = 0.05
    m, o = _room_map([(-3, -2, 3, 2)], [])
    i0, i1 = int((0.0 - o[1]) / res), int((0.5 - o[1]) / res)
    j0, j1 = int((0.0 - o[0]) / res), int((0.5 - o[0]) / res)
    m[i0:i1, j0:j1] = 100                      # 0.5m 상자, 꼭짓점 (0,0)~(0.5,0.5)
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res)
    g.update_map(m, o, res)
    ci, cj = np.nonzero(g.corner)
    cx, cy = g.c2w(ci, cj)
    assert len(ci) >= 4, f'꼭짓점 칸 {len(ci)}개'
    assert np.all((np.abs(cx - 0.25) < 0.45) & (np.abs(cy - 0.25) < 0.45)), '상자 밖(방 모서리 등)이 꼭짓점으로 분류됨'
    ll = (cx < 0.15) & (cy < 0.15)              # 왼쪽 아래 꼭짓점
    assert ll.any()
    g.observe(0.25, -1.0, math.pi / 2)          # 아래 면을 정면에서
    assert np.all(g.best_dist[ci[ll], cj[ll]] > g.r_far), '정면 시점에서 꼭짓점을 봤다고 함'
    g.observe(-0.75, -0.75, math.pi / 4)        # 대각선에서
    assert np.any(g.best_dist[ci[ll], cj[ll]] <= g.r_near), '대각선 시점에서 꼭짓점을 못 봄'
    print('  꼭짓점 판정 OK (정면 X, 대각선 O)')


def test_backing_plane():
    from aruco_explorer.core.geometry import backing_plane
    wall = np.stack([np.full(41, 2.0), np.linspace(-1, 1, 41)], axis=1)   # 5cm 간격 벽
    ok, ext, rms = backing_plane(wall, (2.0, 0.0), 0.10)
    assert ok and ext > 0.2 and rms < 0.01, (ok, ext, rms)
    leg = np.array([[2.0, 0.0], [2.01, 0.02], [2.0, 0.03]])               # 다리: 3cm
    assert not backing_plane(leg, (2.0, 0.01), 0.10)[0]
    ang = np.linspace(-1.2, 1.2, 6)                                        # 사람 다리 2개(지름 12cm, 20cm 간격)
    legs = np.concatenate([np.stack([2.06 - 0.06 * np.cos(ang), c + 0.06 * np.sin(ang)], axis=1)
                           for c in (-0.13, 0.13)])
    assert not backing_plane(legs, (2.0, 0.0), 0.25)[0]
    box = np.stack([np.full(9, 1.5), np.linspace(-0.2, 0.2, 9)], axis=1)  # 40cm 박스 면, 3m 거리 간격
    assert backing_plane(box, (1.5, 0.0), 0.30)[0]
    # 작은 박스(40cm) 면 끝 가까이 붙은 마커: 모서리 너머 옆면 점이 섞여도 통과해야 함
    face = np.stack([np.full(9, 2.0), np.linspace(-0.2, 0.2, 9)], axis=1)
    side = np.stack([np.linspace(2.0, 2.4, 9), np.full(9, 0.2)], axis=1)
    assert backing_plane(np.concatenate([face, side]), (2.0, 0.1), 0.15)[0]
    print('  평면 검사 OK (벽 통과, 다리·사람 거부)')


def test_marker_book():
    from aruco_explorer.core.markers import MarkerBook
    rng = np.random.default_rng(0)

    def feed(b, mid, xy, origins, flat=True, size=0.1):
        for o in origins:
            n = rng.normal(0, 0.02, 2)
            p = np.array(xy) + n
            d = (p - o) / np.linalg.norm(p - o)
            b.add_marker_obs(mid, p, None, float(np.linalg.norm(p - o)), (tuple(o), tuple(d)),
                             size * rng.uniform(0.95, 1.05), flat=flat)

    many = [np.array([1.0, y]) for y in np.linspace(-0.5, 0.5, 8)]
    one = [np.array([1.0, 0.0])] * 8
    b = MarkerBook(); feed(b, 7, (2, 0), many)
    assert b.is_confirmed(7), b.confirm_status(7)
    b = MarkerBook(min_baseline=0.2, min_view_deg=10); feed(b, 7, (2, 0), one)
    assert not b.is_confirmed(7) and '시점' in b.confirm_status(7)[1]
    b = MarkerBook(); feed(b, 7, (2, 0), many, flat=False)
    assert not b.is_confirmed(7)
    b = MarkerBook(); feed(b, 0, (2, 0), many)              # 단순 무늬: 10개 필요
    assert not b.is_confirmed(0); feed(b, 0, (2, 0), many)
    assert b.is_confirmed(0), b.confirm_status(0)
    b = MarkerBook(); feed(b, 7, (2, 0), many * 3); feed(b, 9, (2, 0), many[:3])
    assert not b.is_confirmed(9) and b.is_confirmed(7)       # 소수 오독 쪽만 보류
    b = MarkerBook(); feed(b, 7, (2, 0), many); feed(b, 7, (2, 3), [np.array([1.0, 3.0])] * 4)
    assert not b.is_confirmed(7) and '다른 곳' in b.confirm_status(7)[1]
    print('  확정 규칙 OK (시점·평면·단순 ID·충돌·중복 위치)')


def test_escape_limit():
    from aruco_explorer.core.markers import MarkerBook
    from aruco_explorer.core.mission import Mission

    class Nav:
        n_clear = 0
        def clear_costmaps(self):
            Nav.n_clear += 1
        def spin(self, a): return True
        def cancel(self): pass
        def status(self): return 'idle'
        def goto(self, *a): pass
    logs = []
    m = Mission(SearchGrid(bounds=(-2, 2, -2, 2)), MarkerBook(), Nav(), clock=lambda: 0.0,
                log=logs.append)
    for k in range(2):
        m._escape(100.0 * k, 0.0, 0.0)
    assert len(m.blacklist) == 18 and Nav.n_clear == 2 and m.n_escapes == 2
    assert not hasattr(m.nav, 'backup')
    print('  갇힘 처리 OK (후진 없이 블랙리스트 + 비용 지도 비움)')


def test_preempt():
    """목표 근처에서 이미 그 방향을 보고 있으면 멈추지 않고 다음 목표로 넘어감."""
    from aruco_explorer.core.markers import MarkerBook
    from aruco_explorer.core.mission import Mission
    res = 0.05
    m, o = _room_map([(-3, -2, 3, 2)], [])
    g = SearchGrid(bounds=(-4, 4, -4, 4), res=res)
    g.update_map(m, o, res)

    class Nav:
        sent = []
        def status(self): return 'active'
        def goto(self, x, y, yaw): Nav.sent.append((x, y, yaw))
        def cancel(self): pass
    logs = []
    ms = Mission(g, MarkerBook(), Nav(), clock=lambda: 0.0, log=logs.append)
    goal = g.plan(0.0, 0.0, 0.0)
    assert goal is not None and not goal.get('turn')
    ms.goal = goal
    # 목표에서 0.3m, 목표 방향을 보고 있음 -> 다음 목표로
    px, py = goal['x'] - 0.3 * math.cos(goal['yaw']), goal['y'] - 0.3 * math.sin(goal['yaw'])
    assert ms._try_preempt(10.0, px, py, goal['yaw']), logs
    assert len(Nav.sent) == 1 and math.hypot(Nav.sent[0][0] - goal['x'], Nav.sent[0][1] - goal['y']) > 0.3
    # 멀리 있거나 반대 방향을 보고 있으면 넘어가지 않음
    ms.goal = goal
    assert not ms._try_preempt(20.0, goal['x'] - 1.5, goal['y'], goal['yaw'])
    assert not ms._try_preempt(30.0, px, py, goal['yaw'] + math.pi)
    print('  이어서 목표 OK (도착 전 다음 목표 전송)')


def test_strict_approach_limit():
    from aruco_explorer.core.markers import MarkerBook
    b = MarkerBook()
    def obs(mid, n, x):
        for k in range(n):
            b.add_marker_obs(mid, (x, 0.0), (-1.0, 0.0), 1.0, ((x - 1.0, 0.0), (1.0, 0.0)), 0.12, True, True)
    obs(0, 4, 2.0)                     # 단순 무늬 ID: 4번으로는 접근 안 함 (3 x 2 = 6 필요)
    assert b.next_target((0, 0)) is None
    obs(0, 3, 2.0)                     # 7번 -> 1번만 접근
    t = b.next_target((0, 0)); assert t and t['id'] == 0
    b.mark_attempt(t)
    assert b.next_target((0, 0)) is None
    obs(7, 4, 3.0)                     # 일반 ID는 3번이면 접근, 3번까지
    for _ in range(3):
        t = b.next_target((0, 0)); assert t and t['id'] == 7
        b.mark_attempt(t)
    assert b.next_target((0, 0)) is None
    print('  단순 무늬 ID 접근 제한 OK')


def test_clock_skew_retry():
    from aruco_explorer.core.markers import MarkerBook
    from aruco_explorer.core.mission import Mission

    class Nav:
        n_clear = 0
        def clear_costmaps(self):
            Nav.n_clear += 1
        def spin(self, a): return True
        def cancel(self): pass
        def status(self): return 'idle'
        def goto(self, *a): pass
    skew = {'d': 0.5}
    logs = []
    m = Mission(SearchGrid(bounds=(-2, 2, -2, 2)), MarkerBook(), Nav(), clock=lambda: 0.0,
                log=logs.append, clock_skew=lambda: skew['d'])
    m._escape(10.0, 0.0, 0.0)          # 시계 차이 0.5s -> 블랙리스트 없이 재시도
    assert m.blacklist == [] and m.n_retry == 1 and m._cooldown == 13.0
    skew['d'] = 0.01                   # 시계 정상 -> 진짜 갇힘으로 블랙리스트
    m._escape(100.0, 0.0, 0.0)
    assert len(m.blacklist) == 9
    for k in range(3):                 # 60초 안에 갇힘이 3번 넘게 -> 블랙리스트 안 늘림
        m._escape(110.0 + k, 0.0, 0.0)
    assert len(m.blacklist) == 27 and m.n_retry == 2
    print('  시계 차이 재시도 OK')


if __name__ == '__main__':
    test_detect()
    test_geometry()
    test_grid()
    test_spread()
    test_corner()
    test_backing_plane()
    test_marker_book()
    test_escape_limit()
    test_strict_approach_limit()
    test_clock_skew_retry()
    test_preempt()
    print('통과')


def test_upright_filter():
    from aruco_explorer.core.detect import is_upright
    assert is_upright([[0, 0], [10, 1], [10, 11], [0, 10]])          # 거의 똑바로
    assert is_upright([[0, 0], [10, 4], [10, 12], [0, 10]])          # 원근으로 가로만 기움
    assert not is_upright([[5, 0], [10, 5], [5, 10], [0, 5]])        # 45도 마름모
    assert not is_upright([[0, 0], [10, 3], [7, 13], [-3, 10]])      # 17도 돌아감


def test_screw_not_suspect():
    import cv2
    import numpy as np
    from aruco_explorer.core.detect import ArucoDetector
    det = ArucoDetector()
    img = np.full((70, 70), 40, np.uint8)
    cv2.circle(img, (35, 35), 7, 230, -1)                           # 검은 판 위 흰 나사
    sq = [[0, 0], [70, 0], [70, 70], [0, 70]]
    assert det.quad_score(img, sq) == 0.0
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    m = cv2.aruco.drawMarker(d, 42, 70) if hasattr(cv2.aruco, 'drawMarker') \
        else cv2.aruco.generateImageMarker(d, 42, 70)
    assert det.quad_score(m, sq) > 0.0                               # 진짜 마커 무늬는 통과


def test_convex_corner_glance_and_on_major():
    import math
    import numpy as np
    from aruco_explorer.core.grid import SearchGrid
    g = SearchGrid(bounds=(-1, 7, -1, 7), w_corner=1.5, corner_radius=1.0)
    data = np.full((160, 160), -1, np.int8)                          # 0.05m, 원점 (-1,-1)
    data[20:140, 20:140] = 0                                         # 6x6m 방
    data[19, 19:141] = 100; data[140, 19:141] = 100
    data[19:141, 19] = 100; data[19:141, 140] = 100
    data[60:100, 60:100] = 100                                       # 2x2m 기둥 (x,y 2~4m)
    data[61:99, 61:99] = -1
    data[120, 120] = 100                                             # 의자 다리 하나 (5,5)
    g.update_map(data, (-1.0, -1.0), 0.05)
    i, j = g.w2c(3.97, 3.97)                                         # 기둥의 튀어나온 모서리
    assert g.concave[i - 3:i + 4, j - 3:j + 4].any()
    i, j = g.w2c(3.0, -0.05)                                         # 바깥 벽 가운데는 아님
    assert not g.concave[i - 2:i + 3, j - 2:j + 3].any()
    # 기둥 윗면(y=4) 옆을 +x 방향으로 지나가는 중: 오른쪽(-90도)을 보면 안 본 모서리 옆면
    gl = g.glance(3.4, 4.6, 0.0)
    assert gl is not None and gl[1] >= 8 and abs(gl[0] + math.pi / 2) < 0.4
    assert g.on_major(3.0, 3.97)                                     # 기둥 면 위 후보
    assert not g.on_major(5.0, 5.0)                                  # 다리 위 후보


# ---------- v9: thkcs 확정 규칙 (TagBook) ----------
def _cam_at(y):
    """map (0, y, 0.3)에서 +x를 보는 광학 프레임 (z 앞, x 오른쪽, y 아래)."""
    from aruco_explorer.core.tracker import rotmat_to_quat
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # 열 = 광학 x, y, z 축의 map 방향
    return np.array([0.0, y, 0.3]), rotmat_to_quat(R), R


def _feed(book, mid, p, ratio_fn, ys, t0=0.0):
    out = []
    for k, y in enumerate(ys):
        cp, cq, R = _cam_at(y)
        tc = R.T @ (np.asarray(p, float) - cp)
        rng = float(np.linalg.norm(tc))
        out += book.add_tag(mid, t0 + 0.2 * k, cp, cq, tc, (1.0, 0, 0, 0),
                            dist=rng * ratio_fn(k), side_px=30.0)
    return out


def test_tagbook_confirms_real_marker():
    from aruco_explorer.core.tracker import TagBook
    b = TagBook(confirm_hits=3, confirm_window_s=4.0, agree_tol_m=0.8, min_baseline_m=0.03,
                min_dyaw_rad=0.10, size_tol_rel=0.35, tri_min_baseline_m=0.4)
    # 진짜 마커: 실제 크기가 가정과 달라도(1.3배) 모든 시점에서 비율이 같음 -> 확정
    newly = _feed(b, 7, (3.0, 0.0, 0.3), lambda k: 1 / 1.3, np.linspace(-0.6, 0.6, 8))
    assert newly == [7] and b.confirmed() == [7]
    assert np.allclose(b.position(7), (3.0, 0.0), atol=0.05)


def test_tagbook_rejects_single_viewpoint_and_unstable_size():
    from aruco_explorer.core.tracker import TagBook
    # 한 자리에서만 본 것: 시점 하나뿐 -> 확정 안 됨
    b = TagBook(min_baseline_m=0.03, min_dyaw_rad=0.10)
    assert _feed(b, 5, (3.0, 0.0, 0.3), lambda k: 1.0, [0.0] * 6) == []
    assert '시점' in b.confirm_status(5)[1]
    # 크기가 시점마다 다른 가짜(의자 다리 사이 등): 삼각측량 크기 불일치 -> 확정 안 됨
    b = TagBook(size_tol_rel=0.35, tri_min_baseline_m=0.4)
    # (thkcs 규칙: 0.4m 넘게 떨어진 시점 쌍이 2개 이상일 때만 크기 검사 -> 시점 간격을 넓게)
    assert _feed(b, 9, (3.0, 0.0, 0.3), lambda k: [0.5, 1.6, 0.7, 1.9, 0.6, 1.5][k],
                 [-0.6, 0.0, 0.6, -0.6, 0.0, 0.6]) == []
    assert '크기' in b.confirm_status(9)[1]
    assert not b.is_confirmed(9)


def test_tagbook_next_target_and_max_z():
    from aruco_explorer.core.tracker import TagBook
    b = TagBook(max_z_m=0.85, approach_min_side_px=20, max_attempts=2)
    _feed(b, 3, (3.0, 1.0, 0.3), lambda k: 1.0, [0.0])          # 한 번만 봄 -> 미확정
    _feed(b, 4, (3.0, 0.0, 1.4), lambda k: 1.0, [0.0, 0.5])     # 높이 1.4m -> 버림
    assert 4 not in b.markers and b.n_rejected_z == 2
    t = b.next_target((0.0, 0.0))
    assert t['id'] == 3 and np.allclose(t['xy'], (3.0, 1.0), atol=0.05)
    b.mark_attempt(t); b.mark_attempt(t)
    assert b.next_target((0.0, 0.0)) is None


def test_standoff_weight_prefers_open_space():
    from aruco_explorer.core.grid import SearchGrid
    g = SearchGrid(bounds=(-1, 9, -1, 9), w_standoff=0.35)
    assert g.w_standoff == 0.35 and g.standoff_hi == 1.8
