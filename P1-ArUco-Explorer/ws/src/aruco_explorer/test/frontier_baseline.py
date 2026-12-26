"""비교용 frontier 탐색 (explore_lite 방식). sim_test.py에서 SIM_PLANNER=frontier|frontier_spin.

탐색 목표만 바꾸고, 마커 접근·확정 로직은 Mission 그대로 쓴다.
  - frontier: 미탐색 경계 덩어리 중 3*거리 - 크기[m]가 가장 작은 곳의 가장 가까운 점으로 이동
  - frontier_spin: 위 + 경계에 도착할 때마다 제자리 360도
"""
import math

import cv2
import numpy as np

from aruco_explorer.core.grid import FREE, UNK, SearchGrid
from aruco_explorer.core.mission import SPIN, Mission


class FrontierGrid(SearchGrid):
    def __init__(self, *a, potential_scale=3.0, gain_scale=1.0, min_frontier=0.3, **kw):
        super().__init__(*a, **kw)
        self.potential_scale, self.gain_scale = potential_scale, gain_scale
        self.min_frontier = min_frontier

    def frontier_mask(self):
        unk = (self.cls == UNK).astype(np.uint8)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        return (self.cls == FREE) & (cv2.dilate(unk, cross) > 0)

    def plan(self, x, y, yaw, blacklist=(), black_radius=0.4, allow_turn=True):
        if not self.has_map:
            return None
        dist = self.distance_field(x, y)
        raw = self.frontier_mask()
        n, lab, st, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
        best = None
        for k in range(1, n):
            size = st[k, cv2.CC_STAT_AREA] * self.res
            if size < self.min_frontier:
                continue
            ii, jj = np.nonzero((lab == k) & (self.clear >= self.cand_clearance_min)
                                & np.isfinite(dist) & (dist >= 0.3))
            if len(ii) == 0:
                continue
            fx, fy = self.c2w(ii, jj)
            keep = np.ones(len(ii), bool)
            for bx, by in blacklist:
                keep &= (fx - bx) ** 2 + (fy - by) ** 2 > black_radius ** 2
            if not keep.any():
                continue
            ii, jj, fx, fy = ii[keep], jj[keep], fx[keep], fy[keep]
            m = int(np.argmin(dist[ii, jj]))
            d = float(dist[ii[m], jj[m]])
            cost = self.potential_scale * d - self.gain_scale * size
            if best is None or cost < best['cost']:
                gx, gy = float(fx[m]), float(fy[m])
                best = {'x': gx, 'y': gy, 'yaw': math.atan2(gy - y, gx - x), 'gain': size,
                        'cam_gain': 0.0, 'dist': d, 'score': -cost, 'cost': cost,
                        'frontier': True}
        return best

    def still_frontier(self, x, y, r=0.3):
        i, j = self.w2c(x, y)
        k = int(r / self.res)
        win = self.frontier_mask()[max(0, i - k):i + k + 1, max(0, j - k):j + k + 1]
        return bool(win.any())


class FrontierMission(Mission):
    def __init__(self, *a, spin_at_goal=False, **kw):
        super().__init__(*a, **kw)
        self.spin_at_goal = spin_at_goal

    def _tick_search(self, now, pose):
        st = self.nav.status()
        g = self.goal
        if g is not None and st == 'active' and now - self._last_replan > self.replan_period:
            self._last_replan = now
            if not self.grid.still_frontier(g['x'], g['y']):   # 가는 길에 경계가 사라짐
                self.nav.cancel()
                self._add_tabu(g, now, self.tabu_ok)
                self.goal = None
                return
        if g is not None and st == 'succeeded' and self.spin_at_goal:
            self._add_tabu(g, now, self.tabu_ok)
            self.goal = None
            if self.nav.spin(2.0 * math.pi):
                return self._set(SPIN)
        return super()._tick_search(now, pose)
