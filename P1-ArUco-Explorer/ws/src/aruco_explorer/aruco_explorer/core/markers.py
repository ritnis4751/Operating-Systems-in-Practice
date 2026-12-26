"""마커/후보 기록부: 관측 누적, 확정 판정, 위치 추정."""
import math

import numpy as np

from .geometry import triangulate


# 무늬가 단순해서(5줄이 모두 같은 줄) 문틀·모니터 테두리 등에서 잘 나오는 ID
SIMPLE_IDS = (0, 341, 682, 1023)


class MarkerBook:
    """확정 조건 (모두 만족해야 확정):
    1) confirm_range 안, 뒤가 평면(flat)인 관측이 confirm_obs개 이상 (단순 무늬 ID는 strict_factor배)
    2) (기본 꺼짐) 서로 다른 시점: 관측 위치 간격 min_baseline 이상 또는 방위 차 min_view_deg 이상.
       12/10 가제보: 확인 단계에서 한 자리에 서서 보므로 진짜 마커(ID 11)가 3번 다 막혀 꺼 둠
    3) 추정 크기가 일정함: (90% - 10%) / 중앙값 <= max_size_spread
    4) 같은 자리(conflict_radius 안)에서 다른 ID가 conflict_ratio 이상 읽히지 않음
    5) 같은 ID가 dup_dist 넘게 떨어진 곳에서 dup_ratio 이상 읽히지 않음
    """

    def __init__(self, confirm_obs=5, confirm_range=1.5, tentative_obs=3,
                 cluster_tol=0.5, suspect_merge=0.4, suspect_min_hits=2,
                 max_attempts=3, max_obs=200, require_flat=True, min_baseline=0.0,
                 min_view_deg=0.0, suspect_max_attempts=1, max_size_spread=0.5, conflict_radius=0.5,
                 conflict_ratio=0.2, dup_dist=1.0, dup_ratio=0.2,
                 strict_ids=SIMPLE_IDS, strict_factor=2.0, strict_max_attempts=1):
        self.confirm_obs = confirm_obs
        self.confirm_range = confirm_range
        self.require_flat = require_flat
        self.min_baseline = min_baseline
        self.min_view = math.radians(min_view_deg)
        self.suspect_max_attempts = suspect_max_attempts
        self.still_min = 3
        self.max_size_spread = max_size_spread
        self.conflict_radius = conflict_radius
        self.conflict_ratio = conflict_ratio
        self.dup_dist = dup_dist
        self.dup_ratio = dup_ratio
        self.strict_ids = set(int(i) for i in strict_ids)
        self.strict_factor = strict_factor
        # 단순 무늬 ID(0, 1023 등)는 의자·문틀에서 가짜로 잘 읽힘(12/10 실측).
        # 일부러 다가가는 것은 strict_max_attempts번만, 관측도 strict_factor배 모였을 때만.
        # 탐색 중 지나가며 확정 조건을 채우면 확정은 그대로 됨.
        self.strict_max_attempts = strict_max_attempts
        self.tentative_obs = tentative_obs
        self.cluster_tol = cluster_tol
        self.suspect_merge = suspect_merge
        self.suspect_min_hits = suspect_min_hits
        self.max_attempts = max_attempts
        self.max_obs = max_obs
        self.markers = {}     # id -> dict
        self.suspects = []    # list of dict

    # ---------- 입력 ----------
    def add_marker_obs(self, mid, xy=None, normal=None, rng=None, ray=None, size=None,
                       flat=None, still=None):
        """xy/normal/rng: LiDAR로 구한 위치(없으면 None). ray: (origin_xy, dir_xy).
        flat: 마커 뒤 LiDAR가 평면인지 (None = 모름, 이전 버전 관측)."""
        m = self.markers.setdefault(int(mid), {
            'id': int(mid), 'obs': [], 'rays': [], 'normals': [], 'sizes': [],
            'count': 0, 'attempts': 0})
        m['count'] += 1
        if xy is not None and rng is not None:
            ox, oy = ray[0] if ray is not None else (float('nan'), float('nan'))
            m['obs'].append((float(xy[0]), float(xy[1]), float(rng), float(ox), float(oy),
                             1.0 if flat else 0.0,
                             float(size) if size is not None else float('nan'),
                             1.0 if still else 0.0))
            m['obs'] = m['obs'][-self.max_obs:]
            if normal is not None:
                m['normals'].append((float(normal[0]), float(normal[1])))
                m['normals'] = m['normals'][-30:]
            if size is not None:
                m['sizes'].append(float(size))
                m['sizes'] = m['sizes'][-30:]
        if ray is not None:
            m['rays'].append((tuple(map(float, ray[0])), tuple(map(float, ray[1]))))
            m['rays'] = m['rays'][-self.max_obs:]

    def add_suspect_obs(self, xy, normal=None, score=0.0):
        xy = np.asarray(xy, float)
        for m in self.markers.values():
            p = self.position(m['id'])
            if p is not None and np.linalg.norm(xy - p) < self.cluster_tol:
                return
        for s in self.suspects:
            if np.linalg.norm(xy - s['xy']) < self.suspect_merge:
                s['xy'] = (s['xy'] * s['hits'] + xy) / (s['hits'] + 1)
                s['hits'] += 1
                if normal is not None:
                    s['normal'] = np.asarray(normal, float)
                s['score'] = max(s['score'], score)
                return
        self.suspects.append({'xy': xy, 'hits': 1, 'attempts': 0, 'rejected': False,
                              'normal': None if normal is None else np.asarray(normal, float),
                              'score': score})

    # ---------- 조회 ----------
    def _inliers(self, m, prefer_still=False):
        if not m['obs']:
            return None
        o = np.array(m['obs'])
        near = o[o[:, 2] <= self.confirm_range]
        use = near if len(near) else o
        # 위치 계산용: 멈춰서 본 근거리 관측이 3개 이상이면 그것만 쓴다
        # (확정 규칙은 전체 관측으로 판단해야 함 -> prefer_still=False)
        if prefer_still and o.shape[1] > 7:
            st = use[use[:, 7] > 0.5]
            if len(st) >= self.still_min:
                use = st
        med = np.median(use[:, :2], axis=0)
        inl = use[np.linalg.norm(use[:, :2] - med, axis=1) < self.cluster_tol]
        return inl if len(inl) else use

    def still_count(self, mid):
        """멈춰서 본 근거리 관측 수."""
        m = self.markers.get(mid)
        if not m or not m['obs']:
            return 0
        o = np.array(m['obs'])
        if o.shape[1] <= 7:
            return 0
        return int(((o[:, 2] <= self.confirm_range) & (o[:, 7] > 0.5)).sum())

    def position(self, mid):
        m = self.markers.get(mid)
        if m is None:
            return None
        inl = self._inliers(m, prefer_still=True)
        if inl is not None:
            return np.median(inl[:, :2], axis=0)
        if len(m['rays']) >= 3:       # LiDAR 거리가 없을 때: 방향선 삼각측량
            res = triangulate([r[0] for r in m['rays']], [r[1] for r in m['rays']])
            if res is not None and res[1] < 0.3:
                return res[0]
        return None

    def normal(self, mid):
        m = self.markers.get(mid)
        if not m or not m['normals']:
            return None
        n = np.mean(np.array(m['normals']), axis=0)
        k = np.linalg.norm(n)
        return n / k if k > 1e-6 else None

    def size(self, mid):
        m = self.markers.get(mid)
        return float(np.median(m['sizes'])) if m and m['sizes'] else None

    def is_confirmed(self, mid):
        return self.confirm_status(mid)[0]

    def confirm_status(self, mid):
        """(확정 여부, 이유 문자열). 이유는 로그·RViz 표시용."""
        m = self.markers.get(mid)
        if m is None or not m['obs']:
            return False, '관측 없음'
        inl = self._inliers(m)
        use = inl[inl[:, 2] <= self.confirm_range]
        if self.require_flat:
            use = use[use[:, 5] > 0.5]
        need = self.confirm_obs * (self.strict_factor if mid in self.strict_ids else 1.0)
        if len(use) < need:
            return False, f'근거리 평면 관측 {len(use)}/{need:.0f}'
        # 2) 여러 시점
        org = use[:, 3:5]
        org = org[np.isfinite(org).all(axis=1)]
        if len(org) >= 2 and (self.min_baseline > 0 or self.min_view > 0):
            p = np.median(use[:, :2], axis=0)
            base = float(np.linalg.norm(org.max(axis=0) - org.min(axis=0)))
            ang = np.unwrap(np.sort(np.arctan2(org[:, 1] - p[1], org[:, 0] - p[0])))
            view = float(ang.max() - ang.min())
            if base < self.min_baseline and view < self.min_view:
                return False, f'시점 하나뿐 (간격 {base:.2f}m)'
        # 3) 크기 일정
        sz = use[:, 6]
        sz = sz[np.isfinite(sz)]
        if len(sz) >= 3:
            spread = float((np.percentile(sz, 90) - np.percentile(sz, 10)) / np.median(sz))
            if spread > self.max_size_spread:
                return False, f'크기 불일치 {spread:.2f}'
        # 4) 같은 자리에서 다른 ID
        pos = np.median(inl[:, :2], axis=0)
        for j, o in self.markers.items():
            if j == mid or not o['obs']:
                continue
            q = self.position(j)
            if q is not None and np.linalg.norm(q - pos) < self.conflict_radius \
                    and o['count'] >= max(2, self.conflict_ratio * m['count']):
                return False, f'같은 자리에서 ID {j}도 읽힘'
        # 5) 같은 ID가 다른 곳에서도
        allo = np.array(m['obs'])
        far = np.linalg.norm(allo[:, :2] - pos, axis=1) > self.dup_dist
        if far.sum() >= 3 and far.mean() > self.dup_ratio:
            return False, f'다른 곳에서도 읽힘 ({int(far.sum())}회)'
        return True, '확정'

    def is_tentative(self, mid):
        m = self.markers.get(mid)
        return (m is not None and m['count'] >= self.tentative_obs
                and self.position(mid) is not None and not self.is_confirmed(mid))

    def confirmed(self):
        return [i for i in sorted(self.markers) if self.is_confirmed(i)]

    def tentative(self):
        return [i for i in sorted(self.markers) if self.is_tentative(i)]

    def marker_near(self, xy, tol=None):
        tol = self.cluster_tol if tol is None else tol
        for i in self.markers:
            p = self.position(i)
            if p is not None and np.linalg.norm(np.asarray(xy) - p) < tol \
                    and self.markers[i]['count'] >= self.tentative_obs:
                return i
        return None

    # ---------- 접근 대상 ----------
    def next_target(self, robot_xy):
        """접근해서 확인할 대상. ID가 읽힌 미확정 마커 > 후보 순, 각각 가까운 것부터."""
        r = np.asarray(robot_xy, float)
        best = None
        for i in self.tentative():
            m = self.markers[i]
            if i in self.strict_ids:
                if m['attempts'] >= self.strict_max_attempts \
                        or m['count'] < self.tentative_obs * self.strict_factor:
                    continue
            elif m['attempts'] >= self.max_attempts:
                continue
            p = self.position(i)
            d = float(np.linalg.norm(p - r))
            if best is None or d < best[0]:
                best = (d, {'kind': 'marker', 'id': i, 'xy': p, 'normal': self.normal(i),
                            'attempts': m['attempts']})
        if best:
            return best[1]
        for k, s in enumerate(self.suspects):
            if s['rejected'] or s['hits'] < self.suspect_min_hits \
                    or s['attempts'] >= self.suspect_max_attempts:
                continue
            if self.marker_near(s['xy']) is not None:
                s['rejected'] = True
                continue
            d = float(np.linalg.norm(s['xy'] - r))
            if best is None or d < best[0]:
                best = (d, {'kind': 'suspect', 'index': k, 'xy': s['xy'].copy(),
                            'normal': s['normal']})
        return best[1] if best else None

    def mark_attempt(self, target, reject=False):
        if target['kind'] == 'marker':
            self.markers[target['id']]['attempts'] += 1
        else:
            s = self.suspects[target['index']]
            s['attempts'] += 1
            if reject or s['attempts'] >= self.suspect_max_attempts:
                s['rejected'] = True

    def report(self, n_max=3):
        """결과 목록: 확정 마커 먼저, 모자라면 미확정(관측 많은 순)으로 채움."""
        out = []
        for i in self.confirmed():
            p = self.position(i)
            out.append({'id': i, 'x': float(p[0]), 'y': float(p[1]), 'confirmed': True,
                        'count': self.markers[i]['count'], 'size': self.size(i)})
        # 미확정으로 채울 때: 뒤가 평면인 관측이 하나도 없거나(독·모니터 등) 단순 무늬 ID는 빼고
        rest = sorted((i for i in self.tentative()
                       if i not in self.strict_ids
                       and any(o[5] > 0.5 for o in self.markers[i]['obs'])),
                      key=lambda i: -self.markers[i]['count'])
        for i in rest:
            if len(out) >= n_max:
                break
            p = self.position(i)
            out.append({'id': i, 'x': float(p[0]), 'y': float(p[1]), 'confirmed': False,
                        'count': self.markers[i]['count'], 'size': self.size(i)})
        return out

    def active_suspects(self):
        return [s for s in self.suspects if not s['rejected']]


def dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
