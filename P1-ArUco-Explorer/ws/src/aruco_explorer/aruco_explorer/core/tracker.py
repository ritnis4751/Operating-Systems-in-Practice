"""v9: thkcs_master(team3) tag_tracker의 마커 확정 규칙을 옮긴 기록부.

원본: team3 저장소 thkcs_master 브랜치 src/tag_tracker (tracker_node.py, triangulate.py).
실물 로봇 3/3 확정 기록이 있는 규칙을 그대로 쓰고, 우리 임무 상태 머신(Mission)이 쓰던
MarkerBook과 같은 조회 함수(confirmed/position/next_target/...)를 제공한다.

확정 조건 (confirm_hits):
  1) confirm_window_s 안에 confirm_hits번 이상 보였고
  2) 그 관측들의 map 위치가 agree_tol_m 안에서 일치하고 (벗어난 몇 개는 빼고 일치하는 묶음으로 판정)
  3) 서로 다른 시점에서 봤고 (카메라 이동 min_baseline_m 이상 또는 방향 차 min_dyaw_rad 이상)
  4) 두 시점의 방향선으로 삼각측량한 크기가 일정함 (size_tol_rel) - 크기가 하나로 정해지지 않는
     가짜 사각형(의자 다리 사이, 상자 모서리 등)을 거름
쿼터니언은 모두 (w, x, y, z) 순서.
"""
from __future__ import annotations

import math

import numpy as np


# ---------- 쿼터니언 ----------
def quat_mul(a, b):
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_to_rotmat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_quat(R):
    """회전 행렬 -> (w, x, y, z)."""
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q, float)
    return q / np.linalg.norm(q)


def quat_yaw(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compose(camera_tf, det_pose):
    """camera_tf: (pos[3], quat[4]) map->camera, det_pose: (pos[3], quat[4]) camera->tag."""
    cam_pos, cam_quat = np.asarray(camera_tf[0], float), np.asarray(camera_tf[1], float)
    R = quat_to_rotmat(cam_quat)
    pos = R @ np.asarray(det_pose[0], float) + cam_pos
    quat = quat_mul(cam_quat, det_pose[1])
    n = np.linalg.norm(quat)
    return pos, (quat / n if n > 1e-12 else np.array([1.0, 0, 0, 0]))


# ---------- 관측 품질 ----------
def incidence_deg(cam_pos, tag_pos, tag_quat):
    """마커 면의 법선과 카메라 시선 사이 각. 0 = 정면."""
    q = np.asarray(tag_quat, float)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return 0.0
    normal = quat_to_rotmat(q / n) @ np.array([0.0, 0.0, 1.0])
    to_cam = np.asarray(cam_pos, float) - np.asarray(tag_pos, float)
    d = float(np.linalg.norm(to_cam))
    if d < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(normal, to_cam) / d)))))


def pose_score(distance_m, incidence):
    """관측 하나의 위치 신뢰도 (작을수록 좋음): 가깝고 정면일수록."""
    d = max(0.05, float(distance_m))
    inc = math.radians(max(0.0, min(89.0, float(incidence))))
    return d * (1.0 + 2.0 * (1.0 / math.cos(inc) - 1.0))


def spread_m(positions):
    pts = [np.asarray(p, float)[:2] for p in positions]
    m = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            m = max(m, float(np.linalg.norm(pts[i] - pts[j])))
    return m


def viewpoint_spread(cams):
    """(최대 이동 거리, 최대 방향 차) 카메라 시점 사이 [m, rad]."""
    cs = [tuple(map(float, c)) for c in cams if c is not None]
    md = my = 0.0
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            a, b = cs[i], cs[j]
            md = max(md, math.hypot(a[0] - b[0], a[1] - b[1]))
            my = max(my, abs((a[2] - b[2] + math.pi) % (2.0 * math.pi) - math.pi))
    return md, my


def confirm_hits(hits, need, window_s, agree_tol_m, now_s, min_baseline_m=0.0,
                 min_dyaw_rad=0.0):
    """(확정 여부, 관측 위치 퍼짐 m). thkcs tracker_node.confirm_hits와 같은 규칙."""
    need = max(1, int(need or 1))
    if len(hits) < need:
        return False, spread_m([h['pos'] for h in hits if h.get('pos')])
    timed = [h for h in hits if h.get('t') is not None]
    if window_s and window_s > 0 and now_s is not None and timed:
        recent = [h for h in timed if (now_s - h['t']) <= window_s]
    else:
        recent = hits
    if len(recent) < need:
        return False, spread_m([h['pos'] for h in recent if h.get('pos')])
    posed_hits = [h for h in recent if h.get('pos')]
    posed = [h['pos'] for h in posed_hits]
    sp = spread_m(posed)
    if need >= 2 and len(posed) < need:
        return False, sp

    def _viewpoint_ok(subset):
        if not ((min_baseline_m and min_baseline_m > 0) or (min_dyaw_rad and min_dyaw_rad > 0)):
            return True
        cams = [h['cam'] for h in subset if h.get('cam') is not None]
        if need >= 2 and len(cams) < 2:
            return False
        if len(cams) >= 2:
            base, dyaw = viewpoint_spread(cams)
            if base < (min_baseline_m or 0.0) and dyaw < (min_dyaw_rad or 0.0):
                return False
        return True

    if agree_tol_m and agree_tol_m > 0 and len(posed) >= 2 and sp > agree_tol_m:
        # 벗어난 관측 몇 개(앞 물체에 깊이가 번진 것 등)는 빼고, 서로 일치하는 묶음으로 판정
        best_cluster, best_sp = None, sp
        for anchor in posed_hits:
            ap = anchor['pos']
            cand = [h for h in posed_hits if math.dist(h['pos'], ap) <= agree_tol_m]
            while len(cand) >= need and spread_m([h['pos'] for h in cand]) > agree_tol_m:
                cand.sort(key=lambda h: math.dist(h['pos'], ap))
                cand.pop()
            if len(cand) >= need:
                csp = spread_m([h['pos'] for h in cand])
                if csp <= agree_tol_m and _viewpoint_ok(cand):
                    if (best_cluster is None or len(cand) > len(best_cluster)
                            or (len(cand) == len(best_cluster) and csp < best_sp)):
                        best_cluster, best_sp = cand, csp
        if best_cluster is not None:
            return True, best_sp
        return False, sp
    if not _viewpoint_ok(recent):
        return False, sp
    return True, sp


# ---------- 크기 없는 삼각측량 (thkcs triangulate.py) ----------
def _unit(v):
    n = math.sqrt(sum(float(t) * float(t) for t in v))
    if n <= 0.0 or not math.isfinite(n):
        return [0.0, 0.0, 0.0]
    return [float(t) / n for t in v]


def bearing_from_camera(cam_quat, marker_in_cam):
    """카메라 -> 마커 방향 (map 기준 단위 벡터). 크기 가정과 무관한 부분."""
    return _unit(quat_to_rotmat(cam_quat) @ np.asarray(marker_in_cam, float))


def ray_pair(c1, u1, c2, u2):
    u1, u2 = _unit(u1), _unit(u2)
    if u1 == [0.0, 0.0, 0.0] or u2 == [0.0, 0.0, 0.0]:
        return 0.0, 0.0, float('inf'), False
    cross = float(np.linalg.norm(np.cross(u1, u2)))
    base = float(np.linalg.norm(np.subtract(c2, c1)))
    if cross < 1e-3 or base < 1e-3:
        return 0.0, 0.0, float('inf'), False
    a11 = float(np.dot(u1, u1))
    a12 = -float(np.dot(u1, u2))
    a22 = float(np.dot(u2, u2))
    dc = np.subtract(c2, c1)
    b1 = float(np.dot(u1, dc))
    b2 = -float(np.dot(u2, dc))
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-9:
        return 0.0, 0.0, float('inf'), False
    s1 = (b1 * a22 - a12 * b2) / det
    s2 = (a11 * b2 - a12 * b1) / det
    if s1 <= 0.0 or s2 <= 0.0:
        return s1, s2, float('inf'), False
    p1 = np.add(c1, np.multiply(s1, u1))
    p2 = np.add(c2, np.multiply(s2, u2))
    return s1, s2, float(np.linalg.norm(p1 - p2)), True


def implied_sizes(hits, min_baseline_m=0.4, min_angle_rad=0.03, max_pairs=24):
    """시점 쌍마다 (삼각측량 거리 / 검출기가 낸 거리). 진짜 마커는 모든 쌍에서 같은 값."""
    ok_hits = [h for h in hits if h.get('cpos') and h.get('ub') and h.get('dist')
               and h['dist'] > 0.0]
    why = {'n_hits': len(hits), 'n_usable': len(ok_hits)}
    if len(ok_hits) < 2:
        why['reason'] = '카메라 자세·방향이 있는 관측 부족'
        return [], why
    ratios, tried = [], 0
    for i in range(len(ok_hits)):
        for j in range(i + 1, len(ok_hits)):
            if tried >= max_pairs:
                break
            tried += 1
            a, b = ok_hits[i], ok_hits[j]
            if math.dist(a['cpos'], b['cpos']) < min_baseline_m:
                continue
            dot = max(-1.0, min(1.0, float(np.dot(a['ub'], b['ub']))))
            if math.acos(dot) < min_angle_rad:
                continue
            s1, s2, resid, good = ray_pair(a['cpos'], a['ub'], b['cpos'], b['ub'])
            if not good or not math.isfinite(resid) or resid > 0.30:
                continue
            ratios.append(0.5 * (s1 / a['dist'] + s2 / b['dist']))
        if tried >= max_pairs:
            break
    if not ratios:
        why['reason'] = '쓸 수 있는 시점 쌍 없음 (이동 부족/정면으로만 접근)'
    return ratios, why


def size_summary(ratios, assumed_size_m):
    if not ratios:
        return {'n_pairs': 0}
    r = sorted(ratios)
    med = r[len(r) // 2] if len(r) % 2 else 0.5 * (r[len(r) // 2 - 1] + r[len(r) // 2])
    spread = (r[-1] - r[0]) / med if med > 0 else float('inf')
    return {'n_pairs': len(r), 'median_ratio': round(med, 3), 'min_ratio': round(r[0], 3),
            'max_ratio': round(r[-1], 3), 'spread_rel': round(spread, 3),
            'implied_marker_size_m': round(assumed_size_m * med, 4)}


# ---------- 기록부 ----------
class TagBook:
    """Mission이 쓰는 MarkerBook과 같은 조회 함수를 가진 thkcs 방식 기록부.

    접근(다가가서 다시 보기) 대상: ID가 읽혔고 아직 확정 안 된 마커 중
    side_px >= approach_min_side_px, 거리 <= approach_max_range_m 로 보인 적이 있는 것.
    """

    def __init__(self, confirm_hits=3, confirm_window_s=4.0, agree_tol_m=0.8,
                 min_baseline_m=0.03, min_dyaw_rad=0.10, size_tol_rel=0.35,
                 tri_min_baseline_m=0.4, marker_size_m=0.13, max_pose_range_m=0.0,
                 max_z_m=0.0, min_z_m=-1e9, approach_min_side_px=20.0,
                 approach_max_range_m=10.0, max_attempts=2, max_hits=24, verify_pan=0.25):
        self.need = int(confirm_hits)
        self.window = float(confirm_window_s)
        self.agree = float(agree_tol_m)
        self.min_baseline = float(min_baseline_m)
        self.min_dyaw = float(min_dyaw_rad)
        self.size_tol = float(size_tol_rel)
        self.tri_min_baseline = float(tri_min_baseline_m)
        self.marker_size = float(marker_size_m)
        self.max_pose_range = float(max_pose_range_m)
        self.max_z = float(max_z_m)
        self.min_z = float(min_z_m)
        self.approach_min_side = float(approach_min_side_px)
        self.approach_max_range = float(approach_max_range_m)
        self.max_attempts = int(max_attempts)
        self.max_hits = int(max_hits)
        self.markers = {}          # id -> 기록
        self.suspects = []         # v9: 후보(ID 못 읽은 사각형) 기능 없음 - Mission 호환용
        self.still_min = 0         # Mission의 HOLD 단계 끔 (멈춰서 모을 필요 없음)
        self.verify_pan = float(verify_pan)   # 접근 도착 후 작은 회전 [rad] (thkcs 14° pan)
        self.n_rejected_z = 0

    # ---------- 입력 ----------
    def add_tag(self, mid, t, cam_pos, cam_quat, tag_cam, tag_quat_cam=None, dist=None,
                side_px=0.0, pos=None):
        """관측 하나 추가. 새로 확정된 ID 목록을 돌려줌.

        cam_pos/cam_quat: map <- 카메라 광학 프레임 (wxyz). tag_cam: 카메라 기준 마커 중심.
        pos: map 기준 마커 위치(깊이·LiDAR로 구한 것). 없으면 cam_pos + R @ tag_cam.
        """
        mid = int(mid)
        cam_pos = np.asarray(cam_pos, float)
        cam_quat = np.asarray(cam_quat, float)
        tq = np.asarray(tag_quat_cam if tag_quat_cam is not None else (1.0, 0, 0, 0), float)
        p_map, q_map = compose((cam_pos, cam_quat), (tag_cam, tq))
        if pos is not None:
            p_map = np.asarray(pos, float)
        if self.max_z > 0 and float(p_map[2]) > self.max_z:
            self.n_rejected_z += 1
            return []
        if float(p_map[2]) < self.min_z:
            self.n_rejected_z += 1
            return []
        d = float(dist) if dist is not None else float(np.linalg.norm(tag_cam))
        inc = incidence_deg(cam_pos, p_map, q_map) if tag_quat_cam is not None else 0.0
        rec = self.markers.get(mid)
        if rec is None:
            rec = self.markers[mid] = {
                'id': mid, 'hits': [], 'confirmed': False, 'count': 0, 'attempts': 0,
                'best_pose': None, 'best_score': float('inf'), 'best_distance_m': None,
                'best_quat': None, 'max_side_px': 0.0, 'min_dist': float('inf'),
                'spread_m': 0.0, 'size': {}, 'why': ''}
        rec['count'] += 1
        rec['last_t'] = t
        rec['last_pose'] = p_map.tolist()
        rec['max_side_px'] = max(rec['max_side_px'], float(side_px))
        rec['min_dist'] = min(rec['min_dist'], d)
        rec['hits'].append({
            't': t, 'pos': p_map.tolist(), 'dist': d, 'inc': inc,
            'cam': [float(cam_pos[0]), float(cam_pos[1]), quat_yaw(cam_quat)],
            'side_px': float(side_px), 'cpos': [float(v) for v in cam_pos],
            'ub': bearing_from_camera(cam_quat, tag_cam)})
        del rec['hits'][:-self.max_hits]
        plausible = not (self.max_pose_range > 0 and d > self.max_pose_range)
        if plausible:
            sc = pose_score(d, inc)
            if sc < rec['best_score']:
                rec['best_pose'], rec['best_score'] = p_map.tolist(), sc
                rec['best_distance_m'], rec['best_quat'] = d, q_map.tolist()
        if rec['confirmed']:
            return []
        ok, sp = confirm_hits(rec['hits'], self.need, self.window, self.agree, t,
                              self.min_baseline, self.min_dyaw)
        rec['spread_m'] = sp
        rec['why'] = '' if ok else self._why(rec, t)
        if ok and self.size_tol > 0:
            size_hits = [h for h in rec['hits'] if h.get('t') is None or t - h['t'] <= self.window]
            ratios, why = implied_sizes(size_hits, min_baseline_m=self.tri_min_baseline)
            summ = size_summary(ratios, self.marker_size)
            rec['size'] = summ
            if summ.get('n_pairs', 0) >= 2 and summ['spread_rel'] > self.size_tol:
                ok = False
                rec['why'] = (f"크기 불일치 {summ['min_ratio']:.2f}~{summ['max_ratio']:.2f}배 "
                              f"(퍼짐 {summ['spread_rel']:.2f} > {self.size_tol:.2f})")
        if ok:
            rec['confirmed'] = True
            rec['confirmed_t'] = t
            rec['why'] = '확정'
            return [mid]
        return []

    def _why(self, rec, t):
        recent = [h for h in rec['hits'] if t is None or t - h['t'] <= self.window]
        if len(recent) < self.need:
            return f'최근 {self.window:.0f}초 관측 {len(recent)}/{self.need}'
        sp = spread_m([h['pos'] for h in recent])
        if self.agree > 0 and sp > self.agree:
            return f'위치 불일치 {sp:.2f}m'
        base, dyaw = viewpoint_spread([h['cam'] for h in recent])
        return f'시점 하나뿐 (이동 {base:.2f}m, 회전 {math.degrees(dyaw):.0f}°)'

    # ---------- 조회 (MarkerBook 호환) ----------
    def position(self, mid):
        m = self.markers.get(mid)
        if m is None:
            return None
        p = m['best_pose'] or m.get('last_pose')
        return None if p is None else np.asarray(p[:2], float)

    def position3(self, mid):
        m = self.markers.get(mid)
        if m is None:
            return None
        p = m['best_pose'] or m.get('last_pose')
        return None if p is None else [float(v) for v in p]

    def normal(self, mid):
        """마커 면이 향하는 방향 (map xy 단위 벡터)."""
        m = self.markers.get(mid)
        if not m or m['best_quat'] is None:
            return None
        n = quat_to_rotmat(m['best_quat']) @ np.array([0.0, 0.0, 1.0])
        k = math.hypot(n[0], n[1])
        return np.array([n[0] / k, n[1] / k]) if k > 0.2 else None

    def size(self, mid):
        m = self.markers.get(mid)
        if not m or not m['size']:
            return None
        return m['size'].get('implied_marker_size_m')

    def is_confirmed(self, mid):
        m = self.markers.get(mid)
        return bool(m and m['confirmed'])

    def confirm_status(self, mid):
        m = self.markers.get(mid)
        if m is None:
            return False, '관측 없음'
        return m['confirmed'], (m['why'] or '')

    def confirmed(self):
        return [i for i in sorted(self.markers) if self.markers[i]['confirmed']]

    def tentative(self):
        return [i for i in sorted(self.markers)
                if not self.markers[i]['confirmed'] and self.position(i) is not None]

    def still_count(self, mid):
        return 0

    def marker_near(self, xy, tol=0.5):
        for i in self.markers:
            p = self.position(i)
            if p is not None and np.linalg.norm(np.asarray(xy) - p) < tol:
                return i
        return None

    def active_suspects(self):
        return []

    # ---------- 접근 대상 ----------
    def next_target(self, robot_xy):
        """다시 보러 갈 미확정 마커: 크게(가까이) 보인 적이 있고 시도 횟수가 남은 것, 가까운 순."""
        r = np.asarray(robot_xy, float)
        best = None
        for i in self.tentative():
            m = self.markers[i]
            if m['attempts'] >= self.max_attempts:
                continue
            if m['max_side_px'] < self.approach_min_side or m['min_dist'] > self.approach_max_range:
                continue
            p = self.position(i)
            d = float(np.linalg.norm(p - r))
            if best is None or d < best[0]:
                best = (d, {'kind': 'marker', 'id': i, 'xy': p, 'normal': self.normal(i),
                            'attempts': m['attempts']})
        return best[1] if best else None

    def mark_attempt(self, target, reject=False):
        if target.get('kind') == 'marker' and target['id'] in self.markers:
            self.markers[target['id']]['attempts'] += 1

    def report(self, n_max=3):
        """확정 마커 먼저, 모자라면 미확정(관측 많은 순)으로 채움."""
        out = []
        for i in self.confirmed():
            p = self.position3(i)
            out.append({'id': i, 'x': p[0], 'y': p[1], 'z': p[2], 'confirmed': True,
                        'count': self.markers[i]['count'], 'size': self.size(i)})
        rest = sorted(self.tentative(), key=lambda i: -self.markers[i]['count'])
        for i in rest:
            if len(out) >= n_max:
                break
            p = self.position3(i)
            out.append({'id': i, 'x': p[0], 'y': p[1], 'z': p[2], 'confirmed': False,
                        'count': self.markers[i]['count'], 'size': self.size(i)})
        return out
