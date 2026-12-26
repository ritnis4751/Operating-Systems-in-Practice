"""ROS 없이 쓰는 기하 계산 모음."""
import math

import numpy as np


def wrap(a):
    """각도를 [-pi, pi)로."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def make_T(translation, quat):
    """translation=(x,y,z), quat=(x,y,z,w) -> 4x4 변환 행렬."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(*quat)
    T[:3, 3] = translation
    return T


def yaw_from_quat(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def ray_hit(points_xy, origin_xy, dir_xy, base_tol=0.05, ang_tol=0.015,
            min_t=0.15, max_t=12.0, depth_band=0.15):
    """2D 광선이 LiDAR 점들과 처음 만나는 지점.

    points_xy: (N,2), origin_xy/dir_xy: (2,) (dir은 단위 벡터)
    반환: (t, hit_xy) 또는 None
    """
    if points_xy is None or len(points_xy) == 0:
        return None
    o = np.asarray(origin_xy, float)
    d = np.asarray(dir_xy, float)
    rel = np.asarray(points_xy, float) - o
    t = rel @ d
    perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
    ok = (t > min_t) & (t < max_t) & (perp < base_tol + ang_tol * t)
    if not ok.any():
        return None
    tt = t[ok]
    t0 = tt.min()
    t_hit = float(np.median(tt[tt < t0 + depth_band]))
    return t_hit, o + d * t_hit


def wall_normal(points_xy, hit_xy, toward_xy, radius=0.3, min_pts=5):
    """hit 주변 LiDAR 점들에 직선을 맞춰 벽 법선(관측자 쪽 방향)을 구한다."""
    if points_xy is None or len(points_xy) == 0:
        return None
    p = np.asarray(points_xy, float)
    h = np.asarray(hit_xy, float)
    near = p[np.linalg.norm(p - h, axis=1) < radius]
    if len(near) < min_pts:
        return None
    c = near - near.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    if w[1] <= 1e-9 or w[0] / w[1] > 0.25:   # 직선 형태가 아님 (모서리 등)
        return None
    n = v[:, 0]
    if n @ (np.asarray(toward_xy, float) - h) < 0:
        n = -n
    return n / (np.linalg.norm(n) or 1.0)


def triangulate(origins, dirs, min_angle_deg=12.0):
    """여러 2D 방향선의 최소제곱 교점. 반환: (xy, rms 오차) 또는 None."""
    o = np.asarray(origins, float)
    d = np.asarray(dirs, float)
    if len(o) < 2:
        return None
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    ang = np.arctan2(d[:, 1], d[:, 0])
    spread = np.max(np.abs(wrap(ang - ang[0])))
    if spread < math.radians(min_angle_deg):
        return None
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for oi, di in zip(o, d):
        P = np.eye(2) - np.outer(di, di)
        A += P
        b += P @ oi
    if np.linalg.cond(A) > 1e6:
        return None
    x = np.linalg.solve(A, b)
    rel = x - o
    if np.any(np.sum(rel * d, axis=1) < 0):   # 교점이 관측자 뒤쪽
        return None
    perp = np.abs(rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0])
    return x, float(np.sqrt(np.mean(perp ** 2)))


def backing_plane(points_xy, hit_xy, size, max_rms=0.025, min_pts=4, extent_ratio=0.8,
                  inlier_tol=0.02):
    """마커 뒤가 마커 폭 이상 이어지는 평평한 면인지 검사한다 (다리·의자·사람 배제).

    hit 주변 (size/2 + 10cm) 안의 LiDAR 점에서, hit 근처 점쌍으로 만든 직선 중
    inlier_tol 안에 드는 점이 가장 많은 직선을 고른다 (모서리 너머 점은 이상치로 빠짐).
    그 inlier들이 직선 방향으로 size * extent_ratio 이상 퍼져 있고, 잔차 RMS ≤ max_rms,
    점 사이 빈틈 ≤ max(6cm, 0.3 * size)이면 평면.
    12/10: 작은 박스 모서리 근처 마커가 전체 점 RMS 방식에서 계속 탈락해 바꿈.
    반환: (ok, extent[m], rms[m])
    """
    if points_xy is None or len(points_xy) == 0 or size is None:
        return False, 0.0, float('inf')
    p = np.asarray(points_xy, float)
    h = np.asarray(hit_xy, float)
    radius = 0.5 * float(size) + 0.10
    near = p[np.linalg.norm(p - h, axis=1) < radius]
    if len(near) < min_pts:
        return False, 0.0, float('inf')
    core = near[np.linalg.norm(near - h, axis=1) < max(0.05, 0.3 * float(size))]
    if len(core) == 0:
        core = near[np.argsort(np.linalg.norm(near - h, axis=1))[:3]]
    best = None
    for a in core:
        for b in near:
            v = b - a
            n = np.linalg.norm(v)
            if n < 0.03:
                continue
            d = v / n
            dist = np.abs((near - a) @ np.array([-d[1], d[0]]))
            inl = dist < inlier_tol
            if best is None or inl.sum() > best.sum():
                best = inl
    if best is None or best.sum() < min_pts:
        return False, 0.0, float('inf')
    q = near[best]
    c = q - q.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    along = c @ v[:, 1]
    across = c @ v[:, 0]
    extent = float(along.max() - along.min())
    rms = float(np.sqrt(np.mean(across ** 2)))
    gap = float(np.diff(np.sort(along)).max()) if len(along) > 1 else 0.0
    max_gap = max(0.06, 0.3 * float(size))
    ok = extent >= extent_ratio * float(size) and rms <= max_rms and gap <= max_gap
    return ok, extent, rms
