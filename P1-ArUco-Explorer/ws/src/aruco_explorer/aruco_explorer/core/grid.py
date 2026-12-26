"""탐색 격자: 지오펜스, 카메라 커버리지, NBV(다음 관측 지점) 계획."""
import math

import cv2
import numpy as np

FREE, OCC, UNK, OUT = 0, 1, 2, 3


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def studio_region(size_x, size_y, start_x, start_y, start_yaw_deg, margin=0.5):
    """스튜디오 크기와 그 안에서의 시작 자세로 지오펜스를 만든다.

    스튜디오 좌표: 한쪽 모서리가 원점, x는 size_x 방향, y는 size_y 방향.
    map 좌표: 원점 = 시작 위치, x축 = 시작할 때 로봇이 보는 방향 (SLAM 기본).
    반환: (bounds, rect)  -> SearchGrid(bounds=bounds, rect=rect)
    """
    yaw = math.radians(start_yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    xs, ys = [], []
    for px, py in ((-margin, -margin), (size_x + margin, -margin),
                   (size_x + margin, size_y + margin), (-margin, size_y + margin)):
        dx, dy = px - start_x, py - start_y
        xs.append(c * dx + s * dy)          # 스튜디오 -> map (시작 자세의 역변환)
        ys.append(-s * dx + c * dy)
    bounds = (min(xs), max(xs), min(ys), max(ys))
    rect = (size_x, size_y, start_x, start_y, yaw, margin)
    return bounds, rect


def unknown_start_region(size_x, size_y, margin=1.0):
    """스튜디오 크기만 알고 시작 위치·방향은 모를 때의 지오펜스.

    스튜디오 안의 어떤 두 점도 대각선 길이보다 멀 수 없으므로,
    시작점에서 (대각선 + 여유) 안쪽만 보면 스튜디오 전체가 반드시 포함된다.
    반환: (bounds, reach_radius)  -> SearchGrid(bounds=bounds, reach_radius=reach_radius)
    """
    r = math.hypot(size_x, size_y) + margin
    return (-r, r, -r, r), r


class SearchGrid:
    def __init__(self, bounds=(-15.0, 15.0, -15.0, 15.0), res=0.05,
                 hfov_deg=66.0, r_far=3.0, r_near=1.5, r_near_min=0.7,
                 max_incidence_deg=55.0, robot_radius=0.22, cand_clearance=0.35,
                 cand_spacing=0.4, ray_step_deg=1.5, lam=0.25, w_level1=0.4,
                 w_frontier=0.5, r_frontier=3.0, min_gain=6.0, max_cands=500,
                 occ_thresh=65, free_thresh=25, seed=0, rect=None, reach_radius=None,
                 hole_fill=0.25, minor_size=0.2, cand_clearance_min=0.25,
                 min_goal_dist=0.6, carry_radius=0.15, w_heading=0.3,
                 w_close=0.5, w_cont=0.5, cont_radius=1.0, cont_ticks=100,
                 minor_clearance=0.35, spread_cells=1, inc_exp=0.5,
                 corner_inc_deg=35.0, r_min=0.0, leg_gap=0.0, dot_size=0.3, time_score=True, v_eff=0.25, w_eff=0.8, t_goal=2.0,
                 w_obj=0.0, obj_max=2.5, obj_radius=3.0,
                 w_corner=0.0, corner_radius=1.0,
                 w_standoff=0.0, standoff_lo=0.55, standoff_hi=1.8):
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.res = float(res)
        self.W = int(math.ceil((self.xmax - self.xmin) / self.res))
        self.H = int(math.ceil((self.ymax - self.ymin) / self.res))
        self.hfov = math.radians(hfov_deg)
        self.r_far, self.r_near, self.r_near_min = r_far, r_near, r_near_min
        self.cos_inc = math.cos(math.radians(max_incidence_deg))
        self.robot_radius = robot_radius
        self.cand_clearance = cand_clearance
        self.cand_spacing = cand_spacing
        self.ray_step = math.radians(ray_step_deg)
        self.lam, self.w1, self.wf = lam, w_level1, w_frontier
        self.r_frontier = r_frontier
        self.min_gain = min_gain
        self.max_cands = max_cands
        self.occ_thresh, self.free_thresh = occ_thresh, free_thresh
        self.rng = np.random.default_rng(seed)
        self.hole_fill = hole_fill
        # 다리·의자처럼 작은 점 장애물: 가장 긴 변이 이보다 짧은 벽 덩어리 [m]
        self.minor_size = minor_size
        # 후보가 없을 때 낮춰 쓰는 여유 거리, 이보다 가까운 목표는 이동 대신 제자리 회전 [m]
        self.cand_clearance_min = cand_clearance_min
        self.min_goal_dist = min_goal_dist
        # 지도가 갱신될 때 커버리지 기록을 이어받는 반경 [m]
        self.carry_radius = carry_radius
        # 지금 바라보는 방향의 후보를 우대 (0이면 끔). 왕복 이동 억제용
        self.w_heading = w_heading
        # 다리 같은 작은 장애물에서 후보 지점이 떨어져야 하는 거리 [m].
        # 12/10 가제보: 0.22로는 다리 사이 목표만 고르다 Nav2가 못 가서 출발점에 4분 갇힘
        self.minor_clearance = minor_clearance
        # 본 벽 셀의 이웃 벽 셀에도 "봤다"를 전염 (SLAM이 벽을 2칸 두께로 그리면 안쪽 칸은
        # 광선이 안 닿아 영원히 빨간색으로 남음). 이웃 중 이쪽을 향한 셀(법선이 로봇 쪽)이나
        # 벽 안쪽 셀(법선 없음)에만 -> 얇은 벽 반대편 면은 전염되지 않음
        self.spread_cells = spread_cells
        # 비스듬히 볼 때 판독 거리 = 정면 거리 x cos(각도)^inc_exp.
        # 합성 실험(out/read_model.txt): 45°에서 정면의 0.67~0.74배 -> 실제로는 inc_exp ~ 1.0
        self.inc_exp = inc_exp
        self.r_min = float(r_min)          # v9 (thkcs): 이보다 가까운 벽은 봤다로 치지 않음
        # v9.3: 로봇이 못 지나가는 간격(leg_gap 미만)으로 붙은 장애물 사이를 메워 벽으로 봄
        #       (의자 줄, 다리 촘촘한 의자 무리). 0이면 끔.
        self.leg_gap = float(leg_gap)
        self.dot_size = float(dot_size)   # 점 장애물로 보는 조각 크기 상한 [m]
        self.leg_cluster = None
        self._robot_xy = None
        # 볼록 꼭짓점 칸: 면과 비스듬히 붙은 마커가 있을 수 있으므로 꼭짓점 이등분선(법선)에서
        # corner_inc_deg 안에서 본 것만 "봤다"로 친다. 옆면에서 전염도 받지 않음. (가산점은 없음)
        self.cos_corner = math.cos(math.radians(corner_inc_deg))
        self.corner = np.zeros((self.H, self.W), bool)
        # 12/11: 튀어나온 모서리 주변 벽 (모서리 옆면을 안 보고 지나갔음)
        self.w_corner, self.corner_radius = float(w_corner), float(corner_radius)
        self.concave = np.zeros((self.H, self.W), bool)
        # 목표 점수 = 이득 / (t_goal + 이동거리/v_eff + 회전각/w_eff)  ("초당 볼 수 있는 칸 수")
        # 회전각 = |지금 방향 -> 가는 방향| + |가는 방향 -> 목표에서 볼 방향|
        self.time_score, self.v_eff, self.w_eff, self.t_goal = time_score, v_eff, w_eff, t_goal
        # v9 (thkcs coverage.tsp_vantage_tour의 'sightseeing standoff'): 벽에서 standoff_lo~hi로
        # 떨어진 후보일수록 점수를 최대 (1 + w_standoff)배. 벽에 붙지 않고 한 번에 넓게 보게 함
        self.w_standoff, self.standoff_lo, self.standoff_hi = w_standoff, standoff_lo, standoff_hi
        # 반쯤 본 상자 마저 보기: 크기 obj_max 이하 덩어리(상자) 중 일부만 가까이서 본 것이
        # 로봇 obj_radius 안에 있으면 그 상자의 안 본 칸 이득 x (1 + w_obj)
        self.w_obj, self.obj_max, self.obj_radius = w_obj, obj_max, obj_radius
        self.obj_lab = np.zeros((self.H, self.W), np.int32)
        self._obj_mask = None
        # 가까이서 보는 벽 가중치 추가분, 최근 가까이서 본 벽 주변(이어보기) 가산 비율
        self.w_close = w_close
        self.w_cont, self.cont_radius, self.cont_ticks = w_cont, cont_radius, cont_ticks
        self._tick = 0
        self._cont_mask = None

        self.cls = np.full((self.H, self.W), UNK, np.uint8)
        self.best_dist = np.full((self.H, self.W), np.inf, np.float32)
        self._near_tick = np.full((self.H, self.W), -10 ** 9, np.int64)   # 마지막으로 가까이서 본 tick
        self.clear = np.zeros((self.H, self.W), np.float32)
        self.clear_major = np.zeros((self.H, self.W), np.float32)
        self.minor = np.zeros((self.H, self.W), bool)
        self._occ_prev = None
        self._bd_mem = np.full((self.H, self.W), np.inf, np.float32)   # 지우지 않는 관측 기록
        self.nx = np.zeros((self.H, self.W), np.float32)
        self.ny = np.zeros((self.H, self.W), np.float32)
        self.has_map = False
        # 회전된 사각형 지오펜스 (studio_region 참고). None이면 bounds 전체 사용
        self.region = None
        if rect is not None:
            L, Wd, sx, sy, yaw, m = rect
            cx, cy = self.c2w(np.arange(self.H), np.arange(self.W))
            gx, gy = np.meshgrid(cx, cy)         # (H, W) 셀 중심의 map 좌표
            c, s = math.cos(yaw), math.sin(yaw)
            px = sx + c * gx - s * gy            # map -> 스튜디오
            py = sy + s * gx + c * gy
            self.region = (px >= -m) & (px <= L + m) & (py >= -m) & (py <= Wd + m)
        # 시작 위치를 모를 때: 로봇이 지나간 모든 지점에서 reach_radius 안쪽만 남김
        self.reach_radius = reach_radius
        self._noted = None
        if reach_radius is not None:
            self.note_position(0.0, 0.0)          # map 원점 = 시작 위치

    def note_position(self, x, y, min_move=1.0):
        """로봇이 실제로 있었던 위치를 알려주면 지오펜스를 좁힌다 (reach_radius 모드).

        스튜디오 안의 점은 로봇이 있었던 모든 위치에서 대각선 길이 안에 있어야 하므로
        움직일수록 가능한 영역이 줄어든다. 스튜디오 안쪽은 절대 잘라내지 않는다.
        """
        if self.reach_radius is None:
            return False
        if self._noted is not None and math.hypot(x - self._noted[0], y - self._noted[1]) < min_move:
            return False
        self._noted = (x, y)
        cx, cy = self.c2w(np.arange(self.H), np.arange(self.W))
        disc = ((cx[None, :] - x) ** 2 + (cy[:, None] - y) ** 2) <= self.reach_radius ** 2
        self.region = disc if self.region is None else (self.region & disc)
        self.cls[~self.region] = OUT
        return True

    # ---------- 좌표 ----------
    def w2c(self, x, y):
        return (int(math.floor((y - self.ymin) / self.res)),
                int(math.floor((x - self.xmin) / self.res)))

    def c2w(self, i, j):
        return (self.xmin + (np.asarray(j) + 0.5) * self.res,
                self.ymin + (np.asarray(i) + 0.5) * self.res)

    def on_major(self, x, y, radius=0.15):
        """(x, y) 근처 radius 안에 큰 장애물(벽·상자) 칸이 있는지.
        작은 덩어리(minor, 다리 등)만 있거나 장애물이 없으면 False. 지도가 없으면 True."""
        if self.cls is None:
            return True
        i, j = self.w2c(x, y)
        k = int(math.ceil(radius / self.res))
        a0, a1 = max(0, i - k), min(self.H, i + k + 1)
        b0, b1 = max(0, j - k), min(self.W, j + k + 1)
        if a0 >= a1 or b0 >= b1:
            return False
        occ = self.cls[a0:a1, b0:b1] == OCC
        if not occ.any():
            return True          # 지도에 아직 없음 (멀리서 본 벽 등) -> 판단 보류
        return bool((occ & ~self.minor[a0:a1, b0:b1]).any())

    def inside(self, i, j):
        return 0 <= i < self.H and 0 <= j < self.W

    # ---------- 지도 갱신 ----------
    def update_map(self, data, origin_xy, map_res):
        """data: (h,w) int8 OccupancyGrid (-1 미탐색, 0~100). 지오펜스 격자로 다시 샘플링."""
        data = np.asarray(data)
        h, w = data.shape
        xs, ys = self.c2w(np.arange(self.H), np.arange(self.W))
        mj = np.floor((xs - origin_xy[0]) / map_res).astype(int)
        mi = np.floor((ys - origin_xy[1]) / map_res).astype(int)
        okj = (mj >= 0) & (mj < w)
        oki = (mi >= 0) & (mi < h)
        cls = np.full((self.H, self.W), UNK, np.uint8)
        sub = data[np.ix_(mi[oki], mj[okj])]
        c = np.full(sub.shape, UNK, np.uint8)
        c[(sub >= 0) & (sub <= self.free_thresh)] = FREE
        c[sub >= self.occ_thresh] = OCC
        cls[np.ix_(oki, okj)] = c
        # 실제 SLAM 지도는 빈칸 사이에 미탐색 점이 흩어져 있음 -> 작은 구멍은 빈칸으로 메움
        k = int(round(self.hole_fill / self.res)) | 1
        if k >= 3:
            free = (cls == FREE).astype(np.uint8)
            closed = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            cls[(closed > 0) & (cls == UNK)] = FREE
        if self.region is not None:
            cls[~self.region] = OUT
        self.cls = cls
        self._derive()
        self.has_map = True

    def _derive(self):
        free = (self.cls == FREE).astype(np.uint8)
        occ = self.cls == OCC
        # 작은 점 장애물(책상·의자 다리, 사람 다리, SLAM 잔상): 마커가 붙을 수 없으므로
        # 커버리지 대상과 후보 지점 여유 계산에서 뺀다. 충돌 회피는 Nav2가 맡는다.
        self.minor = np.zeros(occ.shape, bool)
        if occ.any():
            # SLAM 벽은 점선처럼 끊겨 있을 수 있음 -> 1셀씩 불려서 10cm 이하 틈은 이어 붙인 뒤
            # 덩어리 크기를 잰다. (사람 다리 두 개는 약 20cm 떨어져 있어 따로 남음)
            grown = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
            ext = (np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) - 2) * self.res
            small = ext < self.minor_size
            small[0] = False                      # 0번 = 배경
            self.minor = small[lab] & occ
        self._mark_leg_clusters()
        occ = self.cls == OCC
        free = (self.cls == FREE).astype(np.uint8)
        major = occ & ~self.minor
        self.obj_lab = np.zeros(occ.shape, np.int32)
        if self.w_obj > 0 and major.any():
            grown = cv2.dilate(major.astype(np.uint8), np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
            ext = (np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) - 2) * self.res
            isobj = ext <= self.obj_max
            isobj[0] = False
            self.obj_lab = np.where(major & isobj[lab], lab, 0).astype(np.int32)
        nonfree = self.cls != FREE
        # 여유 거리는 "벽(OCC)과 지오펜스 밖"까지만 잼. 미탐색 점이 섞여 있어도 길이 막히지 않게
        notwall = (~occ & (self.cls != OUT)).astype(np.uint8)
        self.clear = cv2.distanceTransform(notwall, cv2.DIST_L2, 5) * self.res
        self.clear[nonfree] = np.minimum(self.clear[nonfree], self.res)
        wallish = major if self.leg_cluster is None else (major | self.leg_cluster)
        notmajor = (~wallish & (self.cls != OUT)).astype(np.uint8)
        self.clear_major = cv2.distanceTransform(notmajor, cv2.DIST_L2, 5) * self.res
        self.clear_major[nonfree] = np.minimum(self.clear_major[nonfree], self.res)
        f = cv2.GaussianBlur(free.astype(np.float32), (0, 0), 1.5)
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        good = mag > 1e-3
        self.nx = np.where(good, gx / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
        self.ny = np.where(good, gy / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
        # 볼록 꼭짓점: 벽 칸인데 세로(위/아래)와 가로(왼/오른) 양쪽 3칸 안에 빈 칸이 있고
        # 법선이 대각선 방향인 곳
        fr = free.astype(bool)
        def near_free(axis):
            m = np.zeros_like(fr)
            for k in range(1, 4):
                m |= np.roll(fr, k, axis=axis) | np.roll(fr, -k, axis=axis)
            return m
        diag = (np.abs(self.nx) > 0.45) & (np.abs(self.ny) > 0.45)
        self.corner = major & near_free(0) & near_free(1) & diag
        # 12/11: 튀어나온(볼록) 모서리 옆면. ㄱ자 벽을 돌아 지나갈 때 모서리 옆면은 진행 방향과
        # 나란해서 카메라에 비스듬히만 잡혀 '안 봄'으로 남는다 -> 모서리에서 corner_radius 안의
        # 벽에 가산점, 이동 중에는 glance()로 옆을 돌아본다.
        self.concave = np.zeros(occ.shape, bool)       # (이름은 유지: 가산 대상 영역)
        if self.w_corner > 0 and self.corner.any():
            k = 2 * int(round(self.corner_radius / self.res)) + 1
            zone = cv2.dilate(self.corner.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            self.concave = zone & major
        # 커버리지 이어받기: SLAM 지도는 벽 표면 셀이 갱신마다 깜빡이고 조금씩 움직인다.
        # 지우기만 하면 이미 본 벽을 다시 보러 가므로, 새 벽 셀은 carry_radius 안의
        # 기존 기록 중 가장 가까운 관측 거리를 물려받는다.
        # 계속 벽이던 셀은 자기 기록을 그대로 쓴다 (매 갱신마다 퍼지면 안 본 벽까지 번짐).
        old = self.best_dist
        np.minimum(self._bd_mem, old, out=self._bd_mem)     # 사라지는 셀의 기록도 보관
        prev = self._occ_prev if self._occ_prev is not None else np.zeros(occ.shape, bool)
        bd = np.where(occ & prev, old, np.inf)
        new = occ & ~prev
        k = 2 * int(round(self.carry_radius / self.res)) + 1
        if k >= 3 and new.any() and np.isfinite(self._bd_mem).any():
            carried = cv2.erode(self._bd_mem, np.ones((k, k), np.uint8))   # 최소값 필터
            bd = np.where(new, carried, bd)
        self.best_dist = bd.astype(np.float32)
        self._occ_prev = occ

    def _mark_leg_clusters(self):
        """v9.3: '쇠창살'처럼 점으로만 찍히는 장애물(의자 다리·바퀴 줄 등)을 하나의 벽으로 본다.
        - 점: 지도에서 따로 떨어진 작은 조각 (가장 긴 변 <= dot_size)
        - 점끼리 간격이 leg_gap(로봇이 못 지나가는 폭) 미만이면 그 사이를 메운다
        - 그렇게 이어진 점이 2개 이상인 무리만 메움 (외따로 있는 점 하나는 그대로)
        벽·상자 같은 큰 장애물은 건드리지 않는다.
        - 메운 칸은 cls=OCC (시선이 막힘), minor=True (커버리지 대상 아님), clear_major에 포함
        로봇이 메운 칸 0.5m 이내에 있으면 그 무리는 무시 (SLAM 오차로 갇혀 계획이 막히지 않게)"""
        self.leg_cluster = None
        occ = self.cls == OCC
        if self.leg_gap <= 0 or not occ.any():
            return
        n, lab, st, _ = cv2.connectedComponentsWithStats(occ.astype(np.uint8), connectivity=8)
        ext = np.maximum(st[:, 2], st[:, 3]) * self.res
        is_dot = ext <= self.dot_size
        is_dot[0] = False
        dots = is_dot[lab]
        if not dots.any():
            return
        r = max(1, int(round(self.leg_gap / 2 / self.res)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        joined = cv2.erode(cv2.dilate(dots.astype(np.uint8), ker), ker)
        ng, glab = cv2.connectedComponents(joined, connectivity=8)
        cnt = np.zeros(ng, int)
        pairs = np.unique(np.stack([glab[dots], lab[dots]], 1), axis=0)
        np.add.at(cnt, pairs[:, 0], 1)
        cnt[0] = 0
        cl = (cnt >= 2)[glab] & ~occ & (self.cls != OUT)
        if self._robot_xy is not None and cl.any():
            i, j = self.w2c(*self._robot_xy)
            rr = int(round(0.5 / self.res))
            i0, i1, j0, j1 = max(0, i - rr), i + rr + 1, max(0, j - rr), j + rr + 1
            if cl[i0:i1, j0:j1].any():
                nn, cl_lab = cv2.connectedComponents(cl.astype(np.uint8), connectivity=8)
                bad = np.unique(cl_lab[i0:i1, j0:j1])
                cl &= ~np.isin(cl_lab, bad[bad > 0])
        if not cl.any():
            return
        self.cls[cl] = OCC
        self.minor[cl] = True
        self.leg_cluster = cl

    # ---------- 레이캐스트 ----------
    def raycast(self, x, y, angles, rmax):
        """(P,) 위치들과 (A,) 각도 -> 처음 막히는 셀. 반환 배열 shape (P,A).
        typ: FREE=안 막힘, OCC=벽, UNK=미탐색, OUT=지오펜스 밖
        """
        x = np.atleast_1d(np.asarray(x, np.float32))
        y = np.atleast_1d(np.asarray(y, np.float32))
        step = self.res * 0.7
        rs = np.arange(1, int(rmax / step) + 1, dtype=np.float32) * step
        ca = np.cos(angles).astype(np.float32)
        sa = np.sin(angles).astype(np.float32)
        xs = x[:, None, None] + ca[None, :, None] * rs[None, None, :]
        ys = y[:, None, None] + sa[None, :, None] * rs[None, None, :]
        j = np.floor((xs - self.xmin) / self.res).astype(np.int32)
        i = np.floor((ys - self.ymin) / self.res).astype(np.int32)
        inb = (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)
        ic = np.clip(i, 0, self.H - 1)
        jc = np.clip(j, 0, self.W - 1)
        c = np.where(inb, self.cls[ic, jc], OUT)
        block = c != FREE
        first = block.argmax(axis=2)
        hit = block.any(axis=2)
        P, A = first.shape
        pi, ai = np.meshgrid(np.arange(P), np.arange(A), indexing='ij')
        typ = np.where(hit, c[pi, ai, first], FREE)
        return typ, rs[first], ic[pi, ai, first], jc[pi, ai, first]

    def _cos_inc(self, x, y, hi, hj):
        """벽 법선과 시선의 cos. 법선을 모르는 셀은 1(정면)로 본다."""
        cx, cy = self.c2w(hi, hj)
        vx, vy = x - cx, y - cy
        d = np.maximum(np.sqrt(vx * vx + vy * vy), 1e-6)
        n_x, n_y = self.nx[hi, hj], self.ny[hi, hj]
        cosv = (n_x * vx + n_y * vy) / d
        return np.where((n_x == 0) & (n_y == 0), 1.0, cosv)

    def _incidence_ok(self, x, y, hi, hj):
        return self._inc_ok(self._cos_inc(x, y, hi, hj), hi, hj)

    def _inc_ok(self, cosv, hi, hj):
        return cosv >= np.where(self.corner[hi, hj], self.cos_corner, self.cos_inc)

    def _eff_range(self, r, cosv):
        """비스듬히 보면 마커가 납작해져 덜 멀리서 읽힌다: 판독 거리 x sqrt(cos).
        그래서 '정면 기준 거리' = r / sqrt(cos)로 바꿔 r_near/r_far와 비교한다."""
        return r / np.power(np.maximum(cosv, 1e-3), self.inc_exp)

    # ---------- 커버리지 ----------
    def observe(self, x, y, yaw):
        """현재 카메라 시야로 본 벽 셀의 최소 관측 거리를 기록. 반환: 새로/더 가까이 본 셀 수."""
        self._robot_xy = (float(x), float(y))
        n = max(3, int(self.hfov / math.radians(0.5)))
        ang = yaw + np.linspace(-self.hfov / 2, self.hfov / 2, n)
        typ, r, hi, hj = self.raycast(x, y, ang, self.r_far)
        typ, r, hi, hj = typ[0], r[0], hi[0], hj[0]
        self._tick += 1
        cosv = self._cos_inc(x, y, hi, hj)
        ok = (typ == OCC) & self._inc_ok(cosv, hi, hj) & (r >= self.r_min)
        if not ok.any():
            return 0
        hi, hj = hi[ok], hj[ok]
        r = self._eff_range(r[ok], cosv[ok]).astype(np.float32)
        before = self.best_dist[hi, hj].copy()
        np.minimum.at(self.best_dist, (hi, hj), r)
        near = r <= self.r_near
        self._near_tick[hi[near], hj[near]] = self._tick
        n_new = int((self.best_dist[hi, hj] < before - 1e-3).sum())
        self._spread(x, y, hi, hj, r)
        return n_new

    def _spread(self, x, y, hi, hj, r):
        k = int(self.spread_cells)
        if k <= 0 or len(hi) == 0:
            return
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                if di == 0 and dj == 0:
                    continue
                ni = np.clip(hi + di, 0, self.H - 1)
                nj = np.clip(hj + dj, 0, self.W - 1)
                ok = (self.cls[ni, nj] == OCC) & ~self.minor[ni, nj] & ~self.corner[ni, nj] \
                    & (self._cos_inc(x, y, ni, nj) > 0.0)
                if not ok.any():
                    continue
                v = (r[ok] + self.res * math.hypot(di, dj)).astype(np.float32)
                np.minimum.at(self.best_dist, (ni[ok], nj[ok]), v)
                nr = v <= self.r_near
                self._near_tick[ni[ok][nr], nj[ok][nr]] = self._tick

    def _weights(self, typ, r, hi, hj, x, y, bonus=None):
        """광선별 카메라 이득. 가까이서(판독 거리 안에서) 보는 벽은 w_close만큼 더,
        최근 가까이서 본 벽에 이어지는 벽은 (1 + w_cont)배 (조각조각 남기지 않게)."""
        bd = self.best_dist[hi, hj]
        unseen = bd > self.r_far
        lvl1 = (~unseen) & (bd > self.r_near)
        cosv = self._cos_inc(x, y, hi, hj)
        re = self._eff_range(r, cosv)
        near = re <= self.r_near
        w = np.zeros(r.shape, np.float32)
        w[unseen & near] = 1.0 + self.w_close
        w[unseen & ~near] = 1.0 - self.w1
        w[lvl1 & near] = self.w1 + self.w_close
        if self.w_cont > 0 and self._cont_mask is not None:
            w = w * np.where(self._cont_mask[hi, hj] & (bd > self.r_near), 1.0 + self.w_cont, 1.0)
        # v9.2: 구석·상자 가산은 벽에서 standoff_lo 이상 떨어진 후보만 받음 (bonus: 후보별 True/False)
        #       -> 구석 안쪽으로 파고들지 않고 멀리서 대각선으로 보게
        bon = True if bonus is None else bonus
        if self.w_corner > 0:
            w = w * np.where(self.concave[hi, hj] & (bd > self.r_near) & bon, 1.0 + self.w_corner, 1.0)
        if self.w_obj > 0 and self._obj_mask is not None:
            w = w * np.where(self._obj_mask[hi, hj] & (bd > self.r_near) & bon, 1.0 + self.w_obj, 1.0)
        ok = (typ == OCC) & ~self.minor[hi, hj] & (re <= self.r_far) & self._inc_ok(cosv, hi, hj)
        return np.where(ok, w, 0.0)

    def _update_obj_mask(self, x, y):
        """로봇 obj_radius 안의 '반쯤 본 상자' 칸."""
        self._obj_mask = None
        if self.w_obj <= 0 or not self.obj_lab.any():
            return
        i0, j0 = self.w2c(x, y)
        R = int(self.obj_radius / self.res)
        a0, a1 = max(0, i0 - R), min(self.H, i0 + R + 1)
        b0, b1 = max(0, j0 - R), min(self.W, j0 + R + 1)
        lab = self.obj_lab[a0:a1, b0:b1]
        ids = np.unique(lab[lab > 0])
        if len(ids) == 0:
            return
        mask = np.zeros((self.H, self.W), bool)
        for k in ids:
            cells = self.obj_lab == k
            seen = self.best_dist[cells] <= self.r_near
            if seen.any() and not seen.all():
                mask |= cells
        if not mask.any():
            self._obj_mask = None
            return
        # 볼 수 있는 면만: 면 바깥(법선) 방향 0.6~1.2m 안에 로봇이 설 빈 자리가 있는 칸.
        # 벽에 붙은 면, 좁은 틈 쪽 면은 빼서 상자 주변을 맴돌지 않게 한다
        ci, cj = np.nonzero(mask & (self.best_dist > self.r_near))
        ok = np.zeros(len(ci), bool)
        for d in (0.6, 0.9, 1.2):
            pi = np.clip(np.round(ci + self.ny[ci, cj] * d / self.res).astype(int), 0, self.H - 1)
            pj = np.clip(np.round(cj + self.nx[ci, cj] * d / self.res).astype(int), 0, self.W - 1)
            ok |= (self.cls[pi, pj] == FREE) & (self.clear[pi, pj] >= self.cand_clearance_min)
        ok &= (self.nx[ci, cj] != 0) | (self.ny[ci, cj] != 0)
        mask = np.zeros((self.H, self.W), bool)
        mask[ci[ok], cj[ok]] = True
        self._obj_mask = mask if mask.any() else None

    def _update_cont_mask(self):
        """최근 cont_ticks 동안 가까이서 본 벽 셀에서 cont_radius 안 = 이어보기 영역."""
        if self.w_cont <= 0:
            self._cont_mask = None
            return
        recent = (self._tick - self._near_tick) < self.cont_ticks
        if not recent.any():
            self._cont_mask = None
            return
        k = 2 * int(round(self.cont_radius / self.res)) + 1
        self._cont_mask = cv2.dilate(recent.astype(np.uint8),
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

    def gain_at(self, x, y, yaw):
        n = max(3, int(self.hfov / self.ray_step))
        ang = yaw + np.linspace(-self.hfov / 2, self.hfov / 2, n)
        typ, r, hi, hj = self.raycast(x, y, ang, self.r_far)
        xa = np.full(r.shape, x, np.float32)
        ya = np.full(r.shape, y, np.float32)
        return float(self._weights(typ, r, hi, hj, xa, ya).sum())

    def glance(self, x, y, yaw, offsets_deg=(70, 90, 110)):
        """이동 중 옆을 돌아보면 얻는 '모서리 옆면' 이득. 반환 (돌아볼 절대 방향, 이득) 또는 None.
        가까이(r_near) 안 본 모서리 주변 벽만 센다."""
        if self.w_corner <= 0 or not self.concave.any():
            return None
        n = max(3, int(self.hfov / self.ray_step))
        best = None
        for off in offsets_deg:
            for sgn in (1, -1):
                a = yaw + sgn * math.radians(off)
                ang = a + np.linspace(-self.hfov / 2, self.hfov / 2, n)
                typ, r, hi, hj = self.raycast(x, y, ang, self.r_near)
                xa = np.full(r.shape, x, np.float32)
                ya = np.full(r.shape, y, np.float32)
                cosv = self._cos_inc(xa, ya, hi, hj)
                re = self._eff_range(r, cosv)
                ok = (typ == OCC) & self.concave[hi, hj] & (self.best_dist[hi, hj] > self.r_near) \
                    & (re <= self.r_near) & self._inc_ok(cosv, hi, hj)
                g = float(ok.sum())
                if best is None or g > best[1]:
                    best = ((a + math.pi) % (2 * math.pi) - math.pi, g)
        return best

    def stats(self):
        wall = (self.cls == OCC) & ~self.minor & (cv2.dilate((self.cls == FREE).astype(np.uint8),
                                               np.ones((3, 3), np.uint8)) > 0)
        n = int(wall.sum())
        if n == 0:
            return {'wall': 0, 'far': 0.0, 'near': 0.0}
        bd = self.best_dist[wall]
        return {'wall': n, 'far': float((bd <= self.r_far).mean()),
                'near': float((bd <= self.r_near).mean())}

    # ---------- 경로 거리 ----------
    def distance_field(self, x, y, min_clear=None):
        """(x,y)에서 각 셀까지의 대략적인 주행 거리[m]. 못 가는 곳은 inf.

        로봇이 장애물에 바짝 붙어 있으면 주변만 갈 수 있는 섬처럼 계산될 수 있어서,
        도달 가능한 영역이 너무 작으면 여유 거리를 줄여 한 번 더 계산한다.
        """
        if min_clear is None:
            d = self._distance_field(x, y, self.robot_radius)
            if np.isfinite(d).sum() < 400:
                d2 = self._distance_field(x, y, self.robot_radius * 0.5)
                if np.isfinite(d2).sum() > np.isfinite(d).sum():
                    return d2
            return d
        return self._distance_field(x, y, min_clear)

    def _distance_field(self, x, y, min_clear):
        trav = (self.clear >= min_clear).astype(np.uint8)
        dist = np.full((self.H, self.W), np.inf, np.float32)
        i0, j0 = self.w2c(x, y)
        if not self.inside(i0, j0):
            return dist
        if not trav[i0, j0]:   # 로봇 주변이 좁으면 가장 가까운 주행 가능 셀로
            k = int(0.6 / self.res)
            a, b = max(0, i0 - k), max(0, j0 - k)
            win = trav[a:i0 + k + 1, b:j0 + k + 1]
            ii, jj = np.nonzero(win)
            if len(ii) == 0:
                return dist
            m = np.argmin((ii + a - i0) ** 2 + (jj + b - j0) ** 2)
            i0, j0 = int(ii[m] + a), int(jj[m] + b)
        ii, jj = np.nonzero(trav)
        if len(ii) == 0:
            return dist
        a0, a1 = min(ii.min(), i0), max(ii.max(), i0) + 1
        b0, b1 = min(jj.min(), j0), max(jj.max(), j0) + 1
        t = trav[a0:a1, b0:b1]
        front = np.zeros_like(t)
        front[i0 - a0, j0 - b0] = 1
        visited = front.copy()
        d = np.full(t.shape, np.inf, np.float32)
        d[i0 - a0, j0 - b0] = 0.0
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        square = np.ones((3, 3), np.uint8)
        k = 0
        while True:
            k += 1
            nxt = cv2.dilate(front, cross if k % 2 else square) & t & (1 - visited)
            if not nxt.any():
                break
            d[nxt > 0] = k * self.res * 1.1
            visited |= nxt
            front = nxt
        dist[a0:a1, b0:b1] = d
        return dist

    # ---------- NBV ----------
    def plan(self, x, y, yaw, blacklist=(), black_radius=0.4, allow_turn=True):
        """다음 관측 지점. 반환: dict(x,y,yaw,gain,dist,score[,turn][,frontier]) 또는 None.

        1) 여유 cand_clearance로 NBV 계산, 후보가 없으면 cand_clearance_min으로 다시
        2) 제자리에서 돌아보는 것이 더 나으면 turn=True (이동 없이 회전만)
        3) 그래도 없으면 가장 가까운 미탐색 경계(frontier=True)
        """
        if not self.has_map:
            return None
        dist = self.distance_field(x, y)
        self._update_cont_mask()
        self._update_obj_mask(x, y)
        best = None
        for clr in (self.cand_clearance, self.cand_clearance_min):
            best = self._plan_nbv(x, y, yaw, dist, blacklist, black_radius, clr)
            if best is not None:
                break
        if allow_turn:
            turn = self._turn_option(x, y, yaw)
            if turn is not None and (best is None or turn['score'] >= best['score']):
                return turn
        if best is None:
            best = self._frontier_goal(x, y, dist, blacklist, black_radius)
        return best

    def _window_gain(self, px, py, ang, w):
        """광선 점수 w (P,A)에서 시야각 창의 최대 합과 그 창의 가운데 방향."""
        A = len(ang)
        win = max(1, int(round(self.hfov / (2 * math.pi) * A)))
        cs = np.cumsum(np.concatenate([w, w[:, :win]], axis=1), axis=1)
        cs = np.concatenate([np.zeros((len(px), 1), np.float32), cs], axis=1)
        wsum = cs[:, win:win + A] - cs[:, :A]          # 시작 각도별 창 합
        a0 = wsum.argmax(axis=1)
        cam = wsum[np.arange(len(px)), a0]
        return cam, ang[a0] + self.hfov / 2

    def _plan_nbv(self, x, y, yaw, dist, blacklist, black_radius, clearance):
        k = max(1, int(round(self.cand_spacing / self.res)))
        ci, cj = np.meshgrid(np.arange(k // 2, self.H, k), np.arange(k // 2, self.W, k),
                             indexing='ij')
        ci, cj = ci.ravel(), cj.ravel()
        d_all = dist[ci, cj]
        ok = ((self.clear_major[ci, cj] >= clearance)
              & (self.clear[ci, cj] >= max(self.cand_clearance_min,
                                          min(clearance, self.minor_clearance)))
              & np.isfinite(d_all) & (d_all >= self.min_goal_dist))
        ci, cj = ci[ok], cj[ok]
        if len(ci) == 0:
            return None
        cx, cy = self.c2w(ci, cj)
        for bx, by in blacklist:
            keep = (cx - bx) ** 2 + (cy - by) ** 2 > black_radius ** 2
            ci, cj, cx, cy = ci[keep], cj[keep], cx[keep], cy[keep]
        if len(ci) == 0:
            return None
        if len(ci) > self.max_cands:
            sel = self.rng.choice(len(ci), self.max_cands, replace=False)
            ci, cj, cx, cy = ci[sel], cj[sel], cx[sel], cy[sel]

        A = int(round(2 * math.pi / self.ray_step))
        ang = np.arange(A) * (2 * math.pi / A)
        rmax = max(self.r_far, self.r_frontier)
        best = None
        for s in range(0, len(ci), 64):
            px, py = cx[s:s + 64].astype(np.float32), cy[s:s + 64].astype(np.float32)
            typ, r, hi, hj = self.raycast(px, py, ang, rmax)
            clr = self.clear_major[ci[s:s + 64], cj[s:s + 64]]
            bonus = (clr >= self.standoff_lo)[:, None] if self.w_standoff > 0 else None
            w = self._weights(typ, r, hi, hj, px[:, None], py[:, None], bonus=bonus)
            nf = ((typ == UNK) & (r <= self.r_frontier)).sum(axis=1)
            cam, cyaw = self._window_gain(px, py, ang, w)
            gain = cam + self.wf * nf
            d = dist[ci[s:s + 64], cj[s:s + 64]]
            if self.time_score:
                dirc = np.arctan2(py - y, px - x)
                vyaw = np.where(cam > 0, cyaw, dirc)
                rot = np.abs(_wrap(dirc - yaw)) + np.abs(_wrap(vyaw - dirc))
                score = gain / (self.t_goal + d / self.v_eff + rot / self.w_eff)
            else:
                score = gain * np.exp(-self.lam * d)
                if self.w_heading > 0:                  # 지금 가는 방향 쪽을 우대
                    dirc = np.arctan2(py - y, px - x)
                    score = score * (1.0 + self.w_heading * np.cos(dirc - yaw))
            if self.w_standoff > 0:
                span = max(self.standoff_hi - self.standoff_lo, 1e-6)
                score = score * (1.0 + self.w_standoff * np.clip(
                    (np.minimum(clr, self.standoff_hi) - self.standoff_lo) / span, 0.0, 1.0))
                # v9.2: standoff_lo보다 벽에 가까우면 감점 (0.3m -> 약 0.55배, 최소 0.3배)
                score = score * np.clip(clr / max(self.standoff_lo, 1e-6), 0.3, 1.0)
            score[gain < self.min_gain] = -1.0
            m = int(score.argmax())
            if score[m] > 0 and (best is None or score[m] > best['score']):
                if cam[m] > 0:
                    gyaw = float(cyaw[m])
                else:           # frontier만 있는 곳: 가는 방향 그대로
                    gyaw = math.atan2(py[m] - y, px[m] - x)
                best = {'x': float(px[m]), 'y': float(py[m]),
                        'yaw': (gyaw + math.pi) % (2 * math.pi) - math.pi,
                        'gain': float(gain[m]), 'cam_gain': float(cam[m]),
                        'dist': float(d[m]), 'score': float(score[m])}
        return best

    def _turn_option(self, x, y, yaw, min_turn=0.35):
        """제자리에서 다른 방향을 보는 것의 이득. 가까운 목표로 조금 이동하는 대신 쓴다."""
        A = int(round(2 * math.pi / self.ray_step))
        ang = np.arange(A) * (2 * math.pi / A)
        px = np.array([x], np.float32)
        py = np.array([y], np.float32)
        typ, r, hi, hj = self.raycast(px, py, ang, self.r_far)
        w = self._weights(typ, r, hi, hj, px[:, None], py[:, None])
        cam, cyaw = self._window_gain(px, py, ang, w)
        cam, gyaw = float(cam[0]), float(cyaw[0])
        gyaw = (gyaw + math.pi) % (2 * math.pi) - math.pi
        dyaw = (gyaw - yaw + math.pi) % (2 * math.pi) - math.pi
        if cam < self.min_gain or abs(dyaw) < min_turn:
            return None
        score = cam / (self.t_goal + abs(dyaw) / self.w_eff) if self.time_score else cam
        return {'x': float(x), 'y': float(y), 'yaw': gyaw, 'gain': cam, 'cam_gain': cam,
                'dist': 0.0, 'score': score, 'turn': True}

    def _frontier_goal(self, x, y, dist, blacklist=(), black_radius=0.4, min_cells=3):
        """가장 가까운(주행 거리) 미탐색 경계 셀. NBV 후보가 전혀 없을 때의 대안."""
        unk = (self.cls == UNK).astype(np.uint8)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        raw = (self.cls == FREE) & (cv2.dilate(unk, cross) > 0)
        if not raw.any():
            return None
        n, lab, st, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
        big = st[:, cv2.CC_STAT_AREA] >= min_cells
        big[0] = False
        front = big[lab] & raw & (self.clear >= self.cand_clearance_min) \
            & np.isfinite(dist) & (dist >= self.min_goal_dist)
        ii, jj = np.nonzero(front)
        if len(ii) == 0:
            return None
        fx, fy = self.c2w(ii, jj)
        keep = np.ones(len(ii), bool)
        for bx, by in blacklist:
            keep &= (fx - bx) ** 2 + (fy - by) ** 2 > black_radius ** 2
        if not keep.any():
            return None
        ii, jj, fx, fy = ii[keep], jj[keep], fx[keep], fy[keep]
        m = int(np.argmin(dist[ii, jj]))
        gx, gy = float(fx[m]), float(fy[m])
        return {'x': gx, 'y': gy, 'yaw': math.atan2(gy - y, gx - x), 'gain': 0.0,
                'cam_gain': 0.0, 'dist': float(dist[ii[m], jj[m]]), 'score': 0.0,
                'frontier': True}

    def tighten(self, factor=0.75):
        """더 볼 곳이 없을 때: '가까이 봄' 기준 거리를 줄여 작은 마커용 재탐색. 더 못 줄이면 False."""
        if self.r_near <= self.r_near_min + 1e-6:
            return False
        self.r_near = max(self.r_near_min, self.r_near * factor)
        return True

    def reset_coverage(self):
        self.best_dist[:] = np.inf
        self._bd_mem[:] = np.inf

    # ---------- 접근 지점 ----------
    def standoff(self, target_xy, normal, from_xy, dists=(1.0, 0.8, 1.2, 0.6, 1.5),
                 dist_field=None, skip=0):
        """마커(후보) 정면의 접근 지점. skip: 앞에서부터 건너뛸 유효 후보 수."""
        tx, ty = target_xy
        if normal is None:
            v = np.array([from_xy[0] - tx, from_xy[1] - ty], float)
            n = np.linalg.norm(v)
            if n < 1e-6:
                return None
            normal = v / n
        base = math.atan2(normal[1], normal[0])
        found = 0
        for da in (0.0, 0.35, -0.35, 0.7, -0.7):
            for d in dists:
                a = base + da
                x, y = tx + d * math.cos(a), ty + d * math.sin(a)
                i, j = self.w2c(x, y)
                if not self.inside(i, j) or self.clear[i, j] < self.cand_clearance * 0.8:
                    continue
                if dist_field is not None and not np.isfinite(dist_field[i, j]):
                    continue
                back = a + math.pi
                typ, r, _, _ = self.raycast(x, y, np.array([back]), d + 0.5)
                if typ[0, 0] != FREE and r[0, 0] < d - 0.25:
                    continue                                   # 중간에 가려짐
                if found >= skip:
                    return {'x': x, 'y': y, 'yaw': back if back <= math.pi
                            else back - 2 * math.pi}
                found += 1
        return None
