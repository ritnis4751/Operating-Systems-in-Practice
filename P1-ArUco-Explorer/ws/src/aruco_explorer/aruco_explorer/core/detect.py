"""ArUco 다중 패스 검출 + 후보(suspect) 검출. OpenCV 4.6(구 API)과 4.7+(신 API) 모두 지원."""
import cv2
import numpy as np


def _side_px(c):
    c = np.asarray(c, float).reshape(4, 2)
    return float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))


def is_upright(c, vert_tol_deg=15.0, horiz_tol_deg=35.0):
    """바닥과 수평으로 세워진 사각형인지 (12/11 사용자: 마커는 똑바로 세워 붙임).
    카메라가 수평이면 세로 모서리는 영상에서도 세로로 보이고(원근과 무관),
    가로 모서리는 원근 때문에 조금 기울 수 있다. 마주 보는 두 쌍 중
    한 쌍은 세로(±vert_tol), 다른 쌍은 가로(±horiz_tol)여야 통과."""
    c = np.asarray(c, float).reshape(4, 2)
    e = np.roll(c, -1, axis=0) - c
    ang = np.degrees(np.arctan2(np.abs(e[:, 1]), np.abs(e[:, 0])))   # 0=가로, 90=세로
    for v, h in ((0, 1), (1, 0)):
        if (ang[v] >= 90 - vert_tol_deg and ang[v + 2] >= 90 - vert_tol_deg
                and ang[h] <= horiz_tol_deg and ang[h + 2] <= horiz_tol_deg):
            return True
    return False


class ArucoDetector:
    def __init__(self, dict_name='DICT_ARUCO_ORIGINAL', upscale=2.0,
                 upscale_max_width=2600, use_clahe=True,
                 min_perimeter_rate=0.01, thresh_win_max=53,
                 suspect_enable=True, suspect_min_px=8.0,
                 suspect_min_contrast=40.0, suspect_border_dark=0.85,
                 marker_cells=7, error_correction_rate=0.3,
                 upright_only=False, upright_vert_tol=15.0, upright_horiz_tol=35.0,
                 suspect_min_white=4):
        a = cv2.aruco
        dict_id = getattr(a, dict_name)
        self.dictionary = (a.getPredefinedDictionary(dict_id)
                           if hasattr(a, 'getPredefinedDictionary')
                           else a.Dictionary_get(dict_id))
        self.params = (a.DetectorParameters() if hasattr(a, 'ArucoDetector')
                       else a.DetectorParameters_create())
        self.params.adaptiveThreshWinSizeMin = 3
        self.params.adaptiveThreshWinSizeMax = int(thresh_win_max)
        self.params.adaptiveThreshWinSizeStep = 10
        self.params.minMarkerPerimeterRate = float(min_perimeter_rate)
        self.params.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX
        # 기본 0.6은 문틀·모니터 테두리를 ID 0/1023으로 고쳐 읽는다 (11/16 실측). 낮출수록 엄격
        self.params.errorCorrectionRate = float(error_correction_rate)
        self._new_api = hasattr(a, 'ArucoDetector')
        self._det = (a.ArucoDetector(self.dictionary, self.params)
                     if self._new_api else None)
        self.upscale = float(upscale)
        self.upscale_max_width = int(upscale_max_width)
        self.clahe = (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                      if use_clahe else None)
        self.suspect_enable = suspect_enable
        self.suspect_min_px = suspect_min_px
        self.suspect_min_contrast = suspect_min_contrast
        self.suspect_border_dark = suspect_border_dark
        self.upright_only = bool(upright_only)
        self.suspect_min_white = int(suspect_min_white)
        self.upright_tol = (float(upright_vert_tol), float(upright_horiz_tol))
        self.cells = int(marker_cells)   # 5x5 비트 + 테두리 = 7

    def _raw(self, gray):
        if self._new_api:
            corners, ids, rej = self._det.detectMarkers(gray)
        else:
            corners, ids, rej = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.params)
        ids = [] if ids is None else [int(i) for i in np.asarray(ids).flatten()]
        corners = [np.asarray(c, float).reshape(4, 2) for c in corners]
        rej = [np.asarray(c, float).reshape(4, 2) for c in (rej or [])]
        return corners, ids, rej

    def quad_score(self, gray, corners):
        """사각형이 ArUco처럼 생겼는지 점수(0~1). 테두리는 어둡고 안쪽은 흑백이 섞여야 함."""
        n, cp = self.cells, 6
        size = n * cp
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
        M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
        warp = cv2.warpPerspective(gray, M, (size, size), flags=cv2.INTER_LINEAR)
        cells = warp.reshape(n, cp, n, cp)[:, 1:-1, :, 1:-1].mean(axis=(1, 3))
        lo, hi = float(cells.min()), float(cells.max())
        contrast = hi - lo
        if contrast < self.suspect_min_contrast:
            return 0.0
        dark = cells < (lo + hi) / 2.0
        border = np.ones((n, n), bool)
        border[1:-1, 1:-1] = False
        border_dark = float(dark[border].mean())
        inner_bright = int((~dark[~border]).sum())
        if border_dark < self.suspect_border_dark:
            return 0.0
        if inner_bright < 2 or inner_bright > (n - 2) ** 2 - 2:
            return 0.0
        # 12/11: ARUCO_ORIGINAL 1024개는 모두 안쪽 흰 칸 >= 5, 안쪽 바깥줄에도 흰 칸이 있음.
        # 검은 판의 흰 나사처럼 가운데만 밝은 것은 마커가 아님 (흐림 감안해 4칸부터 인정)
        inner = ~dark[1:-1, 1:-1]
        ring = inner.copy()
        ring[1:-1, 1:-1] = False
        if inner.sum() < self.suspect_min_white or not ring.any():
            return 0.0
        return border_dark * min(1.0, contrast / 128.0)

    def detect(self, img):
        """반환: (markers, suspects)
        markers: [{'id', 'corners'(4x2), 'side_px'}]
        suspects: [{'corners', 'side_px', 'score'}]  (ID를 못 읽은 마커 후보)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        passes = [(gray, 1.0)]
        if self.clahe is not None:
            passes.append((self.clahe.apply(gray), 1.0))
        if self.upscale > 1.0 and gray.shape[1] * self.upscale <= self.upscale_max_width:
            up = cv2.resize(gray, None, fx=self.upscale, fy=self.upscale,
                            interpolation=cv2.INTER_CUBIC)
            passes.append((up, self.upscale))

        best = {}
        rejected = []
        for im, s in passes:
            corners, ids, rej = self._raw(im)
            for c, i in zip(corners, ids):
                c = c / s
                side = _side_px(c)
                if i not in best or side > best[i]['side_px']:
                    best[i] = {'id': i, 'corners': c, 'side_px': side}
            rejected.extend(r / s for r in rej)
        markers = list(best.values())
        if self.upright_only:
            markers = [m for m in markers if is_upright(m['corners'], *self.upright_tol)]

        suspects = []
        if self.suspect_enable:
            centers = [(m['corners'].mean(axis=0), m['side_px']) for m in markers]
            for r in rejected:
                side = _side_px(r)
                if side < self.suspect_min_px:
                    continue
                if self.upright_only and not is_upright(r, *self.upright_tol):
                    continue
                lens = np.linalg.norm(r - np.roll(r, -1, axis=0), axis=1)
                if lens.min() <= 0 or lens.max() / lens.min() > 3.0:
                    continue
                ctr = r.mean(axis=0)
                if any(np.linalg.norm(ctr - c) < s for c, s in centers):
                    continue
                score = self.quad_score(gray, r)
                if score <= 0.0:
                    continue
                suspects.append({'corners': r, 'side_px': side, 'score': score})
            suspects.sort(key=lambda d: -d['score'])
            kept = []
            for sp in suspects:
                c = sp['corners'].mean(axis=0)
                if all(np.linalg.norm(c - k['corners'].mean(axis=0)) > 0.5 * k['side_px']
                       for k in kept):
                    kept.append(sp)
            suspects = kept
        return markers, suspects
