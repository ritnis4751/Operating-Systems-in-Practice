#!/usr/bin/env python3
"""합성 영상으로 '판독 가능 거리'를 잰다 (ROS 불필요).

핀홀 카메라(가로 W px, 시야각 hfov)로 한 변 s[m] 마커를 거리 d, 입사각 a에서 찍은 영상을 만들고
현재 검출기로 ID 판독률과 '후보(사각형만 보임)' 검출률을 잰다. 흐림·잡음 포함.
  python3 tools/read_model.py
"""
import math
import os
import sys

import cv2
cv2.setNumThreads(1)   # 가제보와 같이 돌 때 CPU를 뺏지 않게
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from aruco_explorer.core.detect import ArucoDetector   # noqa: E402

a_ = cv2.aruco
D = (a_.getPredefinedDictionary(a_.DICT_ARUCO_ORIGINAL) if hasattr(a_, 'getPredefinedDictionary')
     else a_.Dictionary_get(a_.DICT_ARUCO_ORIGINAL))


def render(mid, W, H, hfov, s, d, inc_deg, rng, blur=0.8, noise=4.0):
    f = W / (2 * math.tan(hfov / 2))
    m = (a_.generateImageMarker(D, mid, 280) if hasattr(a_, 'generateImageMarker')
         else a_.drawMarker(D, mid, 280))
    src = np.full((360, 360), 255, np.uint8)
    src[40:-40, 40:-40] = m
    S = s * 360 / 280                       # 흰 여백 포함 크기
    inc = math.radians(inc_deg)
    pts = []
    for u, v in ((-S / 2, S / 2), (S / 2, S / 2), (S / 2, -S / 2), (-S / 2, -S / 2)):
        X = u * math.cos(inc)
        Z = d + u * math.sin(inc)
        Y = -v + 0.0
        pts.append((W / 2 + f * X / Z, H / 2 + f * Y / Z))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]),
                                    np.float32(pts))
    img = np.full((H, W), 150, np.uint8)
    warped = cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(src, 255), M, (W, H))
    img[mask > 127] = (warped[mask > 127] * 0.75 + 30).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    side = f * s / d
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), side


def max_range(det, W, H, hfov, s, inc, ids, rng, step=0.1, need=0.5):
    """판독률 need 이상인 가장 먼 거리, 그때 px, 후보 검출 가능 최대 거리."""
    best_read, best_px, best_sus = 0.0, 0.0, 0.0
    for d in np.arange(0.4, 12.0, step):
        ok = sus = 0
        side = 0
        for mid in ids:
            img, side = render(mid, W, H, hfov, s, d, inc, rng)
            mk, sp = det.detect(img)
            ok += any(m['id'] == mid for m in mk)
            sus += bool(sp) or any(m['id'] == mid for m in mk)
        if ok / len(ids) >= need:
            best_read, best_px = d, side
        if sus / len(ids) >= need:
            best_sus = d
        if side < 5:
            break
    return best_read, best_px, best_sus


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    ids = [7, 23, 100, 250, 333, 512, 777, 901]
    cams = [('가제보 320x240', 320, 240, 1.25), ('TB4 preview 250x250', 250, 250, math.radians(69)),
            ('640x480', 640, 480, math.radians(69)), ('1280x720', 1280, 720, math.radians(69))]
    for ecr in (0.6, 0.3):
        det = ArucoDetector(error_correction_rate=ecr)
        print(f'\n=== errorCorrectionRate {ecr} ===')
        for name, W, H, hf in cams:
            row = []
            for s in (0.10, 0.15, 0.20):
                for inc in (0, 45):
                    r, px, su = max_range(det, W, H, hf, s, inc, ids, rng)
                    row.append(f'{s*100:.0f}cm/{inc}° 판독 {r:.1f}m({px:.0f}px, x{r/s:.0f}) 후보 {su:.1f}m')
            print(f'{name}:')
            for x in row:
                print('   ' + x)
