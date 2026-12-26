#!/usr/bin/env python3
"""사진/영상 파일로 검출기만 시험 (ROS 불필요).

  python3 tools/detect_file.py 사진.jpg [...]
  python3 tools/detect_file.py 영상.mp4
결과 그림은 *_det.png로 저장.
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from aruco_explorer.core.detect import ArucoDetector   # noqa: E402

det = ArucoDetector()


def run(img, name=None):
    t = time.time()
    markers, suspects = det.detect(img)
    ms = (time.time() - t) * 1000
    print(f'{name or "frame"}: {img.shape[1]}x{img.shape[0]} {ms:.0f}ms  '
          f'마커 {[(m["id"], round(m["side_px"])) for m in markers]}  후보 {len(suspects)}')
    if name:
        vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for m in markers:
            cv2.polylines(vis, [m['corners'].astype(np.int32)], True, (0, 255, 0), 2)
        for s in suspects:
            cv2.polylines(vis, [s['corners'].astype(np.int32)], True, (0, 200, 255), 2)
        cv2.imwrite(os.path.splitext(name)[0] + '_det.png', vis)


for path in sys.argv[1:]:
    img = cv2.imread(path)
    if img is not None:
        run(img, path)
        continue
    cap = cv2.VideoCapture(path)
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if k % 5 == 0:
            run(frame)
        k += 1
