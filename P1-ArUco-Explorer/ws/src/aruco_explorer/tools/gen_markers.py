#!/usr/bin/env python3
"""인쇄용 ArUco(Original) 마커 PNG 생성. 인식 거리 실측용.

  python3 tools/gen_markers.py 7 23 42          # ID 7, 23, 42 -> marker_7.png ...
인쇄할 때 한 변 길이(검은 테두리 포함)를 5/10/15/20cm 등으로 맞춰 출력.
"""
import sys

import cv2
import numpy as np

a = cv2.aruco
d = (a.getPredefinedDictionary(a.DICT_ARUCO_ORIGINAL) if hasattr(a, 'getPredefinedDictionary')
     else a.Dictionary_get(a.DICT_ARUCO_ORIGINAL))
for s in sys.argv[1:] or ['7']:
    i = int(s)
    img = (a.generateImageMarker(d, i, 700) if hasattr(a, 'generateImageMarker')
           else a.drawMarker(d, i, 700))
    out = np.full((900, 900), 255, np.uint8)       # 흰 여백 포함
    out[100:800, 100:800] = img
    cv2.imwrite(f'marker_{i}.png', out)
    print(f'marker_{i}.png')
