#!/usr/bin/env python3
"""현장 측정용: 카메라 토픽을 받아 2초마다 판독률과 마커 크기[px]를 출력한다.

마커를 거리 1, 1.5, 2, 3, 4, 5m(정면·45°)에 놓고 각 위치에서 10초씩 본다.
  source ~/ArUco_Explorer_handong/env.sh
  python3 ~/ArUco_Explorer_handong/ws/src/aruco_explorer/tools/read_range.py /oakd/rgb/preview/image_raw
  python3 .../read_range.py /oakd/rgb/image_raw/compressed          # compressed는 이름으로 자동 판단
  python3 .../read_range.py <토픽> --ecr 0.3 --log ~/ArUco_Explorer_handong/out/read_range.csv
출력: 판독률 = 해당 ID가 읽힌 프레임 / 받은 프레임. 오검출(기대 ID가 아닌 ID)도 표시.
"""
import argparse
import collections
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from aruco_explorer.core.detect import ArucoDetector     # noqa: E402
from aruco_explorer.detector_node import decode_image    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('topic')
ap.add_argument('--ecr', type=float, default=0.3, help='errorCorrectionRate')
ap.add_argument('--expect', type=int, nargs='*', default=None, help='붙여 둔 마커 ID (오검출 구분용)')
ap.add_argument('--period', type=float, default=2.0)
ap.add_argument('--log', default=None, help='CSV로도 저장')
a = ap.parse_args()


class ReadRange(Node):
    def __init__(self):
        super().__init__('read_range')
        comp = a.topic.endswith('compressed')
        self.create_subscription(CompressedImage if comp else Image, a.topic,
                                 lambda m: self.on_img(m, comp), qos_profile_sensor_data)
        self.det = ArucoDetector(error_correction_rate=a.ecr, suspect_enable=False)
        self.frames = 0
        self.hits = collections.Counter()
        self.px = collections.defaultdict(list)
        self.ms = []
        self.size = None
        self.t0 = time.monotonic()
        self.create_timer(a.period, self.report)
        self.f = open(os.path.expanduser(a.log), 'a') if a.log else None
        print(f'구독: {a.topic}  ECR {a.ecr}  (Ctrl+C로 종료)')

    def on_img(self, msg, comp):
        img = (cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
               if comp else decode_image(msg))
        if img is None:
            return
        self.size = img.shape[1::-1]
        t = time.monotonic()
        markers, _ = self.det.detect(img)
        self.ms.append((time.monotonic() - t) * 1000)
        self.frames += 1
        for m in markers:
            self.hits[m['id']] += 1
            self.px[m['id']].append(m['side_px'])

    def report(self):
        dt = time.monotonic() - self.t0
        if self.frames == 0:
            print(f'[{dt:5.1f}s] 영상 없음 (토픽 이름·QoS 확인)')
            return
        parts = []
        for i, n in self.hits.most_common():
            bad = a.expect is not None and i not in a.expect
            parts.append(f"ID {i}{' (오검출!)' if bad else ''}: {n / self.frames:4.0%} "
                         f"{np.median(self.px[i]):.0f}px")
        line = (f'[{dt:5.1f}s] {self.size[0]}x{self.size[1]} {self.frames / a.period:4.1f}fps '
                f'검출 {np.mean(self.ms):.0f}ms | ' + (', '.join(parts) or '읽힌 ID 없음'))
        print(line, flush=True)
        if self.f:
            for i, n in self.hits.items():
                self.f.write(f'{time.time():.1f},{self.size[0]},{i},{n / self.frames:.3f},'
                             f'{np.median(self.px[i]):.1f}\n')
            self.f.flush()
        self.frames, self.ms = 0, []
        self.hits.clear()
        self.px.clear()


def main():
    rclpy.init()
    n = ReadRange()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
