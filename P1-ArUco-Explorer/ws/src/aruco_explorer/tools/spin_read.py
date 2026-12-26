#!/usr/bin/env python3
"""회전 속도별 판독률 측정 (실제 로봇·가제보 공용).

마커를 로봇에서 1~1.5m 앞 벽에 붙이고, 로봇을 제자리에서 각 회전 속도로 몇 바퀴씩 돌린다.
한 바퀴에 마커가 시야를 한 번 지나가므로, "그 바퀴에서 한 프레임이라도 ID가 읽혔나"로
회전 속도별 판독률을 낸다. (Nav2·탐색 노드는 끈 상태에서 실행. 주변 1m를 비워 둘 것)

  source ~/ArUco_Explorer_handong/env.sh
  python3 -u ~/ArUco_Explorer_handong/ws/src/aruco_explorer/tools/spin_read.py \\
      /oakd/rgb/preview/image_raw --expect 7 --omega 0.5 0.8 1.2 1.6 1.9 --revs 3

출력(속도별): 판독된 바퀴/전체 바퀴, 바퀴당 읽힌 프레임 수(여유), 카메라 fps.
Ctrl+C면 즉시 정지 명령을 보낸다.
"""
import argparse
import math
import os
import sys
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from aruco_explorer.core.detect import ArucoDetector     # noqa: E402
from aruco_explorer.detector_node import decode_image    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('topic')
ap.add_argument('--expect', type=int, nargs='+', required=True, help='붙여 둔 마커 ID')
ap.add_argument('--omega', type=float, nargs='+', default=[0.5, 0.8, 1.2, 1.6])
ap.add_argument('--revs', type=int, default=3, help='속도마다 잴 바퀴 수')
ap.add_argument('--ecr', type=float, default=0.3)
ap.add_argument('--cmd', default='/cmd_vel')
ap.add_argument('--log', default=None)
a = ap.parse_args()


class SpinRead(Node):
    def __init__(self):
        super().__init__('spin_read')
        comp = a.topic.endswith('compressed')
        self.create_subscription(CompressedImage if comp else Image, a.topic, self.on_img,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.det = ArucoDetector(error_correction_rate=a.ecr)
        self.yaw = None
        self.turned = 0.0          # 누적 회전각 [rad]
        self.rec = None            # 측정 중이면 dict
        self.stamped = None
        self.pub = None

    def make_pub(self):
        for name, types in self.get_topic_names_and_types():
            if name == a.cmd:
                self.stamped = any('TwistStamped' in t for t in types)
        if self.stamped is None:
            self.stamped = False
        self.pub = self.create_publisher(TwistStamped if self.stamped else Twist, a.cmd, 10)
        self.get_logger().info(f"{a.cmd} 형식: {'TwistStamped' if self.stamped else 'Twist'}")

    def send(self, w):
        if self.stamped:
            m = TwistStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.twist.angular.z = float(w)
        else:
            m = Twist()
            m.angular.z = float(w)
        self.pub.publish(m)

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        y = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.yaw is not None:
            d = (y - self.yaw + math.pi) % (2 * math.pi) - math.pi
            self.turned += abs(d)
        self.yaw = y

    def on_img(self, msg):
        r = self.rec
        if r is None:
            return
        r['frames'] += 1
        img = decode_image(msg)
        if img is None:
            return
        markers, _ = self.det.detect(img)
        ids = {m['id'] for m in markers}
        rev = int((self.turned - r['t0']) / (2 * math.pi))
        if ids & set(a.expect):
            r['hits'].setdefault(rev, 0)
            r['hits'][rev] += 1
        if ids - set(a.expect):
            r['false'] += 1


def main():
    rclpy.init()
    n = SpinRead()
    t_end = time.time() + 5
    while (n.yaw is None) and time.time() < t_end:
        rclpy.spin_once(n, timeout_sec=0.1)
    if n.yaw is None:
        print('/odom이 안 들어옴')
        return
    n.make_pub()
    rows = []
    try:
        for w in a.omega:
            # 반 바퀴는 가속 구간으로 버리고, 그다음 revs 바퀴를 잰다
            start = n.turned
            while n.turned - start < math.pi:
                n.send(w)
                rclpy.spin_once(n, timeout_sec=0.05)
            n.rec = {'t0': n.turned, 'frames': 0, 'hits': {}, 'false': 0, 'ts': time.time()}
            limit = time.time() + a.revs * 2 * math.pi / max(w, 0.1) * 2 + 10
            while n.turned - n.rec['t0'] < a.revs * 2 * math.pi and time.time() < limit:
                n.send(w)
                rclpy.spin_once(n, timeout_sec=0.02)
            r, n.rec = n.rec, None
            dt = time.time() - r['ts']
            ok = sum(1 for k in range(a.revs) if r['hits'].get(k, 0) > 0)
            per = sum(r['hits'].get(k, 0) for k in range(a.revs)) / a.revs
            row = (w, ok, a.revs, per, r['frames'] / max(dt, 1e-3), r['false'])
            rows.append(row)
            print(f"회전 {w:.1f} rad/s: 판독 {ok}/{a.revs}바퀴, 바퀴당 읽힌 프레임 {per:.1f}, "
                  f"카메라 {row[4]:.1f} fps" + (f", 오검출 {r['false']}" if r['false'] else ''))
            t = time.time() + 2
            while time.time() < t:
                n.send(0.0)
                rclpy.spin_once(n, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(10):
            n.send(0.0)
            time.sleep(0.02)
    if a.log and rows:
        with open(os.path.expanduser(a.log), 'w') as f:
            f.write('omega,ok_revs,revs,frames_per_pass,fps,false\n')
            for r in rows:
                f.write(','.join(str(round(v, 3)) for v in r) + '\n')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
