"""ArUco 검출 노드: 영상 + LiDAR + TF -> map 좌표 관측값(JSON)을 /aruco/observations로 발행."""
import collections
import json
import math
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from std_msgs.msg import String
import tf2_ros

from .core.detect import ArucoDetector
from .core.depth import apply_depth_fusion, decode_depth_compressed, decode_depth_raw
from .core.tracker import rotmat_to_quat
from .core.geometry import backing_plane, make_T, ray_hit, wall_normal


def stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def t_img_now(msg):
    return stamp_sec(msg.header.stamp)


def decode_image(msg):
    """sensor_msgs/Image -> numpy (cv_bridge 없이)."""
    enc = msg.encoding.lower()
    ch = {'bgr8': 3, 'rgb8': 3, 'mono8': 1, '8uc1': 1, 'bgra8': 4, 'rgba8': 4,
          '8uc3': 3}.get(enc)
    if ch is None:
        raise ValueError(f'지원하지 않는 인코딩: {msg.encoding}')
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if ch == 1:
        return img[:, :, 0]
    return img


class DetectorNode(Node):
    def __init__(self):
        super().__init__('aruco_detector')
        p = self.declare_parameter
        self.image_topic = p('image_topic', '/oakd/rgb/preview/image_raw').value
        self.compressed = p('image_compressed', False).value
        self.info_topic = p('camera_info_topic', '/oakd/rgb/preview/camera_info').value
        self.scan_topic = p('scan_topic', '/scan').value
        self.map_frame = p('map_frame', 'map').value
        self.max_rate = p('max_rate', 10.0).value
        self.max_scan_dt = p('max_scan_dt', 0.25).value
        self.tf_timeout = p('tf_timeout', 0.15).value
        self.allow_latest_tf = p('allow_latest_tf', True).value
        self.max_range = p('max_range', 8.0).value
        self.debug_image = p('debug_image', True).value
        # 노트북에서 받은 영상을 검출 표시와 함께 동영상으로 저장 (12/10: bag에서 영상 제외, 로봇 부담 없음)
        self.video_path = os.path.expanduser(p('video_path', '').value)
        self.video_fps = p('video_fps', 10.0).value
        self._video = None
        self._video_raw = None
        self._video_lock = threading.Lock()
        self.min_marker_px = p('min_marker_px', 10.0).value
        self.size_min = p('marker_size_min', 0.02).value
        self.size_max = p('marker_size_max', 0.60).value
        # 마커 뒤 LiDAR 평면 검사 (오검출 방지). 결과는 관측값의 'flat'으로 보냄
        self.plane_max_rms = p('plane_max_rms', 0.025).value
        self.plane_extent_ratio = p('plane_extent_ratio', 0.8).value
        self.det = ArucoDetector(
            dict_name=p('dictionary', 'DICT_ARUCO_ORIGINAL').value,
            upscale=p('upscale', 2.0).value,
            upscale_max_width=p('upscale_max_width', 2600).value,
            use_clahe=p('use_clahe', True).value,
            min_perimeter_rate=p('min_perimeter_rate', 0.01).value,
            thresh_win_max=p('thresh_win_max', 53).value,
            suspect_enable=p('suspect_enable', True).value,
            suspect_min_px=p('suspect_min_px', 8.0).value,
            suspect_min_contrast=p('suspect_min_contrast', 40.0).value,
            error_correction_rate=p('error_correction_rate', 0.3).value,
            upright_only=p('upright_only', False).value,
            upright_vert_tol=p('upright_vert_tol', 15.0).value,
            upright_horiz_tol=p('upright_horiz_tol', 35.0).value,
            suspect_min_white=p('suspect_min_white', 4).value,
        )

        # ---- v9: thkcs 방식 (마커 3D 자세 + 깊이 보정 + 관문) ----
        # detect_mode: 'thkcs' = 마커 자세를 계산해 'tag' 관측으로 보냄 (확정은 mission의 TagBook)
        #              'lidar' = v8 방식 ('marker'/'suspect' 관측)
        self.mode = p('detect_mode', 'lidar').value
        self.marker_size = p('marker_size_m', 0.13).value     # 가정 크기 (깊이·LiDAR 없을 때 거리 계산용)
        self.min_side_px = p('min_side_px', 20.0).value       # thkcs 실물: 20px 미만은 반사·포스터
        self.tag_max_range = p('tag_max_range_m', 12.0).value
        self.blacklist = set(int(i) for i in p('blacklist_ids', [0, 1, 341, 682, 1023]).value)
        self.depth_topic = p('depth_topic', '').value          # '' = 깊이 안 씀
        self.depth_max_dt = p('depth_max_dt', 0.3).value
        self.depth_kw = dict(
            depth_min_m=p('depth_min_m', 0.30).value, depth_max_m=p('depth_max_m', 3.8).value,
            max_spread_m=p('depth_max_spread_m', 0.15).value,
            min_marker_size_m=p('depth_min_marker_size_m', 0.04).value,
            max_marker_size_m=p('depth_max_marker_size_m', 0.40).value)
        self.lidar_pos = p('lidar_position', True).value       # 깊이 없으면 LiDAR 거리로 위치
        self._depth = None                                     # (stamp, float32 m 배열)
        self.rejected = collections.Counter()
        self.K = None
        self.D = None
        self.info_size = None
        self.scans = collections.deque(maxlen=30)
        self._scan_lock = threading.Lock()
        self._last_proc = 0.0
        self._last_dbg = 0.0
        self._warned = set()
        self._n_frames = 0
        self._n_obs = 0

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=15.0))
        # TF 수신은 별도 노드/스레드에서 (콜백 안에서 timeout을 걸고 기다릴 수 있게)
        # use_global_arguments=False: launch의 노드 이름 리맵이 이 보조 노드에 적용되지 않게
        self._tf_node = rclpy.create_node('aruco_detector_tf', use_global_arguments=False)
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer, self._tf_node, spin_thread=True)

        self.pub = self.create_publisher(String, '/aruco/observations', 20)
        self.pub_dbg = self.create_publisher(Image, '/aruco/debug_image', 1)
        # 검출(수백 ms)이 도는 동안에도 스캔을 계속 받도록 콜백 그룹을 나눔
        aux = MutuallyExclusiveCallbackGroup()
        self.create_subscription(CameraInfo, self.info_topic, self.on_info,
                                 qos_profile_sensor_data, callback_group=aux)
        self.create_subscription(LaserScan, self.scan_topic, self.on_scan,
                                 qos_profile_sensor_data, callback_group=aux)
        # 영상은 항상 최신 1장만 (밀린 프레임을 처리하지 않게)
        img_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage if self.compressed else Image,
                                 self.image_topic, self.on_image, img_qos)
        if self.mode == 'thkcs' and self.depth_topic:
            dq = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            comp = self.depth_topic.rstrip('/').lower().endswith(('compresseddepth', 'compressed'))
            self.create_subscription(CompressedImage if comp else Image, self.depth_topic,
                                     self.on_depth_c if comp else self.on_depth, dq,
                                     callback_group=aux)
            self.get_logger().info(f'깊이: {self.depth_topic}')
        self.create_timer(5.0, self.on_stat)
        self.get_logger().info(
            f'영상: {self.image_topic} (compressed={self.compressed}), '
            f'OpenCV {cv2.__version__}')

    # ---------- 콜백 ----------
    def warn_once(self, key, text):
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(text)

    def on_stat(self):
        self.get_logger().info(
            f'최근 5초: 처리 {self._n_frames}프레임, 관측 {self._n_obs}건'
            + ('' if self.K is not None else '  (camera_info 아직 없음)')
            + (f'  버림 {dict(self.rejected)}' if self.rejected else ''))
        self.rejected.clear()
        self._n_frames = self._n_obs = 0

    def on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)
        self.D = np.array(msg.d, float) if len(msg.d) else np.zeros(5)
        self.info_size = (msg.width, msg.height)

    def on_depth(self, msg):
        d = decode_depth_raw(msg.data, msg.width, msg.height, msg.encoding)
        if d is not None:
            self._depth = (stamp_sec(msg.header.stamp), d)

    def on_depth_c(self, msg):
        d = decode_depth_compressed(msg.data, msg.format)
        if d is not None:
            self._depth = (stamp_sec(msg.header.stamp), d)

    def on_scan(self, msg):
        with self._scan_lock:
            self.scans.append(msg)

    def lookup(self, frame, stamp):
        """map <- frame 변환(4x4). 실패하면 None."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, frame, stamp, timeout=Duration(seconds=self.tf_timeout))
        except Exception:
            if not self.allow_latest_tf:
                return None
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, frame, Time())
            except Exception as e:
                self.warn_once('tf' + frame, f'TF {self.map_frame} <- {frame} 실패: {e}')
                return None
        t, q = tf.transform.translation, tf.transform.rotation
        return make_T((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    def scan_points_map(self, t_img):
        """영상 시각과 가장 가까운 스캔을 map 좌표 점들로."""
        with self._scan_lock:
            scans = list(self.scans)
        if not scans:
            return None
        scan = min(scans, key=lambda s: abs(stamp_sec(s.header.stamp) - t_img))
        if abs(stamp_sec(scan.header.stamp) - t_img) > self.max_scan_dt:
            self.warn_once('scan_dt', '영상과 LiDAR 시각 차이가 큼 (시간 동기화 확인). '
                           '가장 최근 스캔을 사용함')
            scan = scans[-1]
        T = self.lookup(scan.header.frame_id, Time.from_msg(scan.header.stamp))
        if T is None:
            return None
        r = np.asarray(scan.ranges, float)
        a = scan.angle_min + np.arange(len(r)) * scan.angle_increment
        ok = np.isfinite(r) & (r > max(scan.range_min, 0.05)) & \
            (r < min(scan.range_max, self.max_range))
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]),
                        np.zeros(ok.sum()), np.ones(ok.sum())], axis=0)
        return (T @ pts)[:2].T

    def on_image(self, msg):
        now = time.monotonic()
        if now - self._last_proc < 1.0 / self.max_rate:
            return
        if self.K is None:
            return
        self._last_proc = now
        try:
            if self.compressed:
                img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            else:
                img = decode_image(msg)
        except Exception as e:
            self.warn_once('decode', f'영상 변환 실패: {e}')
            return
        if img is None:
            return
        self._n_frames += 1
        markers, suspects = self.det.detect(img)
        if self.video_path:
            self.write_video(img, markers, suspects)
        if self.debug_image and now - self._last_dbg > 0.5:
            self._last_dbg = now
            self.publish_debug(img, markers, suspects, msg.header)
        if not markers and not suspects:
            return
        if self.mode == 'thkcs':
            return self.process_tags(img, markers, msg)

        h, w = img.shape[:2]
        K = self.K.copy()
        if self.info_size and self.info_size[0] > 0 and self.info_size != (w, h):
            K[0] *= w / self.info_size[0]      # camera_info와 영상 해상도가 다르면 비율 보정
            K[1] *= h / self.info_size[1]
        t_img = stamp_sec(msg.header.stamp)
        T_cam = self.lookup(msg.header.frame_id, Time.from_msg(msg.header.stamp))
        # 카메라가 멈춰 있었나 (직전 프레임과 비교). 멈춰서 본 관측으로 위치를 계산하면
        # 움직이는 중의 시각 어긋남·흔들림 오차가 빠진다
        still = False
        if T_cam is not None:
            prev = getattr(self, '_prev_cam', None)
            if prev is not None and 0.0 < t_img_now(msg) - prev[0] < 0.6:
                dt = t_img_now(msg) - prev[0]
                v = float(np.linalg.norm(T_cam[:2, 3] - prev[1][:2, 3])) / dt
                yaw0 = math.atan2(prev[1][1, 0], prev[1][0, 0])
                yaw1 = math.atan2(T_cam[1, 0], T_cam[0, 0])
                w = abs((yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi) / dt
                still = v < 0.03 and w < 0.05
            self._prev_cam = (t_img_now(msg), T_cam)
        if T_cam is None:
            return
        pts_map = self.scan_points_map(t_img)
        origin = T_cam[:2, 3]

        obs = []
        for kind, items in (('marker', markers), ('suspect', suspects)):
            for it in items:
                c = it['corners'].mean(axis=0).reshape(1, 1, 2).astype(np.float64)
                xn, yn = cv2.undistortPoints(c, K, self.D).reshape(2)
                ray = T_cam[:3, :3] @ np.array([xn, yn, 1.0])
                hor = math.hypot(ray[0], ray[1])
                if hor < 1e-3:
                    continue
                d = ray[:2] / hor
                o = {'kind': kind, 'ox': float(origin[0]), 'oy': float(origin[1]),
                     'dx': float(d[0]), 'dy': float(d[1]), 'px': float(it['side_px'])}
                if kind == 'marker':
                    if it['side_px'] < self.min_marker_px:
                        continue                 # 너무 작게 보이는 ID는 오독 위험
                    o['id'] = int(it['id'])
                else:
                    o['score'] = float(it['score'])
                hit = ray_hit(pts_map, origin, d, max_t=self.max_range)
                if hit is not None:
                    t_hit, xy = hit
                    o.update(x=float(xy[0]), y=float(xy[1]), range=float(t_hit))
                    n = wall_normal(pts_map, xy, origin)
                    if n is not None:
                        o.update(nx=float(n[0]), ny=float(n[1]))
                    r3d = t_hit * math.sqrt(1.0 + (ray[2] / hor) ** 2)
                    o['size'] = float(it['side_px'] * r3d / K[0, 0])
                    if not self.size_min <= o['size'] <= self.size_max:
                        continue                 # 마커로 보기엔 너무 작거나 큼 (오검출)
                    flat, ext, rms = backing_plane(
                        pts_map, xy, o['size'], max_rms=self.plane_max_rms,
                        extent_ratio=self.plane_extent_ratio)
                    o.update(flat=bool(flat), ext=round(ext, 3), rms=round(rms, 4),
                             still=bool(still))
                elif kind == 'suspect':
                    continue                     # 거리 모르는 후보는 버림
                obs.append(o)
        if obs:
            self._n_obs += len(obs)
            self.pub.publish(String(data=json.dumps({'stamp': t_img, 'obs': obs})))

    def process_tags(self, img, markers, msg):
        """v9 (thkcs): 마커 자세 -> 깊이 보정 -> map 위치. 'tag' 관측으로 발행."""
        h, w = img.shape[:2]
        K = self.K.copy()
        if self.info_size and self.info_size[0] > 0 and self.info_size != (w, h):
            K[0] *= w / self.info_size[0]
            K[1] *= h / self.info_size[1]
        dets = []
        for m in markers:
            mid = int(m['id'])
            if mid in self.blacklist:
                self.rejected['blacklist'] += 1
                continue
            if m['side_px'] < self.min_side_px:
                self.rejected['side_px'] += 1
                continue
            c = np.asarray(m['corners'], np.float32).reshape(1, 4, 2)
            res = cv2.aruco.estimatePoseSingleMarkers([c], self.marker_size, K, self.D)
            rv, tv = np.asarray(res[0]).reshape(3), np.asarray(res[1]).reshape(3)
            rng = float(np.linalg.norm(tv))
            if self.tag_max_range > 0 and rng > self.tag_max_range:
                self.rejected['range'] += 1
                continue
            dets.append({'id': mid, 'corners': np.asarray(m['corners']).reshape(4, 2),
                         'rvec': rv, 'tvec': tv, 'distance_m': rng, 'pnp_m': rng,
                         'side_px': float(m['side_px'])})
        if not dets:
            return
        t_img = stamp_sec(msg.header.stamp)
        dep = self._depth
        if dep is not None and abs(dep[0] - t_img) <= self.depth_max_dt:
            dets, rej = apply_depth_fusion(dets, (h, w), dep[1], K, self.marker_size,
                                           **self.depth_kw)
            self.rejected.update(rej)
        if not dets:
            return
        T_cam = self.lookup(msg.header.frame_id, Time.from_msg(msg.header.stamp))
        if T_cam is None:
            return
        cam_pos = T_cam[:3, 3]
        cam_q = rotmat_to_quat(T_cam[:3, :3])
        pts_map = None
        obs = []
        for d in dets:
            tv = np.asarray(d['tvec'], float)
            src = 'depth' if d.get('depth_used') else 'pnp'
            ray = T_cam[:3, :3] @ tv
            pos = cam_pos + ray
            if src == 'pnp' and self.lidar_pos:
                # 깊이가 없으면 마커 중심 방향으로 LiDAR가 닿은 벽까지의 거리를 씀 (v8 방식)
                if pts_map is None:
                    pts_map = self.scan_points_map(t_img)
                hor = math.hypot(ray[0], ray[1])
                if pts_map is not None and hor > 1e-3:
                    hit = ray_hit(pts_map, cam_pos[:2], ray[:2] / hor, max_t=self.max_range)
                    if hit is not None:
                        k = hit[0] / hor
                        # 가정 크기 거리와 너무 다르면(다른 물체에 닿음) 쓰지 않음
                        if 0.33 < k < 3.0:
                            pos = cam_pos + ray * k
                            src = 'lidar'
            R, _ = cv2.Rodrigues(np.asarray(d['rvec'], float))
            q = rotmat_to_quat(R)
            obs.append({'kind': 'tag', 'id': d['id'], 'px': d['side_px'],
                        'cam': [float(v) for v in cam_pos], 'cq': [float(v) for v in cam_q],
                        'tc': [float(v) for v in tv], 'tq': [float(v) for v in q],
                        'dist': float(d['pnp_m']), 'pos': [float(v) for v in pos], 'src': src,
                        'dsize': float(d.get('depth_implied_size_m', 0.0) or 0.0)})
        if obs:
            self._n_obs += len(obs)
            self.pub.publish(String(data=json.dumps({'stamp': t_img, 'obs': obs})))

    @staticmethod
    def draw(img, markers, suspects):
        vis = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        vis = vis.copy()
        for m in markers:
            c = m['corners'].astype(np.int32)
            cv2.polylines(vis, [c], True, (0, 255, 0), 2)
            cv2.putText(vis, str(m['id']), tuple(c[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
        for s in suspects:
            cv2.polylines(vis, [s['corners'].astype(np.int32)], True, (0, 200, 255), 2)
        return vis

    def write_video(self, img, markers, suspects):
        vis = self.draw(img, markers, suspects)
        cv2.putText(vis, time.strftime('%H:%M:%S'), (5, vis.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        with self._video_lock:
            if self._video is None:
                os.makedirs(os.path.dirname(self.video_path) or '.', exist_ok=True)
                h, w = vis.shape[:2]
                self._video = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*'MJPG'),
                                              float(self.video_fps), (w, h))
                self.get_logger().info(f'영상 녹화: {self.video_path} ({w}x{h})')
            self._video.write(vis)
            # 12/11: 표시 없는 원본도 저장 (표시를 그린 영상은 다시 돌려 검출기를 시험할 수 없음)
            if self._video_raw is None:
                h, w = img.shape[:2]
                self._video_raw = cv2.VideoWriter(self.video_path[:-4] + '_raw.avi',
                                                  cv2.VideoWriter_fourcc(*'MJPG'),
                                                  float(self.video_fps), (w, h))
            self._video_raw.write(img)

    def close_video(self):
        with self._video_lock:
            for v in (self._video, self._video_raw):
                if v is not None:
                    v.release()
            self._video = self._video_raw = None

    def publish_debug(self, img, markers, suspects, header):
        vis = self.draw(img, markers, suspects)
        if vis.shape[1] > 640:
            k = 640.0 / vis.shape[1]
            vis = cv2.resize(vis, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        out = Image()
        out.header = header
        out.height, out.width = vis.shape[:2]
        out.encoding = 'bgr8'
        out.step = out.width * 3
        out.data = vis.tobytes()
        self.pub_dbg.publish(out)


def main():
    rclpy.init()
    node = DetectorNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_video()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
