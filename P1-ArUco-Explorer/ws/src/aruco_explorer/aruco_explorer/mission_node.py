"""임무 노드: /map + 관측값 -> NBV 탐색, Nav2 목표 전송, RViz 표시, 결과 저장."""
import json
import math
import os
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, Spin
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import subprocess
try:                                         # Create3 스피커 (없으면 노트북 소리만)
    from irobot_create_msgs.msg import AudioNote, AudioNoteVector
except ImportError:
    AudioNoteVector = None
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

from .core.geometry import yaw_from_quat
from .core.grid import FREE, OCC, UNK, SearchGrid, studio_region, unknown_start_region
from .core.markers import MarkerBook
from .core.tracker import TagBook
from .core.mission import DONE, WAIT, Mission


class Nav2Navigator:
    """Mission이 쓰는 goto/spin/cancel/status를 Nav2 액션으로 구현."""

    def __init__(self, node, nav_action, spin_action, spin_time, step_rad=0.0, pause_s=0.0):
        self.node = node
        # v9 (thkcs Stop-and-Stare): 큰 회전은 시야각보다 조금 작은 step_rad씩 나눠 돌고
        # 사이마다 pause_s 정지 -> 회전 중 흐린 영상 대신 멈춘 선명한 영상에서 마커 검출
        self.step_rad = float(step_rad)
        self.pause_s = float(pause_s)
        self._spin_left = 0.0                # 남은 회전 각 (부호 포함)
        self._pause_until = None
        self.nav = ActionClient(node, NavigateToPose, nav_action)
        self.spinc = ActionClient(node, Spin, spin_action)
        self.spin_time = spin_time
        self._st = 'idle'
        self._seq = 0
        self._handle = None
        self.last_handle = None              # 종료 시 한 번 더 취소하기 위해 보관
        self._clear_clients = [
            node.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap'),
            node.create_client(ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap')]

    def ready(self):
        return self.nav.server_is_ready()

    def status(self):
        if self._st == 'succeeded' and abs(self._spin_left) > 1e-3:
            now = time.monotonic()
            if self._pause_until is None:
                self._pause_until = now + self.pause_s     # 한 조각 끝: 잠깐 멈춰서 보기
            if now < self._pause_until:
                return 'active'
            self._pause_until = None
            self._spin_chunk()
            return 'active' if self._st != 'rejected' else 'failed'
        return self._st

    def _spin_chunk(self):
        a = self._spin_left
        if self.step_rad > 0.1 and abs(a) > self.step_rad * 1.15:
            a = math.copysign(self.step_rad, a)
        self._spin_left -= a
        g = Spin.Goal()
        g.target_yaw = float(a)
        g.time_allowance = Duration(seconds=self.spin_time).to_msg()
        self._send(self.spinc, g)

    def _send(self, client, goal):
        self._seq += 1
        seq = self._seq
        self._st = 'active'
        self._handle = None
        fut = client.send_goal_async(goal)
        fut.add_done_callback(lambda f: self._on_accept(f, seq))

    def _on_accept(self, fut, seq):
        try:
            handle = fut.result()
        except Exception as e:
            self.node.get_logger().warn(f'목표 전송 실패: {e}')
            handle = None
        if seq != self._seq:                 # 그 사이 새 목표가 나감
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            self._st = 'rejected'            # Nav2가 아직 준비 안 됨 등
            return
        self._handle = handle
        self.last_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._on_result(f, seq))

    def _on_result(self, fut, seq):
        if seq != self._seq:
            return
        try:
            status = fut.result().status
        except Exception:
            status = GoalStatus.STATUS_ABORTED
        self._st = 'succeeded' if status == GoalStatus.STATUS_SUCCEEDED else 'failed'
        self._handle = None

    def goto(self, x, y, yaw):
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = self.node.map_frame   # stamp=0: 최신 TF 사용
        g.pose.pose.position.x = float(x)
        g.pose.pose.position.y = float(y)
        g.pose.pose.orientation.z = math.sin(yaw / 2.0)
        g.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self._spin_left, self._pause_until = 0.0, None
        self._send(self.nav, g)

    def spin(self, angle):
        if not self.spinc.server_is_ready():
            return False
        self._spin_left, self._pause_until = float(angle), None
        self._spin_chunk()
        return True

    def clear_costmaps(self):
        """Nav2 비용 지도를 비운다 (갇혔을 때: 남아 있는 잘못된 장애물 표시 제거)."""
        for c in self._clear_clients:
            if c.service_is_ready():
                c.call_async(ClearEntireCostmap.Request())

    def cancel(self):
        self._seq += 1                        # 이후 도착하는 결과는 무시
        self._spin_left, self._pause_until = 0.0, None
        if self._handle is not None:
            self._handle.cancel_goal_async()
            self._handle = None
        self._st = 'idle'


class MissionNode(Node):
    def __init__(self):
        super().__init__('aruco_mission')
        p = self.declare_parameter
        # ID 확정 소리: 로봇(Create3 /cmd_audio) + 노트북 (12/10 요청)
        self.audio_topic = p('audio_topic', '/cmd_audio').value
        self.laptop_sound = p('laptop_sound', '/usr/share/sounds/freedesktop/stereo/complete.oga').value
        self.pub_audio = None
        self._skew = []                      # (수신 시각, /scan 지연[s]) 시계 차이 감시용
        self.map_frame = p('map_frame', 'map').value
        self.base_frame = p('base_frame', 'base_link').value
        self.auto_start = p('auto_start', True).value
        self.output_dir = os.path.expanduser(p('output_dir', '~/aruco_out').value)
        bounds = (p('bounds.xmin', -15.0).value, p('bounds.xmax', 15.0).value,
                  p('bounds.ymin', -15.0).value, p('bounds.ymax', 15.0).value)
        rect, reach = None, None
        self.studio = p('studio.enable', False).value
        start_known = p('studio.start_known', False).value
        st = [p('studio.size_x', 20.2).value, p('studio.size_y', 11.4).value,
              p('studio.start_x', 1.0).value, p('studio.start_y', 1.0).value,
              p('studio.start_yaw_deg', 0.0).value, p('studio.margin', 1.0).value]
        if self.studio and not start_known:  # 크기만 앎: 대각선 길이로 지오펜스
            bounds, reach = unknown_start_region(st[0], st[1], st[5])
        elif self.studio:                    # 크기 + 시작 자세로 지오펜스 계산
            if not (0.0 <= st[2] <= st[0] and 0.0 <= st[3] <= st[1]):
                self.get_logger().error(
                    'studio.start_x/start_y가 스튜디오 밖임. 시작 위치 모름 방식으로 실행함')
                bounds, reach = unknown_start_region(st[0], st[1], st[5])
                start_known = False
            else:
                bounds, rect = studio_region(*st)
        self.grid = SearchGrid(
            bounds=bounds, rect=rect, reach_radius=reach, res=p('grid_res', 0.05).value,
            hfov_deg=p('camera_hfov_deg', 66.0).value,
            r_far=p('r_far', 3.0).value, r_near=p('r_near', 1.5).value,
            r_near_min=p('r_near_min', 0.7).value,
            r_min=p('r_min', 0.0).value,
            leg_gap=p('leg_cluster_gap', 0.0).value,
            dot_size=p('leg_dot_size', 0.3).value,
            max_incidence_deg=p('max_incidence_deg', 70.0).value,
            robot_radius=p('robot_radius', 0.22).value,
            cand_clearance=p('cand_clearance', 0.35).value,
            cand_spacing=p('cand_spacing', 0.4).value,
            ray_step_deg=p('ray_step_deg', 1.5).value,
            lam=p('lambda_dist', 0.25).value, w_level1=p('w_level1', 0.4).value,
            w_frontier=p('w_frontier', 0.5).value, r_frontier=p('r_frontier', 3.0).value,
            min_gain=p('min_gain', 6.0).value, max_cands=p('max_candidates', 500).value,
            minor_size=p('minor_obstacle_size', 0.2).value,
            cand_clearance_min=p('cand_clearance_min', 0.25).value,
            min_goal_dist=p('min_goal_dist', 0.6).value,
            carry_radius=p('coverage_carry_radius', 0.15).value,
            w_heading=p('w_heading', 0.3).value,
            w_close=p('w_close', 0.5).value, w_cont=p('w_cont', 0.5).value,
            cont_radius=p('cont_radius', 1.0).value,
            minor_clearance=p('minor_clearance', 0.35).value,
            spread_cells=p('spread_cells', 1).value,
            inc_exp=p('inc_exp', 0.5).value,
            corner_inc_deg=p('corner_inc_deg', 35.0).value,
            time_score=p('time_score', True).value, v_eff=p('v_eff', 0.25).value,
            w_eff=p('w_eff', 0.8).value, t_goal=p('t_goal', 2.0).value,
            w_obj=p('w_obj', 0.0).value, obj_max=p('obj_max', 2.5).value,
            obj_radius=p('obj_radius', 3.0).value,
            w_corner=p('w_corner', 0.0).value, corner_radius=p('corner_radius', 1.0).value,
            w_standoff=p('w_standoff', 0.0).value, standoff_lo=p('standoff_lo', 0.55).value,
            standoff_hi=p('standoff_hi', 1.8).value)
        # v9: confirm_mode 'thkcs' = team3 thkcs_master의 확정 규칙 (TagBook), 'v8' = 이전 MarkerBook
        self.confirm_mode = p('confirm_mode', 'v8').value
        self.book = TagBook(
            confirm_hits=p('confirm_hits', 3).value,
            confirm_window_s=p('confirm_window_s', 4.0).value,
            agree_tol_m=p('agree_tol_m', 0.8).value,
            min_baseline_m=p('confirm_min_baseline_m', 0.03).value,
            min_dyaw_rad=p('confirm_min_dyaw_rad', 0.10).value,
            size_tol_rel=p('confirm_size_tol_rel', 0.35).value,
            tri_min_baseline_m=p('triangulate_min_baseline_m', 0.4).value,
            marker_size_m=p('marker_size_m', 0.13).value,
            max_z_m=p('max_z_m', 0.0).value,
            approach_min_side_px=p('approach_min_side_px', 20.0).value,
            approach_max_range_m=p('approach_max_range_m', 10.0).value,
            max_attempts=p('max_attempts', 2).value) if self.confirm_mode == 'thkcs' else MarkerBook(
            confirm_obs=p('confirm_obs', 5).value,
            confirm_range=p('confirm_range', 1.5).value,
            require_flat=p('require_flat', True).value,
            min_baseline=p('min_baseline', 0.0).value,
            min_view_deg=p('min_view_deg', 0.0).value,
            suspect_max_attempts=p('suspect_max_attempts', 1).value,
            max_size_spread=p('max_size_spread', 0.5).value,
            conflict_radius=p('conflict_radius', 0.5).value,
            conflict_ratio=p('conflict_ratio', 0.2).value,
            dup_dist=p('dup_dist', 1.0).value,
            dup_ratio=p('dup_ratio', 0.2).value,
            strict_ids=list(p('strict_ids', [0, 341, 682, 1023]).value),
            strict_factor=p('strict_factor', 2.0).value,
            strict_max_attempts=p('strict_max_attempts', 1).value,
            tentative_obs=p('tentative_obs', 3).value,
            cluster_tol=p('cluster_tol', 0.5).value,
            suspect_min_hits=p('suspect_min_hits', 2).value,
            max_attempts=p('max_attempts', 3).value)
        self.get_logger().info(f'확정 규칙: {self.confirm_mode}')
        self.nav = Nav2Navigator(
            self, p('nav_action', 'navigate_to_pose').value,
            p('spin_action', 'spin').value, p('spin_time_allowance', 30.0).value,
            step_rad=p('spin_step_rad', 0.0).value, pause_s=p('spin_pause_s', 0.35).value)
        self.n_markers = p('n_markers', 3).value
        n_ov = p('n_markers_override', -1).value
        if n_ov >= 0:
            self.n_markers = n_ov
        t_ov = p('time_limit_override', -1.0).value
        self.get_logger().info(
            '목표: ' + ('시간 끝까지 최대한 많이' if self.n_markers == 0 else f'{self.n_markers}개 찾으면 종료')
            + (f', 시간 한계 {t_ov:.0f}s' if t_ov > 0 else ''))
        self.mission = Mission(
            self.grid, self.book, self.nav, n_markers=self.n_markers,
            time_limit=t_ov if t_ov > 0 else p('time_limit', 570.0).value,
            confirm_time=p('confirm_time', 4.0).value,
            stuck_time=p('stuck_time', 15.0).value,
            replan_ratio=p('replan_ratio', 0.3).value,
            max_cov_omega=p('max_cov_omega', 0.8).value,
            autosave_period=p('autosave_period', 30.0).value,
            initial_spin=p('initial_spin', True).value,
            preempt_dist=p('preempt_dist', 0.4).value, preempt_yaw=p('preempt_yaw', 0.6).value,
            preempt_gain=p('preempt_gain', 0.5).value,
            glance_min=p('glance_min', 0.0).value, glance_radius=p('glance_radius', 1.0).value,
            tabu_ok=p('tabu_ok', 45.0).value, tabu_fail=p('tabu_fail', 120.0).value,
            quick_fail=p('quick_fail', 3.0).value,
            escape_bl_radius=p('escape_bl_radius', 1.0).value,
            escape_bl_ttl=p('escape_bl_ttl', 60.0).value,
            approach_timeout=p('approach_timeout', 40.0).value,
            clock_skew=self.scan_skew, clock_tol=p('clock_tol', 0.15).value,
            retry_wait=p('retry_wait', 3.0).value, on_confirm=self.beep_confirm,
            log=lambda s: self.get_logger().info(s), on_save=self.save)

        self.map_msg = None
        self.initial_spin = self.mission.initial_spin
        self._t_first_ready = None
        self._t_wait_log = 0.0
        self._t_viz = 0.0
        self._traj = []                     # 분석용 궤적 (경과초, x, y, yaw)
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=15.0))
        self._tf_node = rclpy.create_node('aruco_mission_tf', use_global_arguments=False)
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer, self._tf_node, spin_thread=True)

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, p('map_topic', '/map').value,
                                 self.on_map, latched)
        self.create_subscription(String, '/aruco/observations', self.on_obs, 50)
        if AudioNoteVector is not None and self.audio_topic:
            self.pub_audio = self.create_publisher(AudioNoteVector, self.audio_topic, 5)
        self.create_subscription(LaserScan, p('scan_topic', '/scan').value, self.on_scan,
                                 qos_profile_sensor_data)
        self.pub_markers = self.create_publisher(MarkerArray, '/aruco/markers', latched)
        self.pub_cov = self.create_publisher(OccupancyGrid, '/aruco/coverage', latched)
        # RViz용: 벽 셀을 카메라로 본 정도에 따라 색칠 + 현재 카메라 시야
        self.pub_cov_viz = self.create_publisher(MarkerArray, '/aruco/coverage_viz', 1)
        self.pub_state = self.create_publisher(String, '/aruco/state', 10)
        self.create_service(Trigger, '~/start', self.on_start)
        self.create_service(Trigger, '~/stop', self.on_stop)
        self.create_timer(0.2, self.on_tick)
        if self.studio and start_known:
            self.get_logger().info(
                f'지오펜스: 스튜디오 {st[0]}x{st[1]}m, 시작 ({st[2]}, {st[3]}) '
                f'방향 {st[4]}도, 여유 {st[5]}m')
        elif self.studio:
            self.get_logger().info(
                f'지오펜스: 스튜디오 {st[0]}x{st[1]}m, 시작 위치 모름 -> '
                f'지나간 모든 지점에서 반경 {reach:.1f}m 안쪽만 탐색')
        self.get_logger().info(
            f'지오펜스 x[{bounds[0]:.1f}, {bounds[1]:.1f}] y[{bounds[2]:.1f}, {bounds[3]:.1f}], '
            f'결과 폴더 {self.output_dir}, auto_start={self.auto_start}')

    # ---------- 입력 ----------
    def beep_confirm(self, mid, n):
        """확정 n개째: 높은 음 n번 (로봇 스피커) + 노트북 소리."""
        if self.pub_audio is not None:
            msg = AudioNoteVector()
            msg.append = False
            for k in range(n):                               # 확정 개수만큼 도·미 번갈아 (0Hz 쉼표는 안 씀)
                note = AudioNote()
                note.frequency = 1047 if k % 2 == 0 else 1319
                note.max_runtime = Duration(seconds=0.15).to_msg()
                msg.notes.append(note)
            note = AudioNote(); note.frequency = 1568        # 마지막 솔(G6) 길게
            note.max_runtime = Duration(seconds=0.3).to_msg()
            msg.notes.append(note)
            self.pub_audio.publish(msg)
        if self.laptop_sound:
            try:
                subprocess.Popen(['pw-play', self.laptop_sound], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            except OSError:
                pass

    def on_scan(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._skew.append((time.monotonic(), now - st))
        if len(self._skew) > 15:
            self._skew.pop(0)

    def scan_skew(self):
        """최근 /scan의 (노드 시각 - 스캔 시각) 중앙값 [s]. 3초 넘게 스캔이 없으면 None."""
        if not self._skew or time.monotonic() - self._skew[-1][0] > 3.0:
            return None
        return float(np.median([d for _, d in self._skew]))

    def on_map(self, msg):
        self.map_msg = msg
        data = np.asarray(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        self.grid.update_map(
            data, (msg.info.origin.position.x, msg.info.origin.position.y),
            msg.info.resolution)

    def _log_obs(self, t, o):
        """v9: 마커 관측 하나하나를 obs.jsonl에 남김 (위치 오차 분석용)."""
        try:
            if getattr(self, '_obs_f', None) is None:
                os.makedirs(self.output_dir, exist_ok=True)
                self._obs_f = open(os.path.join(self.output_dir, 'obs.jsonl'), 'a')
            self._obs_f.write(json.dumps({
                't': round(t, 2), 'id': o['id'], 'src': o.get('src'), 'px': round(o['px'], 1),
                'dist': round(o['dist'], 3), 'dsize': o.get('dsize'),
                'pos': [round(v, 3) for v in o['pos']],
                'cam': [round(v, 3) for v in o['cam']]}) + '\n')
            self._obs_f.flush()
        except (OSError, KeyError, TypeError):
            pass

    def on_obs(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        for o in d.get('obs', []):
            if o['kind'] == 'tag':
                if isinstance(self.book, TagBook):
                    t = self.get_clock().now().nanoseconds * 1e-9
                    self.book.add_tag(o['id'], t, o['cam'], o['cq'], o['tc'], o['tq'],
                                      dist=o['dist'], side_px=o['px'], pos=o['pos'])
                    self._log_obs(t, o)
                continue
            xy = (o['x'], o['y']) if 'x' in o else None
            normal = (o['nx'], o['ny']) if 'nx' in o else None
            if o['kind'] == 'marker':
                self.book.add_marker_obs(
                    o['id'], xy, normal, o.get('range'),
                    ((o['ox'], o['oy']), (o['dx'], o['dy'])), o.get('size'),
                    o.get('flat'), o.get('still'))
            elif xy is not None:
                i, j = self.grid.w2c(*xy)
                if self.grid.inside(i, j) and self.grid.on_major(*xy):
                    # 지오펜스 밖, 의자·책상 다리 같은 작은 장애물 위 후보는 무시 (12/11)
                    self.book.add_suspect_obs(xy, normal, o.get('score', 0.0))

    def pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return (t.x, t.y, yaw_from_quat(q.x, q.y, q.z, q.w))

    def on_start(self, req, res):
        res.success, res.message = self.try_start()
        return res

    def on_stop(self, req, res):
        self.mission.finish('수동 정지')
        res.success, res.message = True, 'stopped'
        return res

    def try_start(self):
        if self.mission.state != WAIT:
            return False, '이미 시작됨'
        missing = []
        if self.map_msg is None:
            missing.append('/map')
        if self.pose() is None:
            missing.append(f'TF {self.map_frame}->{self.base_frame}')
        if not self.nav.ready():
            missing.append('Nav2 navigate_to_pose')
        if missing:
            return False, '대기 중: ' + ', '.join(missing)
        if self.initial_spin and not self.nav.spinc.server_is_ready():
            # spin 서버는 최대 8초만 기다림 (없으면 회전 없이 출발)
            now = time.monotonic()
            if self._t_first_ready is None:
                self._t_first_ready = now
            if now - self._t_first_ready < 8.0:
                return False, '대기 중: Nav2 spin'
        self.get_logger().info('임무 시작')
        self.mission.start()
        return True, 'started'

    # ---------- 주기 처리 ----------
    def on_tick(self):
        now = time.monotonic()
        if self.mission.state == WAIT:
            if self.auto_start:
                ok, why = self.try_start()
                if not ok and now - self._t_wait_log > 5.0:
                    self._t_wait_log = now
                    self.get_logger().info(why)
        else:
            pose = self.pose()
            self.mission.tick(pose)
            if pose is not None and now - getattr(self, '_t_traj', 0.0) > 0.5:
                self._t_traj = now
                self._traj.append((self.mission.elapsed(), pose[0], pose[1], pose[2]))
        if now - self._t_viz > 1.0:
            self._t_viz = now
            self.publish_viz()

    def publish_viz(self):
        m = self.mission
        st = self.grid.stats()
        self.pub_state.publish(String(data=json.dumps({
            'state': m.state, 'elapsed': round(m.elapsed(), 1),
            'left': round(max(0.0, m.time_limit - m.elapsed()), 1),
            'confirmed': self.book.confirmed(), 'tentative': self.book.tentative(),
            'hold': {str(i): self.book.confirm_status(i)[1] for i in self.book.tentative()},
            'suspects': len(self.book.active_suspects()),
            'cover_far': round(st['far'], 2), 'cover_near': round(st['near'], 2),
            'r_near': round(self.grid.r_near, 2)}, ensure_ascii=False)))

        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        stamp = self.get_clock().now().to_msg()

        def add(ns, mid, mtype, x, y, z, scale, rgba, text=''):
            mk = Marker()
            mk.header.frame_id = self.map_frame
            mk.header.stamp = stamp
            mk.ns, mk.id, mk.type, mk.action = ns, mid, mtype, Marker.ADD
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(x), float(y), z
            mk.pose.orientation.w = 1.0
            mk.scale.x = mk.scale.y = mk.scale.z = scale
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = rgba
            mk.text = text
            arr.markers.append(mk)

        for r in self.book.report(n_max=10):
            col = (0.1, 0.9, 0.1, 1.0) if r['confirmed'] else (1.0, 0.6, 0.0, 1.0)
            add('aruco', r['id'], Marker.SPHERE, r['x'], r['y'], 0.2, 0.25, col)
            add('aruco_text', r['id'], Marker.TEXT_VIEW_FACING, r['x'], r['y'], 0.6, 0.4,
                (1.0, 1.0, 1.0, 1.0), f"ID {r['id']}" + ('' if r['confirmed'] else ' ?'))
        for k, s in enumerate(self.book.active_suspects()):
            add('suspect', k, Marker.CUBE, s['xy'][0], s['xy'][1], 0.1, 0.12,
                (1.0, 1.0, 0.0, 0.7))
        if m.goal is not None:
            add('goal', 0, Marker.CYLINDER, m.goal['x'], m.goal['y'], 0.05, 0.2,
                (0.2, 0.4, 1.0, 0.8))
        # 남은 시간 표시 (로봇 머리 위). RViz 글꼴은 한글이 깨져서 영문으로
        pose = self.pose()
        if pose is not None:
            if m.state == WAIT:
                left, col = m.time_limit, (1.0, 1.0, 1.0, 1.0)
            else:
                left = max(0.0, m.time_limit - m.elapsed())
                col = (1.0, 0.25, 0.25, 1.0) if left < 60 else \
                    (1.0, 0.8, 0.1, 1.0) if left < 180 else (1.0, 1.0, 1.0, 1.0)
            txt = (f"{m.state}  left {int(left) // 60}:{int(left) % 60:02d}  "
                   f"found {len(self.book.confirmed())}/{self.n_markers or '?'}  "
                   f"wall {st['near']:.0%}")
            add('timer', 0, Marker.TEXT_VIEW_FACING, pose[0], pose[1], 1.2, 0.45, col, txt)
        self.pub_markers.publish(arr)
        self.publish_coverage_viz(stamp)

        # 커버리지: 안 본 벽 100, 멀리서만 본 벽 50, 가까이서 본 벽 1, 그 외 -1
        g = self.grid
        occ = g.cls == OCC
        ii, jj = np.nonzero(occ | (g.cls == FREE))
        if len(ii) == 0:
            return
        # 아는 영역만 잘라서 발행. 크기가 매번 바뀌면 RViz가 텍스처를 계속 새로 만들다
        # 죽는 일이 있어서, 범위는 줄이지 않고 필요할 때만 2m씩 넉넉하게 늘린다.
        pad = int(round(2.0 / g.res))
        a0, a1, b0, b1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
        box = getattr(self, '_cov_box', None)
        if box is None or a0 < box[0] or a1 > box[1] or b0 < box[2] or b1 > box[3]:
            if box is not None:
                a0, a1, b0, b1 = min(a0, box[0]), max(a1, box[1]), min(b0, box[2]), max(b1, box[3])
            box = (max(0, a0 - pad), min(g.H, a1 + pad), max(0, b0 - pad), min(g.W, b1 + pad))
            self._cov_box = box
        a0, a1, b0, b1 = box
        cov = np.full((g.H, g.W), -1, np.int8)
        cov[occ] = 100
        cov[occ & (g.best_dist <= g.r_far)] = 50
        cov[occ & (g.best_dist <= g.r_near)] = 1
        cov = cov[a0:a1, b0:b1]
        out = OccupancyGrid()
        out.header.frame_id = self.map_frame
        out.header.stamp = stamp
        out.info.resolution = g.res
        out.info.width, out.info.height = int(b1 - b0), int(a1 - a0)
        out.info.origin.position.x = float(g.xmin + b0 * g.res)
        out.info.origin.position.y = float(g.ymin + a0 * g.res)
        out.info.origin.orientation.w = 1.0
        out.data = cov.ravel().tolist()
        self.pub_cov.publish(out)

    def shutdown_safely(self):
        """종료 시: 진행 중인 Nav2 목표를 취소하고 결과를 저장한다."""
        if self.mission.state not in (WAIT, DONE):
            self.mission.finish('노드 종료')     # 내부에서 nav.cancel() + 저장
        else:
            self.nav.cancel()
        handle = self.nav.last_handle
        if handle is not None and rclpy.ok():
            fut = handle.cancel_goal_async()
            end = time.monotonic() + 1.5
            while rclpy.ok() and not fut.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.1)
            self.get_logger().info('Nav2 목표 취소 ' + ('확인' if fut.done() else '응답 없음'))

    def publish_coverage_viz(self, stamp):
        """벽 셀 색: 빨강 = 카메라로 안 봄, 노랑 = 멀리서만 봄(r_far), 초록 = 가까이서 봄(r_near).
        파란 부채꼴 = 지금 카메라 시야 (안쪽 호 r_near, 바깥 호 r_far)."""
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA
        g = self.grid
        arr = MarkerArray()
        wall = (g.cls == OCC) & ~g.minor
        ii, jj = np.nonzero(wall)
        mk = Marker()
        mk.header.frame_id, mk.header.stamp = self.map_frame, stamp
        mk.ns, mk.id, mk.type, mk.action = 'coverage', 0, Marker.CUBE_LIST, Marker.ADD
        mk.pose.orientation.w = 1.0
        mk.scale.x = mk.scale.y = g.res
        mk.scale.z = 0.02
        if len(ii):
            xs, ys = g.c2w(ii, jj)
            bd = g.best_dist[ii, jj]
            cols = {0: ColorRGBA(r=0.9, g=0.15, b=0.15, a=0.9),
                    1: ColorRGBA(r=1.0, g=0.8, b=0.1, a=0.9),
                    2: ColorRGBA(r=0.1, g=0.85, b=0.2, a=0.9)}
            lvl = np.where(bd <= g.r_near, 2, np.where(bd <= g.r_far, 1, 0))
            mk.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in zip(xs, ys)]
            mk.colors = [cols[int(v)] for v in lvl]
        arr.markers.append(mk)
        pose = self.pose()
        if pose is not None:
            x, y, yaw = pose
            fov = Marker()
            fov.header.frame_id, fov.header.stamp = self.map_frame, stamp
            fov.ns, fov.id, fov.type, fov.action = 'camera_fov', 0, Marker.LINE_LIST, Marker.ADD
            fov.pose.orientation.w = 1.0
            fov.scale.x = 0.03
            fov.color = ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.9)
            pts = []
            for r in (g.r_near, g.r_far):
                angs = np.linspace(yaw - g.hfov / 2, yaw + g.hfov / 2, 13)
                arc = [Point(x=x + r * math.cos(a), y=y + r * math.sin(a), z=0.05) for a in angs]
                for p0, p1 in zip(arc, arc[1:]):
                    pts += [p0, p1]
            for a in (yaw - g.hfov / 2, yaw + g.hfov / 2):
                pts += [Point(x=x, y=y, z=0.05),
                        Point(x=x + g.r_far * math.cos(a), y=y + g.r_far * math.sin(a), z=0.05)]
            fov.points = pts
            arr.markers.append(fov)
        self.pub_cov_viz.publish(arr)

    # ---------- 저장 ----------
    def save(self, final):
        st = self.grid.stats()
        self.get_logger().info(
            f"[coverage] {self.mission.elapsed():.0f}s 벽 {st['wall']}칸: "
            f"가까이(≤{self.grid.r_near:.1f}m) {st['near']:.0%}, 멀리(≤{self.grid.r_far:.1f}m) {st['far']:.0%}")
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            # n_markers 0: 개수 제한 없음 -> 확정된 것만 보고 (미확정으로 채우지 않음)
            rep = self.book.report(n_max=self.n_markers)
            for r in rep:
                r['t_found'] = self.mission.found_t.get(r['id'])
            with open(os.path.join(self.output_dir, 'markers.csv'), 'w') as f:
                f.write('id,x,y,t_found_s\n')
                for r in rep:
                    tf = '' if r['t_found'] is None else f"{r['t_found']:.1f}"
                    f.write(f"{r['id']},{r['x']:.3f},{r['y']:.3f},{tf}\n")
            with open(os.path.join(self.output_dir, 'markers_detail.json'), 'w') as f:
                json.dump({'elapsed': self.mission.elapsed(), 'final': final,
                           'reason': self.mission.reason, 'markers': rep}, f,
                          ensure_ascii=False, indent=2)
            self.save_map(os.path.join(self.output_dir, 'map'))
            self.save_coverage(os.path.join(self.output_dir, 'coverage'))
            if final:
                self.get_logger().info(
                    f'저장 완료: {self.output_dir} (markers.csv, map.pgm, map.yaml)')
                for r in rep:
                    self.get_logger().info(
                        f"  ID {r['id']}: x={r['x']:.2f}, y={r['y']:.2f}"
                        + ('' if r['t_found'] is None else f", 찾은 시간 {r['t_found']:.0f}s")
                        + ('' if r['confirmed'] else '  (미확정)'))
        except Exception as e:
            self.get_logger().error(f'저장 실패: {e}')

    def save_coverage(self, base):
        """분석용: 벽 셀별 최소 관측 거리 + 로봇 궤적(npz)과 그림(png).
        png: 검정=벽(빨강 안 봄, 노랑 멀리서만, 초록 가까이서), 회색=빈 곳, 파랑 선=궤적"""
        g = self.grid
        traj = np.array(self._traj, np.float32).reshape(-1, 4)
        np.savez_compressed(base + '.npz', best_dist=g.best_dist, cls=g.cls, minor=g.minor,
                            res=g.res, xmin=g.xmin, ymin=g.ymin, traj=traj,
                            r_near=g.r_near, r_far=g.r_far)
        img = np.full((g.H, g.W, 3), 255, np.uint8)
        img[g.cls == FREE] = (225, 225, 225)
        wall = (g.cls == OCC) & ~g.minor
        bd = g.best_dist
        img[wall] = (0, 0, 230)
        img[wall & (bd <= g.r_far)] = (0, 200, 230)
        img[wall & (bd <= g.r_near)] = (0, 170, 0)
        img[(g.cls == OCC) & g.minor] = (90, 90, 90)
        if len(traj) > 1:
            pts = np.stack([(traj[:, 1] - g.xmin) / g.res, (traj[:, 2] - g.ymin) / g.res], 1)
            cv2.polylines(img, [pts.astype(np.int32)], False, (230, 120, 0), 1)
        ys, xs = np.nonzero(g.cls != UNK)
        if len(xs):
            img = img[max(0, ys.min() - 10):ys.max() + 10, max(0, xs.min() - 10):xs.max() + 10]
        img = np.flipud(img)
        cv2.imwrite(base + '.png', cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))

    def save_map(self, base):
        msg = self.map_msg
        if msg is None:
            return
        d = np.asarray(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        img = np.full(d.shape, 205, np.uint8)
        img[(d >= 0) & (d <= 25)] = 254
        img[d >= 65] = 0
        img = np.flipud(img)
        with open(base + '.pgm', 'wb') as f:
            f.write(f'P5\n{img.shape[1]} {img.shape[0]}\n255\n'.encode())
            f.write(img.tobytes())
        o = msg.info.origin
        yaw = yaw_from_quat(o.orientation.x, o.orientation.y, o.orientation.z,
                            o.orientation.w)
        with open(base + '.yaml', 'w') as f:
            f.write(f'image: {os.path.basename(base)}.pgm\nmode: trinary\n'
                    f'resolution: {msg.info.resolution}\n'
                    f'origin: [{o.position.x}, {o.position.y}, {yaw}]\n'
                    'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')


def main():
    # 기본 SIGINT 처리기는 Ctrl+C 즉시 ROS 컨텍스트를 닫아 버려서 Nav2 목표 취소를 보낼 수 없다
    # (이전 버전: 노드를 꺼도 로봇이 계속 움직임). 직접 처리해서 취소를 보낸 뒤 끝낸다.
    import signal
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.shutdown_safely()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
