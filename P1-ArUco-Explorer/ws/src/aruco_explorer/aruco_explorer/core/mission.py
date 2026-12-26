"""임무 상태 머신 (ROS 비의존). nav는 goto/spin/cancel/status를 가진 객체."""
import math
import time

import numpy as np

from .geometry import wrap

WAIT, SPIN, SEARCH, APPROACH, CONFIRM, DONE = (
    'WAIT', 'SPIN', 'SEARCH', 'APPROACH', 'CONFIRM', 'DONE')
HOLD = 'HOLD'      # 확정 직후 잠깐 멈춰서 위치용 관측 모으기


class Mission:
    def __init__(self, grid, book, nav, n_markers=3, time_limit=570.0,
                 confirm_time=4.0, stuck_time=15.0, replan_ratio=0.3,
                 replan_period=2.0, max_cov_omega=0.8, autosave_period=30.0,
                 initial_spin=True, clock=time.monotonic, log=print, on_save=None,
                 tabu_ok=45.0, tabu_fail=120.0, quick_fail=3.0,
                 escape_period=20.0, escape_bl_radius=1.0,
                 escape_bl_ttl=60.0, approach_timeout=40.0,
                 preempt_dist=0.4, preempt_yaw=0.6, preempt_gain=0.5,
                 glance_min=0.0, glance_radius=1.0,
                 clock_skew=None, clock_tol=0.15, retry_wait=3.0, on_confirm=None):
        self.grid, self.book, self.nav = grid, book, nav
        # 12/10: 로봇-노트북 시계 차이로 Nav2가 목표를 바로 버림 -> 갇힘으로 오해해 블랙리스트만 쌓였음.
        # clock_skew(): /scan 시각 지연[s] (모르면 None). clock_tol을 넘으면 실패를 기록하지 않고
        # retry_wait초 기다렸다 다시 시도한다. 갇힘이 60초에 3번 넘게 나와도 같은 처리.
        self.clock_skew, self.clock_tol, self.retry_wait = clock_skew, clock_tol, retry_wait
        self.on_confirm = on_confirm          # on_confirm(id, n_confirmed): 확정 알림 (소리)
        self._escape_times = []
        self._last_skew_log = -1e9
        self.n_retry = 0
        self.n_markers = n_markers
        self.found_t = {}            # ID -> 확정 시각 (시작 후 초)
        self.time_limit = time_limit
        self.confirm_time = confirm_time
        self.stuck_time = stuck_time
        self.replan_ratio = replan_ratio
        self.replan_period = replan_period
        self.max_cov_omega = max_cov_omega
        self.autosave_period = autosave_period
        self.initial_spin = initial_spin
        self.clock, self.log, self.on_save = clock, log, on_save
        # 최근 간 목표는 일정 시간 다시 고르지 않음 (도착: tabu_ok, 실패·정체: tabu_fail 초)
        self.tabu_ok, self.tabu_fail = tabu_ok, tabu_fail
        # 12/11: 이동 중 옆에 안 본 모서리 옆면이 glance_min칸 이상 보이면 잠깐 멈춰 돌아봄 (0=끔).
        # 돌아본 자리 glance_radius 안에서는 다시 하지 않음
        self.glance_min, self.glance_radius = glance_min, glance_radius
        self._glances = []
        self._last_glance_chk = 0.0
        self.n_glances = 0
        self.hold_time = 2.0
        self._t_hold = 0.0
        # 정지-출발 줄이기: 목표 preempt_dist 안에 들어왔고 (이미 목표 방향을 거의 보고 있거나
        # 목표 시야의 남은 이득이 처음의 preempt_gain 이하이면) 멈추지 않고 다음 목표를 바로 보냄
        self.preempt_dist, self.preempt_yaw, self.preempt_gain = preempt_dist, preempt_yaw, preempt_gain
        self._last_preempt = 0.0
        self.n_preempt = 0
        # 목표가 quick_fail초 안에 실패하는 일이 연속되면 갇힌 것으로 보고 주변을 블랙리스트.
        # 후진 동작은 없음 (12/10: 우리 로봇은 후진 불가)
        self.quick_fail = quick_fail
        self.escape_period = escape_period
        self.escape_bl_radius, self.escape_bl_ttl = escape_bl_radius, escape_bl_ttl
        self._confirmed_seen = set()
        self._spin_retries = 0
        self._spin_angle = 2.0 * math.pi
        # 대상 하나(한 라운드)에 쓰는 최대 시간 [s]. 넘으면 포기하고 탐색으로
        self.approach_timeout = approach_timeout
        self._approach_t0 = 0.0

        self.state = WAIT
        self.reason = ''
        self.t0 = None
        self.goal = None
        self.target = None
        self.blacklist = []          # (x, y, 만료 시각)
        self.sweeps = 0
        self._r_near0 = grid.r_near
        self._last = None            # (t, x, y, yaw)
        self._prog = None            # (t, x, y, yaw)
        self._last_save = 0.0
        self._last_replan = 0.0
        self._t_confirm = 0.0
        self._standoff_idx = 0
        self._bl_cleared = False
        self._last_exhaust_log = -1e9
        self._cooldown = 0.0         # 이 시각 전에는 새 목표를 보내지 않음
        self._none_since = None      # 계획 실패가 시작된 시각
        self.exhaust_delay = 3.0
        self._last_exhaust_spin = -1e9
        self._goal_t = 0.0           # 현재 목표를 보낸 시각
        self._fail_streak = 0        # 연속으로 금방 실패한 목표 수
        self._last_escape = -1e9
        self._last_turn = None       # (t, x, y) 마지막 제자리 회전
        self.n_turns = 0
        self.n_escapes = 0

    # ---------- 외부 인터페이스 ----------
    def start(self):
        if self.state != WAIT:
            return
        self.t0 = self.clock()
        self._last_save = self.t0
        if self.initial_spin and self.nav.spin(2.0 * math.pi):
            self._spin_angle, self._spin_retries = 2.0 * math.pi, 0
            self._set(SPIN)
        else:
            self._set(SEARCH)

    def elapsed(self):
        return 0.0 if self.t0 is None else self.clock() - self.t0

    def finish(self, reason):
        if self.state == DONE:
            return
        self.nav.cancel()
        self.reason = reason
        self._set(DONE)
        self.log(f'[mission] 종료: {reason}, {self.elapsed():.0f}s, '
                 f'확정 {len(self.book.confirmed())}개')
        if self.on_save:
            self.on_save(True)

    def tick(self, pose):
        if self.state in (WAIT, DONE) or pose is None:
            return
        now = self.clock()
        x, y, yaw = pose
        if self._last is not None and now > self._last[0]:
            omega = abs(wrap(yaw - self._last[3])) / (now - self._last[0])
        else:
            omega = 0.0
        self._last = (now, x, y, yaw)
        self.grid.note_position(x, y)
        if omega <= self.max_cov_omega and self.grid.has_map:
            self.grid.observe(x, y, yaw)
        if self._prog is None or math.hypot(x - self._prog[1], y - self._prog[2]) > 0.15 \
                or abs(wrap(yaw - self._prog[3])) > 0.3:
            self._prog = (now, x, y, yaw)

        if self.on_save and now - self._last_save >= self.autosave_period:
            self._last_save = now
            self.on_save(False)
        conf = self.book.confirmed()
        for i in conf:
            if i not in self._confirmed_seen:
                self._confirmed_seen.add(i)
                self.found_t[i] = round(self.elapsed(), 1)   # 찾는 데 걸린 시간 [s]
                p = self.book.position(i)
                tot = self.n_markers if self.n_markers > 0 else '?'
                self.log(f'[mission] ID {i} 확정 ({len(conf)}/{tot}) '
                         f'위치 ({p[0]:.2f}, {p[1]:.2f}), {self.elapsed():.0f}s')
                if self.on_confirm is not None:
                    try:
                        self.on_confirm(i, len(conf))
                    except Exception as e:       # 소리 실패가 임무를 멈추지 않게
                        self.log(f'[mission] 확정 알림 실패: {e}')
        if self.n_markers > 0 and len(conf) >= self.n_markers:   # 0이면 시간 끝까지 계속 찾음
            return self.finish('마커를 모두 찾음')
        if now - self.t0 >= self.time_limit:
            return self.finish('시간 한계')

        if self.state == SPIN:
            self._tick_spin(now)
        elif self.state == SEARCH:
            self._tick_search(now, pose)
        elif self.state == APPROACH:
            self._tick_approach(now, pose)
        elif self.state == CONFIRM:
            self._tick_confirm(now)
        elif self.state == HOLD:
            self._tick_hold(now)

    # ---------- 내부 ----------
    def _set(self, s):
        if s != self.state:
            self.log(f'[mission] {self.state} -> {s}')
        self.state = s
        self._prog = None

    def _stuck(self, now):
        return self._prog is not None and now - self._prog[0] > self.stuck_time

    def _tick_spin(self, now):
        st = self.nav.status()
        if st == 'rejected' and self._spin_retries < 8:
            # Nav2 행동 서버가 아직 활성화 전이면 회전 목표를 거부함 -> 2초 뒤 다시
            if now >= self._cooldown:
                if self._spin_retries == 0:
                    self.log('[mission] 회전 거부됨 (Nav2 준비 중) -> 재시도')
                self._spin_retries += 1
                self._cooldown = now + 2.0
                self.nav.spin(self._spin_angle)
            return
        if st == 'active' and self._stuck(now):
            self.nav.cancel()
            st = 'failed'
        if st != 'active':
            self._set(SEARCH)

    def _tick_search(self, now, pose):
        x, y, yaw = pose
        tgt = self.book.next_target((x, y)) if now >= self._cooldown else None
        if tgt is not None:
            # 재시도면 다른 접근 지점에서 본다 (같은 자리에서만 보면 '시점 하나뿐'으로 확정 보류됨)
            if self._begin_approach(tgt, pose, tgt.get('attempts', 0)):
                return
            self.book.mark_attempt(tgt)

        st = self.nav.status()
        if st == 'active' and self.goal is not None:
            if self._stuck(now):
                self.log('[mission] 정체 감지 -> 목표 취소, 비용 지도 비움')
                self.nav.cancel()
                clear = getattr(self.nav, 'clear_costmaps', None)
                if clear is not None:
                    clear()
                self._add_tabu(self.goal, now, self.tabu_fail)
                self._fail_streak += 1
                self.goal = None
            elif self._try_glance(now, x, y, yaw):
                pass
            elif self._try_preempt(now, x, y, yaw):
                pass
            elif now - self._last_replan > self.replan_period:
                self._last_replan = now
                g0 = self.goal.get('cam_gain', 0.0)
                if g0 > 0 and self.grid.gain_at(
                        self.goal['x'], self.goal['y'], self.goal['yaw']) < self.replan_ratio * g0:
                    self.nav.cancel()       # 가는 길에 이미 다 봤음
                    self.goal = None
            return
        if st == 'rejected':                 # Nav2가 목표를 안 받음: 잠시 뒤 재시도
            self.goal = None
            self._cooldown = now + 2.0
            self.nav.cancel()
            return
        if self.goal is not None:
            if st == 'succeeded':
                self._add_tabu(self.goal, now, self.tabu_ok)
                self._fail_streak = 0
            elif st == 'failed' and self._skew_bad(now):
                self._retry_later(now, '목표 실패')
            else:
                self._add_tabu(self.goal, now, self.tabu_fail)
                self.log(f"[mission] 목표 실패({st}) {now - self._goal_t:.0f}s 후, 현재 ({x:.2f}, {y:.2f})")
                if st == 'failed':
                    self._cooldown = now + 1.0   # 연속 실패로 목표를 난사하지 않게
                    if now - self._goal_t < self.quick_fail:
                        self._fail_streak += 1
            self.goal = None
        if now < self._cooldown:
            return
        if self._fail_streak >= 2 and now - self._last_escape > self.escape_period:
            self._escape(now, x, y)

        lt = self._last_turn
        allow_turn = lt is None or now - lt[0] > 8.0 or math.hypot(x - lt[1], y - lt[2]) > 0.3
        plan = self.grid.plan(x, y, yaw, self._tabu(now), allow_turn=allow_turn)
        if plan is None:
            # 일시적인 계획 실패(지도 갱신 중 등)로 기준을 바꾸지 않도록 잠시 기다림
            if self._none_since is None:
                self._none_since = now
            if now - self._none_since >= self.exhaust_delay:
                self._none_since = None
                self._exhausted(now)
            return
        self._none_since = None
        self._bl_cleared = False
        if plan.get('turn'):
            # 가까운 곳으로 조금 움직이는 대신 제자리에서 그 방향을 봄
            self._last_turn = (now, x, y)
            self.n_turns += 1
            if self.nav.spin(wrap(plan['yaw'] - yaw)):
                return self._set(SPIN)
        self._send_goal(plan, now, x, y)

    def _send_goal(self, plan, now, x, y, tag=''):
        self.goal = plan
        self._prog = None
        self._last_replan = now
        self._goal_t = now
        self._goal_from = (x, y)
        self.log(f"[mission] 목표{tag} ({plan['x']:.2f}, {plan['y']:.2f}) "
                 f"방향 {math.degrees(plan['yaw']):.0f}° 이득 {plan.get('gain', 0):.0f} "
                 f"카메라이득 {plan.get('cam_gain', 0):.0f} "
                 f"거리 {plan.get('dist', 0):.1f}m 현재 ({x:.2f}, {y:.2f})")
        self.nav.goto(plan['x'], plan['y'], plan['yaw'])

    def _try_glance(self, now, x, y, yaw):
        """지나가는 길 옆에 안 본 모서리 옆면이 있으면 목표를 멈추고 그쪽으로 돌아본다."""
        if self.glance_min <= 0 or now - self._last_glance_chk < 0.5:
            return False
        self._last_glance_chk = now
        if any(math.hypot(x - gx, y - gy) < self.glance_radius for gx, gy in self._glances):
            return False
        g = self.grid.glance(x, y, yaw)
        if g is None or g[1] < self.glance_min:
            return False
        self._glances.append((x, y))
        self.n_glances += 1
        dyaw = wrap(g[0] - yaw)
        self.log(f'[mission] 모서리 옆면 보기: {math.degrees(dyaw):+.0f}° 회전 '
                 f'(안 본 칸 {g[1]:.0f}), 현재 ({x:.2f}, {y:.2f})')
        self.nav.cancel()
        self.goal = None
        if self.nav.spin(dyaw):
            self._set(SPIN)
        return True

    def _try_preempt(self, now, x, y, yaw):
        """목표 근처에서 멈추지 않고 다음 목표로 바로 넘어감. 넘어갔으면 True."""
        g = self.goal
        if self.preempt_dist <= 0 or g is None or g.get('frontier') \
                or now - self._last_preempt < 0.5:
            return False
        if math.hypot(g['x'] - x, g['y'] - y) > self.preempt_dist:
            return False
        self._last_preempt = now
        facing = abs(wrap(g['yaw'] - yaw)) < self.preempt_yaw
        g0 = g.get('cam_gain', 0.0)
        mostly_seen = g0 > 0 and self.grid.gain_at(g['x'], g['y'], g['yaw']) < self.preempt_gain * g0
        if not (facing or mostly_seen):
            return False                     # 목표 방향을 아직 못 봄: 도착해서 돌아보게 둔다
        tabu = self._tabu(now) + [(g['x'], g['y'])]
        plan = self.grid.plan(x, y, yaw, tabu, allow_turn=False)
        if plan is None or plan.get('frontier'):
            return False
        self._add_tabu(g, now, self.tabu_ok)
        self._fail_streak = 0
        self.n_preempt += 1
        self._send_goal(plan, now, x, y, tag=' (이어서)')
        return True

    def _tabu(self, now):
        self.blacklist = [b for b in self.blacklist if b[2] > now]
        return [(b[0], b[1]) for b in self.blacklist]

    def _add_tabu(self, goal, now, ttl):
        self.blacklist.append((goal['x'], goal['y'], now + ttl))

    def _escape(self, now, x=0.0, y=0.0):
        """목표가 연달아 바로 실패함 = 장애물 사이에 갇힘.

        후진하지 않는다(로봇이 후진 불가). 주변 escape_bl_radius를 escape_bl_ttl초 블랙리스트에
        올리고 비용 지도를 비워 다른 목표를 고르게 한다. 후보가 없으면 grid.plan이 여유를
        cand_clearance_min으로 낮춰 다시 찾는다.
        """
        self._last_escape = now
        self._fail_streak = 0
        self._escape_times = [t for t in self._escape_times if now - t < 60.0] + [now]
        if self._skew_bad(now) or len(self._escape_times) > 3:
            # 진짜 갇힘보다 Nav2/시계 문제일 가능성이 큼: 블랙리스트를 늘리지 않고 재시도
            clear = getattr(self.nav, 'clear_costmaps', None)
            if clear is not None:
                clear()
            self._retry_later(now, f'갇힘 {len(self._escape_times)}회/60s')
            return
        self.n_escapes += 1
        r = self.escape_bl_radius
        pts = [(x, y)] + [(x + 0.6 * r * math.cos(a), y + 0.6 * r * math.sin(a))
                          for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        for px, py in pts:
            self.blacklist.append((px, py, now + self.escape_bl_ttl))
        clear = getattr(self.nav, 'clear_costmaps', None)
        if clear is not None:
            clear()
        self.log(f'[mission] 갇힘 감지 -> 반경 {r:.1f}m를 {self.escape_bl_ttl:.0f}초 '
                 f'블랙리스트, 비용 지도 비우고 다른 목표 탐색')

    def _skew_bad(self, now):
        if self.clock_skew is None:
            return False
        d = self.clock_skew()
        return d is not None and abs(d) > self.clock_tol

    def _retry_later(self, now, what):
        self.n_retry += 1
        self._fail_streak = 0
        self._cooldown = now + self.retry_wait
        if now - self._last_skew_log > 10.0:
            self._last_skew_log = now
            d = self.clock_skew() if self.clock_skew is not None else None
            ds = f'/scan 지연 {d:+.2f}s' if d is not None else '시계 정보 없음'
            self.log(f'[mission] {what}: Nav2/시계 문제 의심 ({ds}) -> 기록하지 않고 '
                     f'{self.retry_wait:.0f}초 후 재시도')

    def _exhausted(self, now):
        # 갈 곳이 없으면 먼저 제자리 회전으로 지도를 새로 채워 봄 (30초에 한 번)
        if now - self._last_exhaust_spin > 30.0 and self.nav.spin(2.0 * math.pi):
            self._last_exhaust_spin = now
            self.log('[mission] 갈 곳 없음 -> 제자리 회전으로 지도 갱신')
            return self._set(SPIN)
        if self.blacklist and not self._bl_cleared:
            self.blacklist.clear()
            self._bl_cleared = True
            return
        if self.grid.tighten():
            self.log(f'[mission] 남은 벽 없음 -> 근접 기준 {self.grid.r_near:.2f}m로 재탐색')
            self._bl_cleared = False
            return
        if now - self._last_exhaust_log > 5.0:
            self._last_exhaust_log = now
            self.sweeps += 1
            self.log(f'[mission] 전체 커버 완료 -> 커버리지 초기화 후 재순찰 #{self.sweeps}')
        self.grid.r_near = self._r_near0
        self.grid.reset_coverage()
        self.blacklist.clear()

    def _begin_approach(self, tgt, pose, skip):
        x, y, _ = pose
        df = self.grid.distance_field(x, y)
        so = self.grid.standoff(tgt['xy'], tgt['normal'], (x, y), dist_field=df, skip=skip)
        if so is None:
            return False
        if self.target is not tgt:
            self._approach_t0 = self.clock()
        self.target = tgt
        self._standoff_idx = skip
        self.goal = None
        self.nav.goto(so['x'], so['y'], so['yaw'])
        self._set(APPROACH)
        name = f"ID {tgt['id']}" if tgt['kind'] == 'marker' else '후보'
        self.log(f"[mission] {name} 접근: ({tgt['xy'][0]:.2f}, {tgt['xy'][1]:.2f})")
        return True

    def _refresh_target(self):
        """후보가 접근 중에 ID로 읽히면 마커 대상으로 전환. 확정되면 True."""
        t = self.target
        if t['kind'] == 'suspect':
            mid = self.book.marker_near(t['xy'])
            if mid is not None:
                self.book.suspects[t['index']]['rejected'] = True
                self.target = t = {'kind': 'marker', 'id': mid, 'xy': t['xy'],
                                   'normal': t['normal']}
        return t['kind'] == 'marker' and self.book.is_confirmed(t['id'])

    def _tick_approach(self, now, pose):
        if self._refresh_target():
            self.nav.cancel()
            self.log(f"[mission] ID {self.target['id']} 확정")
            # 위치는 멈춰서 본 관측으로: 잠깐(최대 hold_time) 멈춰서 관측을 모은다
            if self.book.still_count(self.target['id']) < self.book.still_min:
                self._t_hold = now
                return self._set(HOLD)
            return self._set(SEARCH)
        if now - self._approach_t0 > self.approach_timeout:
            self.nav.cancel()
            self.log(f'[mission] 접근 {self.approach_timeout:.0f}초 초과 -> 포기')
            self.book.mark_attempt(self.target)
            return self._set(SEARCH)
        st = self.nav.status()
        if st == 'active':
            if not self._stuck(now):
                return
            self.nav.cancel()
            st = 'failed'
        if st == 'succeeded':
            self._t_confirm = now
            # v9 (thkcs glimpse-verify): 서서 같은 장면만 보면 '시점 하나뿐'이라 확정이 안 됨 ->
            # 작게 좌우로 돌아 시점을 바꿈
            pan = getattr(self.book, 'verify_pan', 0.0)
            if pan:
                self.nav.spin(pan)
            return self._set(CONFIRM)
        if st == 'rejected':
            self._cooldown = now + 2.0
            self.nav.cancel()
            return self._set(SEARCH)
        if st == 'failed' and self._skew_bad(now):
            # 시계 문제로 실패: 접근 지점을 바꾸거나 시도 횟수를 쓰지 않고 잠시 뒤 같은 대상 재시도
            self._retry_later(now, '접근 실패')
            return self._set(SEARCH)
        if self._standoff_idx < 2 and self._begin_approach(
                self.target, pose, self._standoff_idx + 1):
            return
        self.book.mark_attempt(self.target)
        self._set(SEARCH)

    def _tick_hold(self, now):
        if self.book.still_count(self.target['id']) >= self.book.still_min \
                or now - self._t_hold > self.hold_time:
            return self._set(SEARCH)

    def _tick_confirm(self, now):
        if self._refresh_target():
            self.log(f"[mission] ID {self.target['id']} 확정")
            return self._set(SEARCH)
        if now - self._t_confirm > self.confirm_time:
            self.book.mark_attempt(self.target, reject=self.target['kind'] == 'suspect')
            why = (self.book.confirm_status(self.target['id'])[1]
                   if self.target['kind'] == 'marker' else 'ID 못 읽음')
            self.log(f'[mission] 확인 실패 ({why}) -> 탐색 복귀')
            self._set(SEARCH)
