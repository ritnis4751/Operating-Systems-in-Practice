#!/usr/bin/env python3
"""2D 시뮬레이터 화면 보기 (sim_test.py의 한 판을 그림으로).

  python3 test/sim_view.py                          # 스튜디오 + 실전 조건, 시드 0, 창으로 보기
  python3 test/sim_view.py --seed 3 --speed 20      # 20배속
  python3 test/sim_view.py --planner frontier_spin  # 비교용 frontier 탐색
  python3 test/sim_view.py --video run.mp4 --no-window   # 창 없이 영상 파일로 저장

창에서: q 종료, 스페이스 일시정지

색:
  회색 = 아직 모르는 곳, 흰색 = 빈 곳, 검은색 = 지도상 벽
  벽 커버리지: 빨강 = 카메라로 안 봄, 주황 = 멀리서만 봄, 초록 = 가까이서 봄, 보라 = 작은 장애물(다리 등)
  노란 부채꼴 = 카메라 시야, 파란 선 = 지나온 길, 하늘색 X = 현재 목표
  마커: 파란 테두리 = 아직 못 찾음, 주황 = ID 읽힘(미확정), 초록 = 확정 / 노란 점 = ID 없는 후보
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--room', nargs=2, type=float, default=(20.2, 11.4))
    ap.add_argument('--small', action='store_true', help='기본 12x8m 방')
    ap.add_argument('--clean', action='store_true', help='다리·사람·깜빡임 없이')
    ap.add_argument('--planner', default='nbv', choices=['nbv', 'frontier', 'frontier_spin'])
    ap.add_argument('--sizes', default='0.10,0.14,0.18')
    ap.add_argument('--jerky', action='store_true', help='옛 이동 방식(칸마다 멈춰 회전)')
    ap.add_argument('--speed', type=float, default=10.0, help='배속 (0이면 최대 속도)')
    ap.add_argument('--video', help='mp4로 저장할 경로')
    ap.add_argument('--no-window', action='store_true')
    a = ap.parse_args()

    os.environ['SIM_PLANNER'] = a.planner
    os.environ['SIM_SIZES'] = a.sizes
    os.environ['SIM_SMOOTH'] = '0' if a.jerky else '1'
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cv2
    import numpy as np
    import sim_test as S
    from aruco_explorer.core.grid import FREE, OCC, OUT, UNK

    state = {'idx': None, 'trail': [], 'writer': None, 'paused': False, 'last': time.time()}

    def setup(truth, grid):
        H, W = truth.H, truth.W
        cx, cy = truth.c2w(np.arange(H), np.arange(W))
        gj = np.floor((cx - grid.xmin) / grid.res).astype(int)
        gi = np.floor((cy - grid.ymin) / grid.res).astype(int)
        okj = (gj >= 0) & (gj < grid.W)
        oki = (gi >= 0) & (gi < grid.H)
        state['idx'] = (np.clip(gi, 0, grid.H - 1), np.clip(gj, 0, grid.W - 1), oki, okj)
        state['scale'] = max(2, min(6, int(1400 / W)))
        state['top'] = 60

    def to_px(truth, x, y):
        s = state['scale']
        j = (x - truth.xmin) / truth.res
        i = (y - truth.ymin) / truth.res
        return int(j * s), int((truth.H - i) * s) + state['top']   # 위쪽이 +y

    def draw(t, truth, grid, nav, markers, book, mission):
        if state['idx'] is None:
            setup(truth, grid)
        gi, gj, oki, okj = state['idx']
        cls = grid.cls[np.ix_(gi, gj)]
        cls[~oki, :] = UNK
        cls[:, ~okj] = UNK
        bd = grid.best_dist[np.ix_(gi, gj)]
        minor = grid.minor[np.ix_(gi, gj)] if hasattr(grid, 'minor') else np.zeros(cls.shape, bool)
        img = np.full(cls.shape + (3,), 150, np.uint8)
        img[cls == FREE] = (238, 238, 238)
        img[cls == OUT] = (70, 70, 70)
        occ = cls == OCC
        img[occ] = (40, 40, 40)
        img[occ & (bd > grid.r_far)] = (60, 60, 225)
        img[occ & (bd <= grid.r_far)] = (0, 165, 255)
        img[occ & (bd <= grid.r_near)] = (60, 175, 60)
        img[occ & minor] = (200, 80, 200)
        img = np.flipud(img)
        s = state['scale']
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        canvas = np.full((img.shape[0] + state['top'], img.shape[1], 3), 255, np.uint8)
        canvas[state['top']:] = img
        x, y, yaw = nav.pose
        # 카메라 시야
        fov = canvas.copy()
        pts = [to_px(truth, x, y)]
        for k in range(21):
            a_ = yaw - grid.hfov / 2 + grid.hfov * k / 20
            pts.append(to_px(truth, x + grid.r_far * math.cos(a_), y + grid.r_far * math.sin(a_)))
        cv2.fillPoly(fov, [np.array(pts, np.int32)], (0, 230, 255))
        canvas = cv2.addWeighted(fov, 0.25, canvas, 0.75, 0)
        # 지나온 길
        state['trail'].append(to_px(truth, x, y))
        if len(state['trail']) > 1:
            cv2.polylines(canvas, [np.array(state['trail'], np.int32)], False, (200, 120, 0), 1)
        # 목표
        g = mission.goal
        if g is not None:
            gx, gy = to_px(truth, g['x'], g['y'])
            cv2.drawMarker(canvas, (gx, gy), (230, 200, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
        # 후보
        for sp in book.active_suspects():
            cv2.circle(canvas, to_px(truth, *sp['xy']), 4, (0, 220, 255), -1)
        # 마커 (정답 위치)
        conf = set(book.confirmed())
        tent = set(book.tentative())
        for m in markers:
            px, py = to_px(truth, *m['xy'])
            h = max(4, int(m['size'] / truth.res * s / 2) + 2)
            if m['id'] in conf:
                cv2.rectangle(canvas, (px - h, py - h), (px + h, py + h), (40, 170, 40), -1)
            else:
                col = (0, 140, 255) if m['id'] in tent else (200, 60, 0)
                cv2.rectangle(canvas, (px - h, py - h), (px + h, py + h), col, 2)
            cv2.putText(canvas, f"{m['size'] * 100:.0f}cm", (px + h + 2, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 40, 0), 1, cv2.LINE_AA)
        # 로봇
        rp = to_px(truth, x, y)
        cv2.circle(canvas, rp, max(3, int(0.17 / truth.res * s)), (180, 90, 0), -1)
        hp = to_px(truth, x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw))
        cv2.line(canvas, rp, hp, (255, 255, 255), 2)
        # 글자
        st = grid.stats()
        txt = (f"t={t:5.0f}s  state={mission.state:8s}  found {len(conf)}/3  "
               f"path {nav.path_len:4.0f}m  wall seen far {st['far']:.0%} near {st['near']:.0%}  "
               f"[{a.planner}, seed {a.seed}]")
        cv2.putText(canvas, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, 'red=unseen wall  orange=seen far  green=seen near  purple=small obstacle  '
                    'yellow=camera  blue box=marker(not found)  green box=confirmed',
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        if a.video:
            if state['writer'] is None:
                hgt, wid = canvas.shape[:2]
                state['writer'] = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*'mp4v'),
                                                  30, (wid - wid % 2, hgt - hgt % 2))
            if int(round(t / S.DT)) % 2 == 0:
                hgt, wid = canvas.shape[:2]
                state['writer'].write(canvas[:hgt - hgt % 2, :wid - wid % 2])
        state['canvas'] = canvas
        if not a.no_window:
            cv2.imshow('aruco_explorer sim', canvas)
            if a.speed > 0:
                wait = S.DT / a.speed - (time.time() - state['last'])
                if wait > 0:
                    time.sleep(wait)
            state['last'] = time.time()
            while True:
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    return False
                if k == ord(' '):
                    state['paused'] = not state['paused']
                if not state['paused']:
                    break
                time.sleep(0.05)
        return True

    room = None if a.small else tuple(a.room)
    r = S.run(a.seed, room=room, clutter=not a.clean, people=not a.clean,
              flick=not a.clean, frame_cb=draw)
    print(f"결과: {r['found']}/3, {r['time']:.0f}s, 이동 {r['path']:.0f}m ({r['reason']})")
    if state['writer'] is not None:
        state['writer'].release()
        print(f'영상 저장: {a.video}')
    if not a.no_window and 'canvas' in state:
        print('창에서 아무 키나 누르면 닫힘')
        cv2.imshow('aruco_explorer sim', state['canvas'])
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
