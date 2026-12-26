#!/usr/bin/env python3
"""알고리즘 설명 PDF 생성 (matplotlib만 사용, 한글 = Noto Sans CJK).

  python3 docs/make_algorithm_pdf.py      ->  docs/ArUco_Explorer_알고리즘.pdf
검증 결과 절은 out/ 폴더의 최신 결과 파일을 읽어서 채운다.
"""
import glob
import os
import re
import unicodedata

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager as fm             # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages   # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'ArUco_Explorer_알고리즘.pdf')

for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NotoSansCJK-Bold' in f:
        fm.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['pdf.fonttype'] = 42

W, H = 8.27, 11.69            # A4 [in]
ML, MR, MT, MB = 0.75, 0.75, 0.8, 0.8
TW = W - ML - MR
INK, SUB, ACC, LIGHT = '#1f2328', '#57606a', '#0b5cad', '#eef3f9'


def text_w(s, size):
    """대략적인 글자 폭 [in]."""
    w = 0.0
    for ch in s:
        if unicodedata.east_asian_width(ch) in ('W', 'F'):
            w += 1.0
        elif ch == ' ':
            w += 0.32
        else:
            w += 0.56
    return w * size / 72.0


def wrap(s, size, width):
    lines = []
    for para in s.split('\n'):
        cur = ''
        for tok in re.findall(r'\S+\s*', para) or ['']:
            if text_w(cur + tok.rstrip(), size) <= width or not cur:
                if text_w(tok, size) > width and not cur:     # 긴 한글 덩어리는 글자 단위로
                    for ch in tok:
                        if text_w(cur + ch, size) > width:
                            lines.append(cur)
                            cur = ''
                        cur += ch
                else:
                    cur += tok
            else:
                lines.append(cur.rstrip())
                cur = tok
        lines.append(cur.rstrip())
    return lines


class Doc:
    def __init__(self, path):
        self.pdf = PdfPages(path)
        self.page = 0
        self.fig = None
        self.new_page()

    def new_page(self):
        if self.fig is not None:
            self._footer()
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(W, H))
        self.page += 1
        self.y = H - MT

    def _footer(self):
        self.fig.text(W / 2 / W, 0.4 / H, f'ArUco Explorer 알고리즘 · {self.page}',
                      ha='center', fontsize=8, color=SUB)

    def need(self, h):
        if self.y - h < MB:
            self.new_page()

    def t(self, x, y, s, **kw):
        self.fig.text(x / W, y / H, s, va='top', **kw)

    def title(self, s, sub):
        self.t(ML, self.y, s, fontsize=22, weight='bold', color=INK)
        self.y -= 0.5
        self.p(sub, size=10, color=SUB)
        self.y -= 0.2

    def h1(self, s):
        self.need(0.9)
        self.y -= 0.12
        self.t(ML, self.y, s, fontsize=15, weight='bold', color=ACC)
        self.y -= 0.3
        self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [self.y / H] * 2,
                                       color=ACC, lw=0.8))
        self.y -= 0.15

    def h2(self, s):
        self.need(0.6)
        self.y -= 0.05
        self.t(ML, self.y, s, fontsize=11.5, weight='bold', color=INK)
        self.y -= 0.28

    def p(self, s, size=9.5, indent=0.0, color=INK, lh=1.5):
        for ln in wrap(s, size, TW - indent):
            self.need(size * lh / 72)
            self.t(ML + indent, self.y, ln, fontsize=size, color=color)
            self.y -= size * lh / 72
        self.y -= 0.06

    def bul(self, items, size=9.5):
        for it in items:
            sub = it.startswith('  ')
            ind = 0.42 if sub else 0.18
            lines = wrap(it.strip(), size, TW - ind - 0.05)
            for k, ln in enumerate(lines):
                self.need(size * 1.5 / 72)
                if k == 0:
                    self.t(ML + ind - 0.14, self.y, '–' if sub else '•', fontsize=size, color=SUB)
                self.t(ML + ind, self.y, ln, fontsize=size, color=INK)
                self.y -= size * 1.5 / 72
        self.y -= 0.06

    def box(self, s, size=9.0):
        lines = wrap(s, size, TW - 0.3)
        h = len(lines) * size * 1.55 / 72 + 0.2
        self.need(h)
        self.fig.add_artist(FancyBboxPatch(
            (ML / W, (self.y - h) / H), TW / W, h / H, boxstyle='round,pad=0,rounding_size=0.004',
            fc=LIGHT, ec='#c9d7e8', lw=0.6, transform=self.fig.transFigure))
        yy = self.y - 0.1
        for ln in lines:
            self.t(ML + 0.15, yy, ln[2:] if ln.startswith('$ ') else ln, fontsize=size,
                   color=INK)
            yy -= size * 1.55 / 72
        self.y -= h + 0.12

    def table(self, header, rows, cols, size=8.5):
        cw = [c * TW for c in cols]
        def row_h(r):
            return max(len(wrap(str(c), size, w - 0.12)) for c, w in zip(r, cw)) * size * 1.45 / 72 + 0.08
        for k, r in enumerate([header] + rows):
            h = row_h(r)
            if self.y - h < MB:
                self.new_page()
            x = ML
            if k == 0:
                self.fig.add_artist(plt.Rectangle((ML / W, (self.y - h) / H), TW / W, h / H,
                                                  fc='#dde7f3', ec='none',
                                                  transform=self.fig.transFigure))
            for c, w in zip(r, cw):
                yy = self.y - 0.04
                for ln in wrap(str(c), size, w - 0.12):
                    self.t(x + 0.06, yy, ln, fontsize=size, color=INK,
                           weight='bold' if k == 0 else 'normal')
                    yy -= size * 1.45 / 72
                x += w
            self.y -= h
            self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [self.y / H] * 2,
                                           color='#d0d7de', lw=0.5))
        self.y -= 0.15

    def diagram(self, h, draw):
        self.need(h)
        ax = self.fig.add_axes([ML / W, (self.y - h) / H, TW / W, h / H])
        ax.set_xlim(0, TW)
        ax.set_ylim(0, h)
        ax.axis('off')
        draw(ax)
        self.y -= h + 0.15

    def close(self):
        self._footer()
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.pdf.close()


def node(ax, x, y, w, h, s, fc='#ffffff', ec=ACC, size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle='round,pad=0.02,rounding_size=0.06',
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x, y, s, ha='center', va='center', fontsize=size, color=INK,
            weight='bold' if bold else 'normal', linespacing=1.3)


def arrow(ax, a, b, s='', rad=0.0, size=7.5, color=SUB, off=(0, 0.08)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=0.9,
                                 color=color, connectionstyle=f'arc3,rad={rad}',
                                 shrinkA=2, shrinkB=2))
    if s:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], s, ha='center',
                va='bottom', fontsize=size, color=SUB)


def draw_arch(ax):
    node(ax, 0.75, 2.75, 1.3, 0.45, 'OAK-D 카메라\n/oakd/rgb/preview', fc='#f6f8fa', ec=SUB)
    node(ax, 0.75, 1.95, 1.3, 0.45, 'RPLIDAR\n/scan', fc='#f6f8fa', ec=SUB)
    node(ax, 0.75, 1.15, 1.3, 0.45, 'Create3\n/odom, TF', fc='#f6f8fa', ec=SUB)
    node(ax, 2.75, 1.55, 1.35, 0.5, 'SLAM Toolbox\n/map, TF map→odom', fc='#f6f8fa', ec=SUB)
    node(ax, 2.75, 0.45, 1.35, 0.5, 'Nav2\n이동·회전·후진', fc='#f6f8fa', ec=SUB)
    node(ax, 4.6, 2.55, 1.55, 0.6, 'aruco_detector\n검출 + LiDAR 위치\n+ 평면 검사', bold=True)
    node(ax, 4.6, 1.2, 1.55, 0.6, 'aruco_mission\n확정 판정 + NBV 탐색\n+ 상태 머신', bold=True)
    node(ax, 6.2, 2.55, 0.9, 0.45, 'RViz', fc='#f6f8fa', ec=SUB)
    node(ax, 6.2, 1.2, 0.9, 0.6, '결과 파일\nmarkers.csv\nmap.pgm/yaml', fc='#f6f8fa', ec=SUB, size=7.5)
    arrow(ax, (1.4, 2.75), (3.82, 2.65), '영상')
    arrow(ax, (1.4, 1.95), (3.82, 2.45), 'scan', off=(0.3, -0.02))
    arrow(ax, (1.4, 1.95), (2.07, 1.65))
    arrow(ax, (1.4, 1.15), (2.07, 1.45))
    arrow(ax, (4.6, 2.25), (4.6, 1.5), '/aruco/observations', off=(-0.62, -0.05))
    arrow(ax, (3.43, 1.45), (3.82, 1.25), '/map', off=(0, 0.02))
    arrow(ax, (3.82, 1.0), (3.43, 0.55), '목표', off=(0.15, -0.12))
    arrow(ax, (5.38, 1.35), (5.75, 2.4), '마커·커버리지', off=(0.55, -0.15))
    arrow(ax, (5.38, 1.2), (5.75, 1.2))


def draw_states(ax):
    P = {'WAIT': (0.62, 1.9), 'SPIN': (1.85, 1.9), 'SEARCH': (3.4, 1.9),
         'APPROACH': (5.0, 2.55), 'CONFIRM': (5.0, 1.25), 'DONE': (3.4, 0.4)}
    lab = {'WAIT': 'WAIT\n준비 대기', 'SPIN': 'SPIN\n360° 회전', 'SEARCH': 'SEARCH\nNBV 탐색',
           'APPROACH': 'APPROACH\n마커 정면 접근', 'CONFIRM': 'CONFIRM\n4초 확인',
           'DONE': 'DONE\n목표 취소 + 저장'}
    for k, (x, y) in P.items():
        node(ax, x, y, 1.15 if k != 'APPROACH' else 1.3, 0.55, lab[k],
             fc='#fff4e5' if k == 'DONE' else '#ffffff', bold=False)
    arrow(ax, (1.2, 1.9), (1.27, 1.9))
    ax.text(1.2, 2.25, 'start / 준비 완료', ha='center', fontsize=7, color=SUB)
    arrow(ax, (2.43, 1.9), (2.82, 1.9), '완료')
    arrow(ax, (3.95, 2.1), (4.35, 2.5), '미확정 마커\n(3회 관측)', off=(-0.3, 0.05))
    arrow(ax, (5.0, 2.27), (5.0, 1.53), '도착', off=(0.25, -0.05))
    arrow(ax, (4.43, 1.25), (3.95, 1.7), '확정/실패', off=(0.45, -0.1))
    arrow(ax, (3.4, 1.62), (3.4, 0.68), '3개 확정 · 570초\n· stop · Ctrl+C', off=(-0.62, -0.15))
    ax.add_patch(FancyArrowPatch((3.1, 2.17), (2.15, 2.17), arrowstyle='-|>', mutation_scale=9,
                                 lw=0.9, color=SUB, connectionstyle='arc3,rad=-0.5'))
    ax.text(2.62, 2.62, '가까운 목표 → 제자리 회전\n후진(최대 3회)', ha='center', fontsize=7,
            color=SUB)


def draw_detect(ax):
    xs = [0.5, 1.6, 2.7, 3.8, 4.9, 6.0]
    labs = ['영상\n(10 fps 상한)', '3중 검출\n원본·CLAHE·2배', 'ID 필터\n≥10px, ECR 0.3',
            '광선 → LiDAR\n교차점 = 위치', '크기 추정\n2~60cm', '평면 검사\nflat 표시']
    for x, s in zip(xs, labs):
        node(ax, x, 0.55, 0.98, 0.62, s, size=7.8)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + 0.49, 0.55), (b - 0.49, 0.55))


def draw_confirm(ax):
    labs = ['① 1.5m 안 · 뒤가 평면인\n관측 5개 (단순 ID 10개)', '② 서로 다른 시점\n간격 0.2m 또는 10°',
            '③ 크기 일정\n(p90−p10)/중앙값 ≤ 0.5', '④ 같은 자리에\n다른 ID 없음 (20%)',
            '⑤ 같은 ID가\n1m 밖에서 안 읽힘']
    for k, s in enumerate(labs):
        x = 0.62 + k * 1.3
        node(ax, x, 0.55, 1.18, 0.7, s, size=7.3)
        if k:
            arrow(ax, (x - 0.71, 0.55), (x - 0.59, 0.55))
    ax.text(TW - 0.02, 0.05, '모두 통과 → 확정 (초록) / 하나라도 실패 → 보류 (주황, 이유는 /aruco/state)',
            ha='right', fontsize=7.5, color=ACC)


def latest(pattern):
    fs = sorted(glob.glob(pattern), key=os.path.getmtime)
    return fs[-1] if fs else None


def build():
    d = Doc(OUT)
    d.title('ArUco Explorer 알고리즘', 'TurtleBot4 · ArUco 마커 3개 자율 탐색 · 운영체제 기말 프로젝트 3조 · '
            '2026-12-10 v8 (리허설 버전: 각도 반영 판독 거리, 시간 점수, 미리 다음 목표, 정지 관측 위치, 상자 마저 보기)')

    d.h1('1. 목표와 설계 원칙')
    d.p('스튜디오(약 20.2 × 11.4 m)를 자율 주행하며 SLAM 지도를 만들고, ArUco 마커(DICT_ARUCO_ORIGINAL, '
        'ID·크기 비공개, 최소 약 10cm) 3개를 찾아 ID와 map 좌표를 지도에 표시한다. 제한 10분, 충돌·수동 개입은 감점.')
    d.bul(['틀린 ID를 확정하지 않는다: 오검출 하나가 인식·지도 점수를 잃게 하고, "3개 다 찾음"으로 착각해 일찍 멈추면 '
           '시간 점수(25점)까지 잃는다. 그래서 속도보다 확정 기준이 우선이다.',
           '마커에 실제로 다가간다: 확정에 쓰는 관측은 1.5m 안에서 본 것만 인정한다. 확정됐다면 로봇이 이미 '
           '채점 기준(2m) 안에 들어간 것이다.',
           '마커 크기를 몰라도 위치를 구한다: 카메라 광선과 LiDAR 점의 교차점을 위치로 쓴다. 크기가 필요한 PnP는 쓰지 않는다.',
           '시간이 가장 비싼 자원이다: 목표 점수를 "이득 ÷ 걸리는 시간"으로 매기고, 도착 직전에 다음 목표를 미리 보낸다.',
           '지도 점수는 SLAM 지도 기준이다: 가제보에서 실제 좌표 대비 오차 대부분은 지도 전체가 1~3° 돌아간 것이었고, '
           '지도 기준 오차는 4~17cm였다.',
           '시작 위치·방향을 모른다고 가정한다. 지오펜스는 지나간 모든 지점에서 스튜디오 대각선 + 1m 안쪽만 남긴다. '
           '시험장에는 도킹 스테이션이 없으므로 undock 없이 바로 출발한다.'])

    d.h1('2. 시스템 구성')
    d.diagram(3.1, draw_arch)
    d.table(['노드', '입력', '출력', '하는 일'], [
        ['aruco_detector', '영상, camera_info, /scan, TF', '/aruco/observations (JSON), /aruco/debug_image',
         '마커 검출, map 좌표 계산, 크기 추정, 평면 검사, 정지 여부(still) 표시'],
        ['aruco_mission', '/map, /aruco/observations, TF', 'Nav2 목표, /aruco/markers, /aruco/coverage, '
         'RViz 남은 시간 표시, 결과 파일', '확정 판정, 커버리지 기록, NBV 목표 선택, 접근, 탈출, 저장'],
        ['SLAM Toolbox, Nav2', '(기존 패키지)', '/map, TF / 이동', '지도 원점 = 시작 위치. 매 실행 새로 시작. '
         'MPPI, 팽창 반경 0.25m'],
    ], [0.18, 0.26, 0.28, 0.28])

    d.h1('3. 임무 상태 머신')
    d.diagram(3.0, draw_states)
    d.bul(['WAIT: /map, TF, Nav2가 준비되면 자동 출발(auto_start). robot_run.sh --wait이면 Enter를 눌러 출발.',
           'SPIN: 시작 직후 360° 회전으로 주변 지도와 커버리지를 채운다.',
           'SEARCH: 0.2초마다 다음 관측 지점을 고른다(6절). 미확정 마커(3회 이상 관측)나 의심 사각형이 있으면 APPROACH로 간다.',
           'APPROACH → CONFIRM: 마커 정면 1.0m(실패하면 0.8 → 1.2 → 0.6 → 1.5m)로 가서 4초 동안 관측한다. '
           '대상마다 최대 2번 시도한다.',
           'HOLD (v7): 접근 중 확정됐는데 멈춰서 본 관측이 3개 미만이면 최대 2초 멈춰 정지 관측을 모은 뒤 진행한다.',
           'DONE: 3개가 확정되거나, 570초가 지나거나, stop 서비스나 Ctrl+C가 오면 종료한다. '
           'Nav2 목표를 취소한 뒤 결과를 저장한다.'])

    d.h1('4. 마커 검출과 위치 계산 (aruco_detector)')
    d.diagram(1.15, draw_detect)
    d.h2('4.1 검출')
    d.bul(['한 프레임을 세 번 검출해 합친다: 원본, CLAHE 대비 보정, 2배 확대. 작고 흐린 마커를 잡기 위해서다.',
           'errorCorrectionRate 0.3 (기본 0.6): 문틀·모니터 테두리를 ID 0으로 오독해 확정까지 한 일이 있어 비트 오류를 적게 허용한다.',
           '화면에서 한 변이 10px보다 작은 ID는 버린다.',
           'ID는 못 읽었지만 ArUco처럼 생긴 사각형은 "의심 후보"로 보내 접근 대상으로 쓴다.'])
    d.h2('4.2 위치: 카메라 광선과 LiDAR의 교차')
    d.p('마커 중심 픽셀을 왜곡 보정한 뒤 map 좌표의 수평 광선으로 바꾼다. 이 광선 근처(허용 폭 5cm + 1.5%×거리)에 있는 '
        'LiDAR 점 중 가장 가까운 무리의 중앙값을 마커 위치로 잡는다. 같은 시각의 스캔(±0.25초)과 TF를 쓴다.')
    d.box('$ 크기 = 한 변[px] × 3D 거리 / fx      (2cm ~ 60cm 밖이면 버림)\n'
          '$ 벽 법선 = 교차점 주변 30cm LiDAR 점의 주성분 (접근 방향 계산에 사용)\n'
          '$ still = 프레임 간 카메라 이동 < 0.03 m/s 이고 회전 < 0.05 rad/s')
    d.p('움직이면서 찍은 관측은 영상·스캔·TF 시각 차 때문에 위치가 밀린다. 그래서 각 관측에 still 표시를 붙이고, '
        '위치 계산은 정지 관측을 우선 쓴다(5절).')
    d.h2('4.3 평면 검사')
    d.p('진짜 마커 뒤에는 LiDAR로 마커 폭 이상의 직선이 보여야 한다. 아래 세 조건을 모두 만족하면 flat=true를 붙인다. '
        '의자·책상 다리, 사람 다리, 모니터처럼 바닥에 닿지 않는 물체를 거른다.')
    d.bul(['직선 방향 길이 ≥ 0.8 × 추정 크기', '직선 잔차 RMS ≤ 2.5cm',
           '점 사이 최대 빈틈 ≤ max(6cm, 0.3 × 크기)'])

    d.h1('5. 확정 판정 (MarkerBook)')
    d.p('관측은 ID별로 누적된다. 3회 이상 관측되고 위치가 있으면 "미확정"(주황)으로 등록하고, 아래 다섯 조건을 모두 '
        '통과해야 "확정"(초록)이 된다. 확정된 수가 3이 되면 즉시 종료한다.')
    d.diagram(1.15, draw_confirm)
    d.bul(['확정 조건은 모든 관측(움직이며 본 것 포함)으로 판정한다. 위치만 정지 관측을 우선 쓴다 '
           '(v7.1: 정지 관측만으로 판정했더니 HOLD 뒤 확정이 풀려 다시 접근하던 문제를 고침).',
           '위치 = 1.5m 안 관측(정지 관측이 3개 이상이면 정지 관측만) 중 중앙값에서 0.5m 안 점들의 중앙값.',
           '단순 무늬 ID(0, 341, 682, 1023)는 관측 수 기준을 2배로 한다. 충돌하는 ID는 소수 쪽만 보류한다.',
           '결과 파일에는 확정 마커를 먼저 쓰고, 3개가 안 되면 평면 검사를 한 번이라도 통과한 미확정 마커로 채운다.'])

    d.h1('6. 탐색: 카메라 커버리지 기반 NBV')
    d.h2('6.1 커버리지 기록 ("봤다"의 기준)')
    d.bul(['SLAM 지도를 5cm 격자로 다시 샘플링한다. 벽 셀마다 "카메라로 본 최소 거리"를 기록한다.',
           '등급: 안 봄(빨강) → 멀리서 봄(r_near 1.5m ~ r_far 3.0m) → 가까이서 봄(≤ r_near).',
           '각도 반영: 비스듬히 볼수록 판독 거리가 줄어든다. 유효 거리 = r × cos(입사각)^0.5, 입사각 70° 이내만 인정. '
           '회전 속도 0.8 rad/s 이상이면 기록하지 않는다(번짐).',
           '상자 꼭짓점 규칙: 꼭짓점 셀은 대각선 방향 ±35° 안에서 본 것만 인정한다. 꼭짓점에 비스듬히 붙은 마커를 '
           '옆면만 보고 "봤다"고 처리하던 문제를 막는다.',
           '이웃 전파: 본 벽 셀의 바로 옆 벽 셀(이쪽을 향한 것)도 봤다로 친다. SLAM이 벽을 두 칸 두께로 그려 안쪽 칸이 '
           '빨강으로 남던 문제를 막는다.',
           '작은 장애물(가장 긴 변 < 20cm)은 벽으로 보지 않고, 후보 지점은 이들에게서 0.35m 이상 떨어뜨린다(다리 사이 갇힘 방지).'])
    d.h2('6.2 다음 관측 지점 선택')
    d.p('0.4m 간격 후보(장애물 여유 0.28m, 없으면 0.22m) 중 최대 500개를 고른다. 후보마다 360° 광선을 쏘아 '
        '가장 이득이 큰 시야각 창과 그 방향을 구한다.')
    d.box('$ 광선 이득: 안 본 벽(가까이) 1.0 / 안 본 벽(멀리) 0.6 / 멀리서만 본 벽을 가까이서 0.4\n'
          '$ 이득 = 카메라 이득 + 0.5 × 미탐색 셀 + 이어보기·상자 가산\n'
          '$ 걸리는 시간 = 2.0s + 경로 거리 / 0.25 m/s + 회전각 / 0.8 rad/s\n'
          '$ 점수 = 이득 / 걸리는 시간 × (1 + 0.3 × cos(후보 방향 − 진행 방향))')
    d.bul(['이어보기(w_cont 0.5): 최근 가까이서 본 벽에서 1.5m 안에 이어지는 벽에 가산. 벽을 끝까지 보고 떠나게 한다.',
           '상자 마저 보기(v8, w_obj 1.0): 로봇 3m 안의 2.5m 이하 상자 중 일부만 본 것은, 안 본 면 앞에 설 자리'
           '(0.6/0.9/1.2m 거리에 여유 있는 빈칸)가 있을 때만 그 면에 가산한다. 벽에 붙은 면처럼 볼 수 없는 면은 무시한다.',
           '미리 다음 목표(preempt): 목표 0.4m 안에서 이미 그 방향(±0.6rad)을 보고 있거나 남은 이득이 처음의 50% 이하이면 '
           '멈추지 않고 다음 목표를 보낸다.',
           '가는 도중 목표 이득이 처음의 30% 밑으로 떨어지면 다시 계획한다.',
           '갈 곳이 없으면 순서대로: 제자리 회전 → 블랙리스트 비우기 → r_near를 0.75배로 줄여 재탐색(최소 0.7m) → 커버리지 초기화.'])

    d.h1('7. 실패 처리와 안전')
    d.table(['상황', '판단 기준', '대응'], [
        ['정체', '15초 동안 15cm 이상 이동이나 0.3rad 이상 회전이 없음', '목표 취소, 비용 지도 초기화, 그 지점 120초 블랙리스트'],
        ['도착', 'Nav2 성공', '그 지점을 45초 블랙리스트'],
        ['갇힘', '목표가 3초 안에 실패하는 일이 2번 연속', '0.25m 후진 (20초에 최대 1번)'],
        ['후진 반복', '연속 후진 3회', '후진 대신 반경 1m를 60초 블랙리스트, 후보 여유를 낮춰 다른 목표'],
        ['좁은 통로', 'Nav2 팽창 반경 0.25m, cost_scaling 10', '로봇 중심 25cm(외곽 약 8cm)까지 접근 허용. 0.6m 틈 통과'],
        ['Ctrl+C / 정지', 'SIGINT, /aruco_mission/stop', 'Nav2 목표 취소 후 저장'],
        ['시간', '570초 (10분 − 여유 30초)', '종료 + 저장'],
    ], [0.2, 0.42, 0.38])
    d.p('결과는 30초마다, 그리고 종료할 때 저장한다: markers.csv(id, x, y), markers_detail.json, map.pgm/map.yaml, '
        'coverage.png, 주행 궤적. RViz에 "상태 · 남은 시간 · 찾은 수 · 벽 탐색률"이 표시된다.')

    d.h1('8. 주요 파라미터 (★ = 오늘 실측 후 수정)')
    d.table(['파라미터', '값', '의미'], [
        ['r_near ★', '1.5 m', '"가까이서 봄" 기준. 실측 10cm 마커 판독 거리 × 0.8 이하로'],
        ['r_far ★', '3.0 m', '"멀리서 봄" 기록 상한'],
        ['inc_exp ★ / max_incidence_deg', '0.5 / 70°', '비스듬히 본 판독 거리 = r × cos^inc_exp (합성 실험상 ~1.0)'],
        ['camera_hfov_deg ★', '66 (가제보 71.6)', '사용하는 영상의 가로 시야각'],
        ['image_topic ★', '/oakd/rgb/preview/image_raw', 'Wi-Fi면 compressed 사용 검토'],
        ['w_eff ★ / v_eff', '0.8 rad/s / 0.25 m/s', '시간 점수용 평균 회전·직진 속도 (spin_read.py로 확인)'],
        ['corner_inc_deg', '35°', '꼭짓점 셀 인정 각도'],
        ['w_cont / cont_radius', '0.5 / 1.5 m', '이어보기'],
        ['w_obj / obj_max / obj_radius', '1.0 / 2.5 m / 3.0 m', '상자 마저 보기 (0이면 끔)'],
        ['preempt_dist / yaw / gain', '0.4 m / 0.6 rad / 0.5', '미리 다음 목표'],
        ['still_min / hold_time', '3 / 2 s', '정지 관측 수 / HOLD 최대 시간'],
        ['confirm_range / confirm_obs', '1.5 m / 5', '확정에 쓰는 관측 거리와 수'],
        ['error_correction_rate', '0.3', 'ArUco 비트 오류 허용 비율'],
        ['inflation_radius / max_velocity', '0.25 m / 0.26 m/s', 'Nav2 (0.31로 올리면 위치 오차 증가)'],
        ['time_limit', '570 s', '종료 시각'],
    ], [0.33, 0.27, 0.40])

    d.h1('9. 검증 상태 (가제보, 랜덤 스튜디오, 마커 10~15cm)')
    d.table(['버전', '시드', '결과', '시간', '벽 탐색률 (가까이/멀리 포함)', '비고'], [
        ['v1', '2 / 7 / 0', '3/3 · 2/3 · 1/3', '554 s', '83% · 75% · 83%', '기준선'],
        ['v3', '2 / 7', '2/3 · 3/3', '563 s', '98% · 95%', '시드 2: 꼭짓점 마커 놓침 → v4 꼭짓점 규칙'],
        ['v4/v5', '2', '3/3', '346 s', '-', '2개 위치가 지도 회전 때문에 틀어짐'],
        ['v6', '2 / 7', '3/3 · 2/3', '299 s', '68% · 93%', '시드 7: 상자 윗면 ID 10 놓침'],
        ['v7', '2', '3/3', '317 s', '-', '오차 12~31cm'],
        ['v8 w_obj 0', '7', '3/3', '200 s', '46% / 54%', '오차 29~37cm'],
        ['v8 w_obj 1 (채택)', '7', '3/3', '230 s', '44% / 59%', '오차 39~49cm (실제 좌표 기준, 지도 회전 포함)'],
    ], [0.14, 0.1, 0.14, 0.09, 0.2, 0.33], size=8)
    d.bul(['시드 7에서 v6가 놓친 ID 10을 v8은 찾았지만, 경로 차이(초반 목표 선택) 덕분이다. 기능별 효과는 시드 1개로 '
           '구분할 수 없다. 상자 마저 보기는 v6처럼 상자 뒤로 지나가는 경우를 겨냥한 기능이다.',
           '실제 좌표 대비 오차는 대부분 SLAM 지도 회전(1~3°)이다. 채점은 지도 기준이므로 지도 기준 오차가 더 중요하다.'])

    d.h1('10. 오늘 리허설에서 정할 것')
    d.bul(['10cm 마커 판독 거리(정면·45°) → r_near(= 정면 거리 × 0.8), inc_exp.',
           '회전 중 판독률(tools/spin_read.py) → w_eff, max_cov_omega.',
           '카메라 토픽·해상도·시야각, Wi-Fi 지연(ping 최댓값, ros2 topic delay).',
           '실행: scripts/robot_run.sh [--bag] [--wait] → 종료: scripts/robot_stop.sh → 결과: out/run_<날짜_시각>/'])
    d.close()
    print(OUT)


if __name__ == '__main__':
    build()
