#!/usr/bin/env python3
"""가제보 실행 결과 채점: markers.csv를 월드 정답(truth.json)과 비교.

  python3 tools/score_run.py ~/ArUco_Explorer_handong/out/gz_<seed> [~/gz_aruco/studio/truth.json]
채점 기준을 흉내 냄: ID 일치 = 인식, 위치 오차 0.5m 이내 = 지도 표시 인정, 정답에 없는 ID = 오검출.
"""
import csv
import json
import math
import os
import sys

out = os.path.expanduser(sys.argv[1])
truth_p = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else '~/gz_aruco/studio/truth.json')
truth = {m['id']: m for m in json.load(open(truth_p))['markers']}
rows = list(csv.DictReader(open(os.path.join(out, 'markers.csv'))))
detail = {}
dp = os.path.join(out, 'markers_detail.json')
if os.path.exists(dp):
    d = json.load(open(dp))
    detail = {m['id']: m for m in d.get('markers', [])}
    print(f"종료: {d.get('reason')}  경과 {d.get('elapsed', 0):.0f}s")
found = 0
for r in rows:
    i, x, y = int(r['id']), float(r['x']), float(r['y'])
    conf = detail.get(i, {}).get('confirmed')
    tag = '확정' if conf else ('미확정' if conf is not None else '')
    if i in truth:
        e = math.hypot(x - truth[i]['x'], y - truth[i]['y'])
        ok = e <= 0.5
        found += ok
        print(f"  ID {i:4d} 정답  오차 {e * 100:5.1f}cm {'OK' if ok else '위치 틀림'}  {tag}")
    else:
        print(f"  ID {i:4d} 오검출 (정답에 없음)  ({x:.2f}, {y:.2f})  {tag}")
for i in truth:
    if i not in {int(r['id']) for r in rows}:
        print(f"  ID {i:4d} 못 찾음  정답 ({truth[i]['x']:.2f}, {truth[i]['y']:.2f}) 크기 {truth[i]['size']}m")
print(f"결과: {found}/{len(truth)}")
