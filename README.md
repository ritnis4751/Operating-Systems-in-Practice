# Operating Systems in Practice (운영체제의 실제)

2026년 2학기 운영체제의 실제 학기 프로젝트 (손한동)

## 구조
```
P1-ArUco-Explorer/                 TurtleBot4가 스튜디오를 자율 탐색하며 ArUco 마커 ID·위치·찾은 시간을 기록 (팀 3 기말 프로젝트 중 본인 작업분, v9.4)
├── CHANGES.md                     v8 → v9.4 변경 사항·리허설 결과
├── aruco_new_project_prompt.md    프로젝트 명세
├── env.sh                         ROS 2 Jazzy·DOMAIN 3·Fast DDS 환경 설정
├── config/fastdds_lan.xml         유선 LAN 전용 Fast DDS 설정
├── docs/
│   ├── 실행방법.md                 가제보·실제 로봇 실행 방법
│   ├── ArUco_Explorer_알고리즘.pdf 탐색·검출 알고리즘 설명
│   ├── make_algorithm_pdf.py      위 PDF 생성 스크립트
│   └── 측정_체크리스트_1210.md     실측 체크리스트
├── scripts/
│   ├── rehearsal.sh               실제 로봇 리허설 한 번에 (연결 확인 → 실행 → 정지·결과 출력)
│   ├── robot_run.sh / robot_stop.sh  SLAM + Nav2 + RViz + 탐색 실행 / 정지
│   ├── clock_check.sh             로봇-노트북 시계 차이 확인
│   ├── pi_time_fix.sh             Pi 시계를 노트북에 수동으로 맞춤
│   ├── term_run.sh                sudo가 필요할 때 터미널 창을 띄워 실행
│   ├── sim_gz.sh / sim_stop.sh    가제보 랜덤 스튜디오 시뮬레이션 실행 / 정지
│   ├── gz_batch.sh                여러 시드 시뮬레이션 일괄 실행
│   ├── measure_net.sh             로봇 토픽 주기·지연 측정
│   ├── remove_dock.sh             가제보에서 시작 위치의 독 모델 제거 (실제 시험엔 독이 없음)
│   ├── robot_camera_light.sh      로봇 OAK-D 카메라 출력 줄여 Pi 부하 낮춤 (--undo로 원복)
│   └── backup_version.sh          버전별 백업·태그
└── ws/src/aruco_explorer/         ROS 2 패키지
    ├── aruco_explorer/
    │   ├── mission_node.py        탐색 노드 (Nav2 목표, 끊어 돌기 회전, 결과 저장)
    │   ├── detector_node.py       카메라 영상에서 ArUco 검출, map 위치 계산 (thkcs 검출 모드 일부 이식 ★)
    │   └── core/
    │       ├── grid.py            벽 칸 커버리지 지도와 다음 관측 지점(NBV) 선택
    │       ├── mission.py         탐색 상태 기계 (회전·탐색·확인·종료)
    │       ├── tracker.py         마커 관측 누적·확정 TagBook (thkcs에서 이식 ★)
    │       ├── detect.py          ArUco 검출 래퍼
    │       ├── depth.py           depth 영상으로 거리 보정 (thkcs에서 그대로 옮김 ★)
    │       ├── geometry.py        좌표 변환
    │       └── markers.py         마커 사전·크기
    ├── config/                    탐색 파라미터(params_hd·params_gz), Nav2·SLAM 설정, RViz
    ├── launch/                    탐색·Nav2 launch 파일
    ├── test/                      단위 테스트(test_core.py), 2D 시뮬 비교 도구
    └── tools/                     가제보 스튜디오·마커 모델 생성, 채점, 로그 분석 도구
```

★ 표시는 팀원 코드(team3 저장소 `thkcs_master` 브랜치)에서 옮겨 온 부분. 나머지는 직접 작업.

## 직접 작업한 부분과 옮겨 온 부분
**직접 작업 (손한동)**
- 탐색 알고리즘 전체: 벽 칸 커버리지 지도, 0/1 "봤다" 판정, 다음 관측 지점(NBV) 선택, 구석·상자 가중치, 벽 거리 유지 (`core/grid.py`)
- 탐색 상태 기계와 Nav2 연동: 회전·탐색·확인·종료, 갇힘 처리, 시간 한계까지 최대한 찾기, 찾은 시간 기록, 확정 소리 (`core/mission.py`, `mission_node.py`)
- 검출 노드 기본 구조, ArUco 검출 래퍼, 좌표 변환, 마커 사전 (`detector_node.py`, `core/detect.py`, `core/geometry.py`, `core/markers.py`)
- launch·Nav2·SLAM·RViz 설정과 탐색 파라미터 튜닝 (`launch/`, `config/`)
- 실행·리허설 스크립트 전부: 연결 확인, 시계 점검, 일괄 실행·정지, 가제보 시뮬레이션 (`scripts/`, `env.sh`, `config/fastdds_lan.xml`)
- 가제보 랜덤 스튜디오·마커 생성, 채점·분석 도구, 단위 테스트, 2D 시뮬 비교 (`tools/`, `test/`)
- 문서 (`docs/`, `CHANGES.md`)

**팀원 코드(thkcs_master)에서 옮겨 온 부분 ★**
- 마커 확정 규칙과 크기 없는 삼각측량 (`core/tracker.py`, 원본 `tag_tracker`)
- depth 영상으로 마커 거리 보정 (`core/depth.py`, 원본 `aruco_detector/depth_fusion.py`)
- 검출 노드의 thkcs 모드: 마커 3D 자세 + 깊이 보정 + 관문 (`detector_node.py` 일부)
- 아이디어·파라미터 값: 끊어 돌기 회전(Stop-and-Stare), 벽에서 떨어져 넓게 보기 가중치, 확인 시 작은 회전, 가짜 ID 목록, 최소 마커 크기 20 px, 관측 최소 거리 0.35 m·벽 거리 0.55 m
  (코드는 직접 구현, 해당 줄에 `thkcs` 주석으로 표시)

## 빌드 · 실행
```bash
cd P1-ArUco-Explorer/ws && colcon build --symlink-install
source ../env.sh

# 가제보 시뮬레이션
../scripts/sim_gz.sh            # 새 랜덤 월드
../scripts/sim_stop.sh

# 실제 로봇 (유선 연결, 로봇 bringup 켜진 상태)
../scripts/rehearsal.sh                 # 570초 동안 최대한 많이 찾기
../scripts/rehearsal.sh --n 3           # 3개 찾으면 종료

# 단위 테스트
cd src/aruco_explorer && python3 -m pytest -q test/test_core.py
```
자세한 내용은 `P1-ArUco-Explorer/docs/실행방법.md` 참고.
- 스크립트는 프로젝트가 `~/ArUco_Explorer_handong`에 있다고 가정한다 (`P1-ArUco-Explorer`를 그 이름으로 복사해서 사용).
- 로봇 주소는 TurtleBot4 유선 기본값(Pi `192.168.185.3`, Create3 `192.168.186.2`)을 쓴다.
- `rehearsal.sh`·`clock_check.sh`는 별도 연결 도구 `~/tb4_connect.sh`, `~/tb4_timesync.sh`가 있다고 가정한다 (이 저장소에는 없음).
- `pi_time_fix.sh`는 로봇 sudo 비밀번호를 `TB4_SUDO_PW` 환경 변수로 받는다. 결과는 `out/run_<월일_시각>/markers.csv` (`id,x,y,t_found_s`).

## 사용 환경
- Ubuntu 24.04.5 LTS, Linux 커널 7.0.0
- ROS 2 Jazzy (slam_toolbox, Nav2, Gazebo Harmonic)
- Python 3.12.3, OpenCV (ArUco)
- TurtleBot4 (Raspberry Pi 4 + Create3, OAK-D Pro, RPLIDAR), ROS_DOMAIN_ID 3, 유선 LAN
