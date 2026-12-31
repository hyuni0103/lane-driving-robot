# -*- coding: utf-8 -*-
# 마커 주행 ROS2 패키지(marker_drive)를 ~/marker_ws 에 만들고 빌드
import os
import subprocess
import sys

HOME = os.path.expanduser('~')
WS = os.path.join(HOME, 'marker_ws')
PKG = os.path.join(WS, 'src', 'marker_drive')

VISION = r'''# -*- coding: utf-8 -*-
"""인식 노드: 카메라 -> 도로 가운데 점(/lane_points), 마커 위치(/marker) 발행. 단위 cm, 바퀴 축 기준
   스페이스 = 출발/정지,  z = 가운데 맞추기,  s = 화면 저장,  q = 종료"""
import json
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.expanduser('~/face_cam'))
import lane                               # 차선 인식은 ~/face_cam/lane.py 를 그대로 사용
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

# 차선을 촘촘하게 읽도록 스캔 라인을 10개로 늘림
lane.SCAN_RATIOS = [0.52 + 0.05 * k for k in range(10)]
# 카메라를 낮추면 가까운 노란 선이 빛에 하얗게 찍히므로 채도 하한을 30 -> 12 로 낮춤
lane.YELLOW_LOWER = np.array([8, 12, 120])
lane.YELLOW_UPPER = np.array([40, 255, 255])
CAMERA = os.path.expanduser('~/face_cam/camera.json')     # z 키로 잰 카메라 각도 저장


class Camera(object):
    """화면에서 도로 폭 = k * (세로 위치 - y0). 이 두 값으로 카메라 높이와 각도를 계산"""
    def __init__(self, k=1.149, y0=-95.0):
        self.k, self.y0 = k, y0
        t = math.atan((240 - y0) / 550.0)
        self.c, self.s = math.cos(t), math.sin(t)
        lane.LANE_WIDTH = [k * (480 * q - y0) for q in lane.SCAN_RATIOS]

    def depth(self, v):
        """화면 세로 위치 -> 바닥까지 앞 거리 (도로 폭 = 1 기준)"""
        d = (v - 240) / 550.0
        return self.c / self.k * (self.c - self.s * d) / (self.s + self.c * d)


def measure(img):
    """직선 도로에서 양쪽 선에 직선을 맞춰 (k, y0) 계산. 믿기 어려우면 None"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pts = {-1: [], 1: []}
    for y in range(270, 478, 6):
        row = hsv[y, :, 2].astype(int)
        for a, b in lane.find_segments(mask[y]):
            side = lane.line_side((a, b), row) if b - a < 100 else None
            if side in pts:
                pts[side].append((y, (a + b) / 2.0))
    fit = []
    for side in (-1, 1):
        q = np.array(pts[side])
        if len(q) < 8:
            return None
        m = np.polyfit(q[:, 0], q[:, 1], 1)
        good = np.abs(q[:, 1] - np.polyval(m, q[:, 0])) < 6
        if good.sum() < 8:
            return None
        m = np.polyfit(q[good, 0], q[good, 1], 1)
        if np.abs(q[good, 1] - np.polyval(m, q[good, 0])).max() > 3.5:
            return None                       # 곧지 않음 = 커브
        fit.append(m)
    k = fit[1][0] - fit[0][0]
    y0 = -(fit[1][1] - fit[0][1]) / k if k > 0.3 else 999
    return (float(k), float(y0)) if 0.6 < k < 2.2 and -350 < y0 < 120 else None


TOP = 236                                 # 차선은 이 줄 아래만 계산 (위쪽은 쓰지 않으므로 생략)
FORK_TOP = 130                            # 갈림길 가로선은 이 줄 아래에서만 찾음 (위는 주변 사물)
FORK_FILL = 0.33                          # 한 줄에서 노란 픽셀이 이 비율 넘게 있어야 함
FORK_SPAN = 0.55                          # 그 줄의 노란 구간이 화면 가로의 이 비율 넘게 퍼져 있어야 함
FORK_ROAD = 0.80                          # 그 줄 아래가 이 비율 넘게 도로(어두움)여야 함 = 가로 길이 지나감


def find_fork(img):
    """길이 앞에서 끊기고 노란 선이 가로로 지나가면 갈림길. 반환: (가로 가운데 x, 세로 y) 또는 None
       마커 없이 T자를 찾기 위한 것. 선 아래가 전부 도로여야 하므로 커브와 구분된다"""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    yellow = cv2.morphologyEx(cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER),
                              cv2.MORPH_CLOSE, np.ones((3, 21), np.uint8))
    dark = (hsv[:, :, 2] < lane.ROAD_V_MAX).astype(np.uint8)

    def ok(r):
        xs = np.where(yellow[r] > 0)[0]
        return xs if len(xs) >= w * FORK_FILL and xs[-1] - xs[0] >= w * FORK_SPAN else None

    for r in range(h - 12, FORK_TOP + 2, -2):
        xs = ok(r)
        if xs is None or ok(r - 2) is None:
            continue
        band = dark[r + 14:min(h, r + 44)]
        if band.shape[0] >= 8 and band.mean() >= FORK_ROAD:
            return float(np.median(xs)), float(r)
    return None



def find_rows(img, tracker, now):
    """차선만 빠르게 읽기. 반환: 줄별 결과, 가운데 오차"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img[TOP:], (5, 5), 0), cv2.COLOR_BGR2HSV)
    part = cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER)
    part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask, v = np.zeros(img.shape[:2], np.uint8), np.zeros(img.shape[:2], np.uint8)
    mask[TOP:], v[TOP:] = part, hsv[:, :, 2]
    rows = tracker.find(mask, v, now)
    use = [q for q in rows if q[1] >= img.shape[0] * 0.7] or rows
    half = img.shape[1] / 2.0
    return rows, float((np.mean([q[0] for q in use]) - half) / half) if use else None


class Camera30(object):
    """카메라를 따로 계속 읽어 항상 가장 새 화면만 사용 (밀린 화면을 처리하지 않게)"""
    def __init__(self, cap):
        self.cap, self.img, self.n, self.run = cap, None, 0, True
        self.new = threading.Condition()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.run:
            ok, img = self.cap.read()
            if not ok or img is None:
                time.sleep(0.03)
                continue
            with self.new:
                self.img, self.n = img, self.n + 1
                self.new.notify()

    def get(self, last):
        """last 번째보다 새 화면을 기다림. 1초 동안 없으면 None"""
        with self.new:
            self.new.wait_for(lambda: self.n > last, timeout=1.0)
            return (self.img, self.n) if self.n > last else (None, last)

    def close(self):
        self.run = False
        self.thread.join(1.0)
        self.cap.release()


class Aruco(object):
    """4x4 와 7x7 마커 읽기 (OpenCV 버전에 따라 방법이 달라 둘 다 지원)"""
    def __init__(self):
        a = cv2.aruco
        get = getattr(a, 'getPredefinedDictionary', None) or a.Dictionary_get
        self.dicts = [get(a.DICT_4X4_250), get(a.DICT_7X7_250)]
        if hasattr(a, 'ArucoDetector'):
            dets = [a.ArucoDetector(d) for d in self.dicts]
            self.funcs = [d.detectMarkers for d in dets]
        else:
            self.funcs = [lambda g, d=d: a.detectMarkers(g, d) for d in self.dicts]

    def find(self, gray, ids):
        """ids = {('4x4', 100): 'right', ...}  반환: [(이름, 크기, 꼭짓점)]"""
        out = []
        for kind, func in zip(('4x4', '7x7'), self.funcs):
            corners, found, _ = func(gray)
            if found is None:
                continue
            for c, i in zip(corners, np.ravel(found)):
                p = np.reshape(c, (4, 2))
                size = max(np.linalg.norm(p[k] - p[k - 1]) for k in range(4))
                if (kind, int(i)) in ids:
                    out.append((ids[(kind, int(i))], float(size), p.astype(int)))
        return out


def find_stop(img):
    """빨간 삼각형 안에 흰 글씨가 있으면 정지 표지판"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 110, 70), (8, 255, 255)) | cv2.inRange(hsv, (170, 110, 70), (180, 255, 255))
    # 흰 글씨가 삼각형을 여러 조각으로 끊으므로 넓게 메워 한 덩어리로 만든다
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    out = []
    for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < 300:
            continue
        tri = cv2.minEnclosingTriangle(hull)[0]
        if area < 0.8 * tri or cv2.contourArea(c) < 0.8 * area:     # 삼각형이 아님
            continue
        inside = np.zeros(red.shape, np.uint8)
        cv2.drawContours(inside, [hull], -1, 255, -1)
        white = cv2.inRange(hsv, (0, 0, 120), (180, 110, 255))
        rate = cv2.countNonZero(cv2.bitwise_and(white, inside)) / area
        if 0.03 < rate < 0.60:                                      # 글씨가 큰 표지판은 흰 비율이 높다
            x, y, w, h = cv2.boundingRect(hull)
            out.append(('stop', float(max(w, h)), hull.reshape(-1, 2)))
    return out


class Vision(Node):
    def __init__(self):
        super().__init__('vision_node')
        right = self.declare_parameter('right_id', 100).value
        left = self.declare_parameter('left_id', 200).value
        kind = {100: '4x4', 200: '7x7'}       # 받은 마커: 4x4 = 100번, 7x7 = 200번
        self.ids = {(kind.get(right, '4x4'), right): 'right', (kind.get(left, '7x7'), left): 'left'}
        self.use_fork = self.declare_parameter('fork', True).value   # 마커 없이 가로선으로 갈림길 찾기
        self.road = self.declare_parameter('road', 20.0).value       # 도로 폭 (cm)
        self.front = self.declare_parameter('front', 20.0).value     # 바퀴 축 ~ 화면 맨 아래 바닥 (cm)
        self.pub_e = self.create_publisher(String, '/lane_points', 1)
        self.pub_m = self.create_publisher(String, '/marker', 1)
        self.pub_l = self.create_publisher(String, '/lane_lines', 1)     # 지도용: 노란 선의 위치
        self.pub_r = self.create_publisher(Bool, '/run', 1)
        self.state = 'WAIT'
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.aruco, self.offset = Aruco(), lane.CENTER_OFFSET
        try:
            self.set_camera(*json.load(open(CAMERA)))
            print('저장된 카메라 보정 사용 (k %.2f, y0 %.0f)' % (self.cam.k, self.cam.y0), flush=True)
        except (OSError, ValueError, TypeError):
            self.set_camera()

    def set_camera(self, *value):
        self.cam = Camera(*value)
        self.lane = lane.OuterLane()

    def calibrate(self, img):
        """z 키: 직선 도로 가운데에서 카메라 각도와 가운데를 다시 잼"""
        got = measure(img)
        if got:
            self.set_camera(*got)
            with open(CAMERA, 'w') as f:
                json.dump(got, f)
            print('카메라 보정 완료 (k %.2f, y0 %.0f)' % got, flush=True)
        else:
            print('카메라 보정은 못 했습니다. 양쪽 선이 다 보이는 직선에서 z 를 다시 누르세요.', flush=True)
        raw = find_rows(img, lane.OuterLane(), time.time())[1]
        if raw is not None:
            self.offset = raw
            print('가운데 보정: %.2f' % raw, flush=True)

    def on_state(self, msg):
        if msg.data in ('RUN SEARCH', 'RUN AHEAD') and self.state != msg.data:
            self.lost = msg.data                            # 그 순간 화면을 저장해 원인을 보게 함
        self.state = msg.data

    def ground(self, u, v):
        """화면 점 -> 바퀴 축 기준 (오른쪽 cm, 앞쪽 cm)"""
        return ((u - 320 * (1 + self.offset)) * self.road / (self.cam.k * (v - self.cam.y0)),
                self.front + self.road * (self.cam.depth(v) - self.cam.depth(480.0)))

    def centers(self, rows):
        """왼쪽/오른쪽 선에서 직각으로 도로 폭의 절반만큼 안쪽 = 도로 가운데"""
        out = []
        for k, sign in ((2, 1), (3, -1)):
            p = [self.ground(q[k], q[1]) for q in rows if q[k] is not None]
            for i in range(len(p)):
                a, b = p[max(0, i - 2)], p[min(len(p) - 1, i + 2)]
                tx, ty = b[0] - a[0], b[1] - a[1]
                n = math.hypot(tx, ty)
                if n > 0.5:
                    out.append((p[i][0] + sign * ty / n * self.road / 2, p[i][1] - sign * tx / n * self.road / 2))
        return out

    def look(self, img, now, draw=True):
        """한 장 처리. 반환: 표시용 화면(draw 일 때만), 보정 전 오차"""
        rows, raw = find_rows(img, self.lane, now)
        self.pub_e.publish(String(data=' '.join('%.1f,%.1f' % c for c in self.centers(rows))))
        lines = [self.ground(q[k], q[1]) for q in rows for k in (2, 3) if q[k] is not None]
        self.pub_l.publish(String(data=' '.join('%.1f,%.1f' % c for c in lines)))
        # 차선은 매번, 네모 마커와 정지 표지판은 번갈아 찾음
        self.count = getattr(self, 'count', 0) + 1
        if self.count % 2:
            marks = self.aruco.find(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), self.ids)
            self.arrow = marks
        else:
            marks = self.stop = find_stop(img)
        send = dict((n, self.ground(*q.mean(0))) for n, _, q in sorted(marks, key=lambda m: m[1]))
        self.fork = find_fork(img) if self.use_fork else None
        if self.fork:
            send['fork'] = self.ground(*self.fork)
        if send:                              # 예: 'right:-3.1,28.0 fork:0.4,45.2'
            self.pub_m.publish(String(data=' '.join('%s:%.1f,%.1f' % ((n,) + q) for n, q in send.items())))
        if not draw:
            return None, raw
        view = img.copy()
        for _, y, l, r in rows:
            for x, c in ((l, (255, 0, 0)), (r, (0, 255, 0))):
                if x is not None:
                    cv2.circle(view, (int(x), y), 6, c, -1)
        if getattr(self, 'fork', None):
            fx, fy = self.fork
            cv2.line(view, (0, int(fy)), (view.shape[1], int(fy)), (0, 215, 255), 3)
            cv2.putText(view, 'FORK %.0fcm' % self.ground(fx, fy)[1], (int(fx) - 60, int(fy) - 10),
                        0, 0.7, (0, 215, 255), 2, cv2.LINE_AA)
        for name, size, pts in getattr(self, 'arrow', []) + getattr(self, 'stop', []):
            cv2.polylines(view, [pts.reshape(-1, 1, 2)], True, (0, 0, 255) if name == 'stop' else (255, 0, 255), 3)
            x, y = pts.min(0)
            cv2.putText(view, '%s %d' % (name.upper(), size), (int(x), max(20, int(y) - 8)), 0, 0.8, (255, 0, 255), 2)
        text = '%s   %s   %.0f fps' % (self.state, 'NO LANE' if raw is None else 'error %+.2f' % (raw - self.offset),
                                       getattr(self, 'fps', 0))
        for c, w in (((0, 0, 0), 5), ((0, 255, 0), 2)):
            cv2.putText(view, text, (10, 32), 0, 0.8, c, w)
        return view, raw


def main():
    if not hasattr(cv2, 'aruco'):
        sys.exit('[중단] 이 OpenCV(%s)에는 aruco 기능이 없습니다. 이 문구를 보내 주세요.' % cv2.__version__)
    rclpy.init()
    node, win = Vision(), 'Marker Drive'
    cam = Camera30(lane.open_cam()[0])
    cv2.namedWindow(win)
    print('영상 창을 클릭하고 스페이스 = 출발/정지, z = 가운데 맞추기, q = 종료', flush=True)
    n, last, node.fps, shown, told = 0, time.time(), 0.0, 0.0, time.time()
    try:
        while rclpy.ok():
            img, n = cam.get(n)
            if img is None:
                print('카메라 연결이 끊겼습니다.', flush=True)
                break
            now = time.time()
            node.fps = 0.9 * node.fps + 0.1 / max(now - last, 0.001)
            last = now
            draw = now - shown > 0.12 or getattr(node, 'lost', None)   # 화면 표시는 1초에 8번만
            view, raw = node.look(img, now, draw)
            if getattr(node, 'lost', None) and view is not None:
                path = os.path.expanduser(time.strftime('~/marker_ws/lost_%H%M%S.png'))
                cv2.imwrite(path, view)
                print('%s -> 화면 저장: %s' % (node.lost, path), flush=True)
                node.lost = None
            rclpy.spin_once(node, timeout_sec=0)
            if now - told > 10 and node.state.startswith('RUN'):
                told = now
                print('인식 속도: 1초에 %.0f번' % node.fps, flush=True)
            if not draw:
                continue
            shown = now
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(' '):
                node.pub_r.publish(Bool(data=not node.state.startswith('RUN')))
            elif key == ord('z') and raw is not None and not node.state.startswith('RUN'):
                node.calibrate(img)
            elif key == ord('s'):
                path = os.path.expanduser(time.strftime('~/marker_ws/view_%H%M%S.png'))
                cv2.imwrite(path, view)
                print('저장:', path, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub_r.publish(Bool(data=False))
            time.sleep(0.2)
        cam.close()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
'''

DRIVE = r'''# -*- coding: utf-8 -*-
"""주행 노드: 도로 가운데 점을 기억했다가, 바퀴가 그 자리에 왔을 때 꺾음. 마커를 보면 회전/정지"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser('~/face_cam'))
import lane                               # 포트, 방향, 속도는 ~/face_cam/lane.py 값을 사용
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

WHEEL = 10.0                              # 바퀴 지름 (cm)


def median(v):
    v = sorted(v)
    return v[len(v) // 2]


class Mission(object):
    def __init__(self, car, p, log):
        self.car, self.p, self.log, self.state = car, p, log, 'WAIT'
        self.run = 0
        self.reset()

    def reset(self):
        """지금 자리를 지도의 출발점(0, 0)으로"""
        self.x = self.y = self.a = self.s = 0.0             # 출발점 기준 위치(cm), 방향(rad, 오른쪽이 +), 달린 거리
        self.run += 1                                       # 번호가 바뀌면 지도 노드가 지도를 새로 그림

    def start(self, now):
        if self.state == 'DONE':                            # 미션을 끝낸 뒤 다시 출발하면 새 지도, 잠시 멈춤이면 이어서
            self.reset()
        self.state, self.t0 = 'RUN LANE', now
        self.d = self.wheels()
        self.path, self.fresh, self.curve = [], self.s, 0.0    # 기억한 도로 가운데 점들
        self.boost = getattr(self, 'boost', [5.0, 5.0])     # 바퀴마다 마찰을 이기려고 더 주는 힘 (달리며 스스로 맞춤)
        self.enc, self.still = [], [now, now]
        self.goal = self.turn = self.hunt = self.ending = None
        self.mute, self.hits = 0.0, [None, 0, 0.0]
        self.straight = 0.0                                 # 이 거리까지는 선이 안 보여도 직진 (회전 직후)
        self.forked = False                                 # 갈림길은 한 번만 (끝 길의 바닥 끝선에 또 걸리지 않게)
        self.log('출발')

    def halt(self, why, state='STOP'):
        self.state = state
        self.car.stop()
        self.log('정지: ' + why)

    def wheels(self):
        d = self.car.degrees()
        return [lane.LEFT_SIGN * d[0] * math.pi * WHEEL / 360, lane.RIGHT_SIGN * d[1] * math.pi * WHEEL / 360]

    def move(self):
        """엔코더로 현재 위치와 방향 계산"""
        d = self.wheels()
        l, r = d[0] - self.d[0], d[1] - self.d[1]
        self.d = d
        mid, da = (l + r) / 2, (l - r) / self.p['track']
        self.x += mid * math.sin(self.a + da / 2)
        self.y += mid * math.cos(self.a + da / 2)
        self.a += da
        self.s += mid

    def world(self, u, v):
        return (self.x + u * math.cos(self.a) + v * math.sin(self.a), self.y - u * math.sin(self.a) + v * math.cos(self.a))

    def local(self, q):
        dx, dy = q[0] - self.x, q[1] - self.y
        return dx * math.cos(self.a) - dy * math.sin(self.a), dx * math.sin(self.a) + dy * math.cos(self.a)

    def markers(self, now, seen):
        """seen = {'right': (오른쪽 cm, 앞 cm), ...}  지금 화면에 보이는 마커 전부"""
        if not self.state.startswith('RUN') or self.turn:
            return
        if self.ending:                                     # 가까워질수록 정확하므로 표지판 위치를 계속 고침
            if 'stop' in seen:
                self.ending[0] = self.world(*seen['stop'])
            return
        if 'right' in seen and 'left' in seen:              # 둘 다 보이면 go 로 정한 쪽
            name = self.p['go']
        else:
            name = next((n for n in ('right', 'left') if n in seen), None)
        # 마커가 없으면 가로선(갈림길)으로 판단하고, 어느 쪽으로 갈지는 go 값이 정한다
        fork = name is None and 'fork' in seen and not self.forked
        if fork:
            name = self.p['go'] if self.p['go'] in ('right', 'left') else 'right'
        half = -self.p['road'] * 0.5
        if self.goal:                                       # 가까워질수록 정확하므로 거리를 계속 고침
            if name and 'right' in seen and 'left' in seen:
                self.goal['name'] = name
            if self.goal.get('fork'):
                if 'fork' in seen:
                    self.aim(self.world(*seen['fork']), half)
            elif self.goal['name'] in seen:
                self.aim(self.world(*seen[self.goal['name']]))
            return
        if 'stop' in seen and abs(seen['stop'][0]) < self.p['road'] * 0.6:   # 내 길 위의 표지판이면 멀리서 봐도 기억
            name, fork = 'stop', False
        elif name is None or now < self.mute:
            return
        elif fork:
            if seen['fork'][1] > self.p['front'] + self.p['road'] * 2.2:     # 가로선은 멀리서 보이므로 범위를 넓힘
                return
        elif seen[name][1] > self.p['front'] + self.p['road'] * 0.6:
            return
        key = 'fork' if fork else name
        same = self.hits[0] == key and now - self.hits[2] < 0.5
        self.hits = [key, self.hits[1] + 1 if same else 1, now]
        if self.hits[1] < 3:
            return
        if name == 'stop':
            # 표지판 위치를 기억하고 거기까지 달림. 화면에서 사라져도 멈춤 (늦어도 정한 시간 안에)
            self.ending, self.hunt = [self.world(*seen['stop']), now + 1.5 + seen['stop'][1] / 5.0], None
            return self.log('정지 표지판 확인: %.0fcm 앞 -> 바퀴가 표지판 %.0fcm 앞에 오면 정지'
                            % (seen['stop'][1], self.p['stop_at']))
        at = seen['fork'] if fork else seen[name]
        self.goal, self.hunt = self.axis(at[1]), None
        self.goal['name'], self.goal['fork'] = name, fork
        self.aim(self.world(*at), half if fork else None)
        where = {'right': '오른쪽', 'left': '왼쪽'}[name]
        if fork:
            self.forked = True
            self.log('갈림길 확인: 가로선 %.0fcm 앞 -> %s으로 간다' % (at[1], where))
        else:
            self.log('%s 마커 확인: %.0fcm 앞%s' % (where, at[1],
                                              ' (2개 다 보임)' if 'right' in seen and 'left' in seen else ''))

    def axis(self, ahead):
        """마커 앞까지의 도로 가운데 점들에 직선을 맞춤 -> T자로 들어가는 길의 중심선과 방향"""
        q = [self.local(z) for z in self.path]
        q = [(u, v) for u, v in q if 6 < v < ahead - 1 and abs(u) < self.p['road'] * 0.4]
        u0, slope = 0.0, 0.0
        if len(q) >= 12:
            for _ in range(3):                              # 멀리 벗어난 점을 빼며 3번 맞춤
                mu, mv = sum(z[0] for z in q) / len(q), sum(z[1] for z in q) / len(q)
                var = sum((z[1] - mv) ** 2 for z in q)
                slope = sum((z[1] - mv) * (z[0] - mu) for z in q) / var if var > 1 else 0.0
                u0 = mu - slope * mv
                keep = [z for z in q if abs(z[0] - u0 - slope * z[1]) < 1.5]
                q = keep if len(keep) >= 12 else q
            if abs(slope) > 0.35:
                u0, slope = 0.0, 0.0
        return {'at': self.world(u0, 0.0), 'dir': self.a + math.atan(slope), 'go': 0.0}

    def aim(self, mark, after=None):
        """마커에서 after cm 더 간 중심선 위의 점 = T자 한가운데
           가로선(fork)은 T자의 '건너편 가장자리'라서 도로 폭의 절반만큼 앞에서 멈춘다"""
        g = self.goal
        along = (mark[0] - g['at'][0]) * math.sin(g['dir']) + (mark[1] - g['at'][1]) * math.cos(g['dir'])
        if after is None:
            after = self.p['after'] if self.p['after'] >= 0 else 0.75 * self.p['road']
        g['go'] = along + after

    def step(self, now, points):
        """카메라 한 장마다 호출. points = 도로 가운데 점들 [(오른쪽, 앞)] cm"""
        if not self.state.startswith('RUN'):
            return
        self.move()
        if self.ending:
            if self.local(self.ending[0])[1] <= self.p['stop_at']:
                return self.halt('정지 표지판 도착', 'DONE')
            if now > self.ending[1]:
                return self.halt('정지 표지판 (시간이 지나 정지)', 'DONE')
        if self.turn:
            return self.do_turn(now)
        if self.goal:                                       # 중심선을 따라 T자 한가운데까지 직진
            g = self.goal
            dx, dy = self.x - g['at'][0], self.y - g['at'][1]
            done = dx * math.sin(g['dir']) + dy * math.cos(g['dir'])
            if done >= g['go'] - 0.5:
                self.turn = {'side': 1 if g['name'] == 'right' else -1, 'zero': g['dir'],
                             't': now, 'power': 18, 'mark': (now, self.a)}
                self.goal, self.state = None, 'RUN ' + g['name'].upper()
                self.log('T자 가운데 도착: 회전')
                return self.do_turn(now)
            self.state = 'RUN TO ' + g['name'].upper()
            q = done + self.p['look']                       # 중심선 위에서 조금 앞의 점을 향해 감
            u, v = self.local((g['at'][0] + q * math.sin(g['dir']), g['at'][1] + q * math.cos(g['dir'])))
            return self.go(now, max(-0.08, min(0.08, 2 * u / (u * u + v * v))))
        if points:
            self.fresh = self.s
            self.path += [self.world(u, v) + (self.s,) for u, v in points]
        self.path = [q for q in self.path if self.s - q[2] < 2.5 * self.p['front'] + 20][-1500:]
        if self.hunt:
            return self.do_hunt(now, points)
        look = self.p['look']
        near = [self.local(q) for q in self.path]
        near = [(math.hypot(u, v), u, v, q[2]) for (u, v), q in zip(near, self.path) if v > 0]
        ring = [q for q in near if abs(q[0] - look) < 2.5]
        if len(ring) < 3:
            far = [q for q in near if q[0] > look]
            low = min(q[0] for q in far) if far else 0
            ring = [q for q in far if q[0] < low + 3]
        if ring:
            ring = sorted(ring, key=lambda q: -q[3])[:max(6, len(ring) // 3)]   # 최근(가까이서) 본 점이 더 정확
            u, v = median([q[1] for q in ring]), median([q[2] for q in ring])
            self.curve = max(-0.16, min(0.16, 2 * u / (u * u + v * v)))
            self.state = 'RUN LANE' if not self.ending else 'RUN STOP'
        elif not self.ending and self.s - self.fresh > self.p['front'] + 10 and self.s > self.straight:
            return self.do_hunt(now, points)
        elif self.s <= self.straight:
            self.curve, self.state = 0.0, 'RUN AHEAD'       # 회전 직후 직진 구간
        else:
            self.curve *= 0.9
        self.go(now, self.curve)

    def go(self, now, curve):
        """curve = 꺾는 정도 (1/회전반지름). 엔코더로 바퀴 속도를 재서 목표 속도에 맞춤"""
        k = curve * self.p['track'] / 2
        goal = [lane.SPEED * (1 + k), lane.SPEED * (1 - k)]
        dt = min(0.2, now - self.enc[-1][0]) if self.enc else 0.0
        self.enc = [q for q in self.enc if now - q[0] < 0.3] + [(now, self.d[0], self.d[1])]
        first = self.enc[0]
        span = now - first[0]
        out = []
        for i, name in enumerate(('왼쪽', '오른쪽')):
            want = goal[i] * 0.585                          # 힘 -> 목표 속도 (cm/s)
            if span > 0.15 and abs(want) > 2:
                speed = (self.d[i] - first[1 + i]) / span
                side = 1 if want > 0 else -1
                self.boost[i] = max(-6.0, min(32.0, self.boost[i] + 2.2 * side * (want - speed) * dt))
                if abs(speed) > 1.0:
                    self.still[i] = now
                elif now - self.still[i] > 5:
                    return self.halt('%s 바퀴가 안 돕니다. 배터리와 케이블을 확인하세요.' % name)
            else:
                self.still[i] = now
            out.append(goal[i] + max(-1.0, min(1.0, goal[i] / 5.0)) * self.boost[i])
        self.car.drive(*out)

    def spin(self, now, s):
        """제자리 회전. 안 돌면 힘을 올림"""
        if now - s['mark'][0] > 0.4:
            if abs(self.a - s['mark'][1]) < 0.07:
                s['power'] += 4
                self.car.stop()
            s['mark'] = (now, self.a)
        if s['power'] > 50:
            return self.halt('바퀴가 안 돌아서 회전할 수 없음')
        self.car.drive(s['side'] * s['power'], -s['side'] * s['power'])

    def do_turn(self, now):
        s = self.turn
        if s['side'] * math.degrees(self.a - s['zero']) >= self.p['turn_deg'] - 6:   # 미끄러지는 만큼 먼저 멈춤
            self.car.stop()
            self.log('회전 끝')
            self.turn, self.hunt, self.enc, self.path, self.curve, self.still = None, None, [], [], 0.0, [now, now]
            self.fresh, self.mute, self.hits = self.s, now + 3.0, [None, 0, 0.0]
            # 돈 직후에는 카메라가 새 길을 잡을 때까지 잠깐 직진한다 (좁은 가지에서 제자리 찾기는 위험)
            self.straight = self.s + self.p['road'] * 1.6
        elif now - s['t'] > 8:
            self.halt('회전이 끝나지 않음')
        else:
            self.spin(now, s)

    def do_hunt(self, now, points):
        if self.hunt is None:
            self.log('선을 놓침: 좌우로 찾는 중...')
            self.state = 'RUN SEARCH'
            self.hunt = {'t': now, 'zero': self.a, 'side': 1 if self.curve > 0 else -1, 'n': 0, 'found': 0,
                         'power': lane.SEARCH_SPEED, 'mark': (now, self.a)}
        h = self.hunt
        h['found'] = h['found'] + 1 if points else 0
        limit = lane.SEARCH_ANGLES[min(h['n'] // 2, len(lane.SEARCH_ANGLES) - 1)]
        if h['side'] * math.degrees(self.a - h['zero']) >= limit:
            h['side'], h['n'], h['mark'] = -h['side'], h['n'] + 1, (now, self.a)
        if h['found'] >= 3:
            self.log('선을 다시 찾음')
            self.hunt, self.enc, self.still = None, [], [now, now]
        elif now - h['t'] > lane.SEARCH_TIME:
            self.halt('%d초 동안 선을 못 찾음' % lane.SEARCH_TIME)
        else:
            self.spin(now, h)


class Drive(Node):
    def __init__(self):
        super().__init__('drive_node')
        names = (('road', 20.0), ('front', 20.0), ('track', 9.0), ('look', 9.0), ('after', -1.0),
                 ('turn_deg', 90.0), ('stop_at', 5.0), ('go', 'right'))
        p = dict((n, self.declare_parameter(n, v).value) for n, v in names)
        print('설정:', p, flush=True)
        self.pub = self.create_publisher(String, '/drive_state', 1)
        self.pub_p = self.create_publisher(String, '/car_pose', 5)       # 지도용: 차의 위치
        print('모터 연결 중...', flush=True)
        self.m = Mission(lane.Car(), p, lambda s: print(s, flush=True))
        print('모터 연결 완료. 영상 창에서 스페이스를 누르면 출발합니다.', flush=True)
        self.heard, self.bad = time.time(), 0
        self.create_subscription(String, '/lane_points', self.on_lane, 1)
        self.create_subscription(String, '/marker', self.on_marker, 1)
        self.create_subscription(Bool, '/run', self.on_run, 1)
        self.create_subscription(Bool, '/map_reset', self.on_reset, 1)
        self.create_subscription(String, '/goal', self.on_goal, 1)
        self.create_timer(0.1, self.watch)

    def safe(self, func, *args):
        """빌드햇 응답 오류가 3번 이어지면 정지"""
        try:
            func(*args)
            self.bad = 0
        except Exception as e:
            self.bad += 1
            print('[빌드햇 오류 %d] %s' % (self.bad, e), flush=True)
            if self.bad >= 3:
                self.m.state = 'STOP'
                self.quiet_stop()

    def quiet_stop(self):
        for _ in range(3):
            try:
                return self.m.car.stop()
            except Exception:
                time.sleep(0.1)
        print('[주의] 모터를 못 멈췄습니다. 빌드햇 전원을 끄세요!', flush=True)

    def on_lane(self, msg):
        self.heard = time.time()
        self.safe(self.m.step, self.heard, [tuple(map(float, q.split(','))) for q in msg.data.split()])
        self.send_pose()

    def send_pose(self):
        """'오른쪽cm,앞cm,방향도,달린거리cm,지도번호'"""
        m = self.m
        self.pub_p.publish(String(data='%.2f,%.2f,%.2f,%.1f,%d' % (m.x, m.y, math.degrees(m.a), m.s, m.run)))

    def on_reset(self, msg):
        if self.m.state.startswith('RUN'):
            print('달리는 중에는 지도를 지울 수 없습니다. 먼저 멈추세요.', flush=True)
        else:
            self.m.reset()
            self.send_pose()
            print('지도 초기화: 지금 자리가 출발점입니다.', flush=True)

    def on_marker(self, msg):
        seen = dict((q.split(':')[0], tuple(map(float, q.split(':')[1].split(',')))) for q in msg.data.split())
        self.safe(self.m.markers, time.time(), seen)

    def on_goal(self, msg):
        """갈림길에서 어느 쪽으로 갈지. 달리는 중에도 바꿀 수 있다"""
        side = msg.data.strip().lower()
        if side not in ('right', 'left'):
            return
        if self.m.p['go'] != side:
            self.m.p['go'] = side
            print('목적지 변경: %s' % side, flush=True)

    def on_run(self, msg):
        if msg.data and not self.m.state.startswith('RUN'):
            self.m.start(time.time())
        elif not msg.data and self.m.state.startswith('RUN'):
            self.safe(self.m.halt, '스페이스')

    def watch(self):
        if self.m.state.startswith('RUN') and time.time() - self.heard > 0.7:
            self.safe(self.m.halt, '카메라 영상이 끊김')
        self.pub.publish(String(data=self.m.state))


def main():
    rclpy.init()
    node = None
    try:
        node = Drive()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except IOError as e:
        print('[모터 연결 실패] %s' % e, flush=True)
    finally:
        if node:
            node.quiet_stop()
        if rclpy.ok():
            rclpy.shutdown()
'''

MAPPER = r'''# -*- coding: utf-8 -*-
"""지도 노드: 코스 지도 위에 차의 위치(/car_pose)를 실시간으로 표시. 모터는 쓰지 않음
   발행: /map (OccupancyGrid), /path (Path), /map_markers (MarkerArray), /tf
   지도 창에서 r = 차를 출발점으로, 클릭 = 차를 그 자리로, s = 지도 저장"""
import array
import glob
import math
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

try:
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import OccupancyGrid, Path
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker, MarkerArray
    STANDARD = True
except Exception as e:
    print('[주의] ROS 지도 메시지를 못 불러와 지도 창만 표시합니다: %s' % e, flush=True)
    STANDARD = False

COLORS = {'right': (255, 0, 255), 'left': (255, 140, 0), 'stop': (0, 0, 255), 'fork': (0, 215, 255)}


def wrap(deg):
    return (deg + 180) % 360 - 180


class RoadMap(object):
    """선생님이 주신 코스를 미리 그려 두고, 그 위에서 차의 위치를 계산
       좌표(cm): 그림에서 오른쪽이 x, 위쪽이 y. 방향(도): 위 = 0, 오른쪽 = 90"""
    ICON = 34.0                                             # 학교/집 그림 한 변 (cm)

    def __init__(self, road, front, tile, start, school='left'):
        self.road, self.front, self.begin = road, front, start
        self.hold = False                                       # True 면 경로 점을 찍지 않는다
        self.school = school if school in ('left', 'right') else 'left'
        self.home = 'right' if self.school == 'left' else 'left'
        p = tile if tile > 0 else 1.92 * road               # 코스 한 칸의 길이
        self.tee = (3 * p, -p)
        main = [(1.5 * p, 0), (0, 0), (0, -2 * p), (p, -2 * p), (p, -p), self.tee]
        self.main = self.smooth(main, road * 0.68)
        self.ends = {'right': (3 * p, -2.5 * p), 'left': (3 * p, 0.5 * p)}
        self.routes = dict((n, self.walk(self.main + [e])) for n, e in self.ends.items())
        self.middle = len(self.walk(self.main))             # 경로에서 T자 가운데의 순번
        m = road / 2 + 14
        pad = road * 0.5 + self.ICON * 1.25                 # 오른쪽에 학교/집 그림 자리
        self.box = (-m, -2.5 * p - self.ICON * 0.90, 3 * p + pad, 0.5 * p + self.ICON * 0.78)
        self.reset()

    @staticmethod
    def smooth(q, rad):
        """꺾이는 곳을 둥글게"""
        out = [q[0]]
        for a, b, c in zip(q, q[1:], q[2:]):
            u = [(b[k] - a[k]) / math.hypot(b[0] - a[0], b[1] - a[1]) for k in (0, 1)]
            w = [(c[k] - b[k]) / math.hypot(c[0] - b[0], c[1] - b[1]) for k in (0, 1)]
            for t in np.linspace(0, math.pi / 2, 16):
                out.append(tuple(b[k] - u[k] * rad + w[k] * rad - w[k] * rad * math.cos(t) + u[k] * rad * math.sin(t) for k in (0, 1)))
        return out + [q[-1]]

    @staticmethod
    def walk(q):
        """1cm 간격의 점으로 바꿈: (x, y, 방향)"""
        out = []
        for a, b in zip(q, q[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            for k in range(max(1, int(round(d)))):
                t = k / max(1.0, round(d))
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))))
        return np.array(out)

    def reset(self):
        self.put(int(self.begin))

    def put(self, k, side='right'):
        """경로의 k 번째 점에 차를 놓음"""
        self.side, self.k, self.turned = side, k, k > self.middle
        self.pose = tuple(float(v) for v in self.routes[side][k])
        self.raw, self.trail, self.marks, self.when, self.spin = None, [self.pose], {}, 0.0, 0.0

    def click(self, x, y):
        """지도를 누른 곳에서 가장 가까운 도로 위에 차를 놓음"""
        best = min(((np.hypot(q[:, 0] - x, q[:, 1] - y).min(), n) for n, q in self.routes.items()))
        if best[0] > self.road:
            return False
        q = self.routes[best[1]]
        self.put(int(np.hypot(q[:, 0] - x, q[:, 1] - y).argmin()), best[1])
        return True

    def at_tee(self, side):
        """T자에서 돌기 시작 = 지금 위치가 정확히 T자 가운데"""
        if not self.turned:
            self.side, self.turned, self.k = side, True, self.middle
            self.pose = (self.tee[0], self.tee[1], self.pose[2])
            # 붙잡기 전에 이미 지나쳐 그려진 점이 있으면 지운다
            t = math.radians(self.routes[side][self.middle][2])
            while len(self.trail) > 1 and (self.trail[-1][0] - self.tee[0]) * math.sin(t) + (self.trail[-1][1] - self.tee[1]) * math.cos(t) > 1.0:
                self.trail.pop()
            self.trail.append(self.pose)

    def set_pose(self, x, y, deg, now):
        """엔코더의 변화량만큼 움직인 뒤, 도로 가운데 쪽으로 조금씩 당겨 오차가 쌓이지 않게 함"""
        if self.raw is None:
            self.raw, self.when = (x, y, deg), now
            return
        dx, dy, turn = x - self.raw[0], y - self.raw[1], deg - self.raw[2]
        a = math.radians(self.raw[2])                       # 차가 보던 방향으로 간 거리
        go = dx * math.sin(a) + dy * math.cos(a)
        self.spin = 0.6 * self.spin + 0.4 * min(400.0, abs(turn) / max(now - self.when, 0.005))
        self.raw, self.when = (x, y, deg), now
        h = self.pose[2] + turn
        m = math.radians(self.pose[2] + turn / 2)
        px, py = self.pose[0] + go * math.sin(m), self.pose[1] + go * math.cos(m)
        q = self.routes[self.side]
        lo, hi = max(0, self.k - 6), min(len(q) if self.turned else self.middle, self.k + 16)
        self.k = lo + int(np.hypot(q[lo:hi, 0] - px, q[lo:hi, 1] - py).argmin())
        if self.spin < 60 and abs(go) > 0:
            cx, cy, ch = q[self.k]
            t = math.radians(ch)
            off = (px - cx) * math.cos(t) - (py - cy) * math.sin(t)          # 길 가운데에서 옆으로 벗어난 정도
            pull = min(0.5, 0.10 * abs(go))
            px, py = px - pull * off * math.cos(t), py + pull * off * math.sin(t)
            h += min(0.4, 0.06 * abs(go)) * wrap(ch - h)
        if not self.turned and self.k >= self.middle - 1:
            # 아직 어느 쪽으로 도는지 모르는 동안에는 T자를 지나쳐 가지 않게 붙잡아 둔다.
            # 놓아두면 들어온 방향 그대로 직진해 경로가 길 밖으로 삐져나간다
            tx, ty, th = q[self.middle]
            t = math.radians(th)
            ahead = (px - tx) * math.sin(t) + (py - ty) * math.cos(t)
            if ahead > 0:
                px, py = px - ahead * math.sin(t), py - ahead * math.cos(t)
        self.pose = (px, py, h)
        # 제자리에서 돌거나 길을 찾는 중에는 보정이 꺼져 있어 점을 찍으면 오차가 그대로 남는다.
        # 다시 길을 찾으면 마지막 정상 점에서 곧장 이어 그린다
        if self.hold or self.spin >= 60:
            return
        if math.hypot(px - self.trail[-1][0], py - self.trail[-1][1]) > 0.7:
            self.trail.append(self.pose)

    def world(self, u, v):
        x, y, deg = self.pose
        a = math.radians(deg)
        return x + u * math.cos(a) + v * math.sin(a), y - u * math.sin(a) + v * math.cos(a)

    def add_marks(self, seen):
        if self.spin > 40:
            return
        for name, (u, v) in seen.items():
            if v < self.front + self.road:
                q = self.marks.setdefault(name, [])
                q.append(self.world(u, v))
                del q[:-40]

    def mark_points(self):
        return dict((n, (float(np.median([p[0] for p in q])), float(np.median([p[1] for p in q]))))
                    for n, q in self.marks.items() if len(q) >= 3)

    # --- 그리기
    def lines(self):
        return [self.main, [self.ends['left'], self.ends['right']]]

    def base(self, z, icons=True):
        """코스 배경 (한 번만 그림). icons=False 면 ROS 지도용으로 그림을 뺀다"""
        x0, y0, x1, y1 = self.box
        view = np.full((int((y1 - y0) * z), int((x1 - x0) * z), 3), (250, 240, 238), np.uint8)
        big = 3                                             # 크게 그린 뒤 줄여 매끈하게
        view = cv2.resize(view, None, fx=big, fy=big, interpolation=cv2.INTER_NEAREST)
        s = z * big
        for color, wide in (((60, 40, 36), self.road + 2.2), ((60, 200, 215), self.road + 0.9), ((60, 40, 36), self.road - 0.3)):
            mask = np.zeros(view.shape[:2], np.uint8)
            for q in self.lines():
                cv2.polylines(mask, [np.array([((x - x0) * s, (y1 - y) * s) for x, y in q], np.int32)], False, 255, int(wide * s))
            # T자 안쪽 모서리를 둥글게 하고, 길 끝은 반듯하게 자름
            c = int(self.road * 0.4 * s) | 1
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
            mask[:, int((self.main[0][0] - x0) * s):int((self.tee[0] - self.road * 0.8 - x0) * s)] &= self.keep(mask, s, x0, y1)
            mask[:int((y1 - self.ends['left'][1]) * s)] = 0
            mask[int((y1 - self.ends['right'][1]) * s):] = 0
            view[mask > 0] = color
        for q in self.lines():
            cv2.polylines(view, [np.array([((x - x0) * s, (y1 - y) * s) for x, y in q], np.int32)], False, (60, 200, 215), int(1.4 * s), cv2.LINE_AA)
        if icons:
            self.icons(view, s, x0, y1)
        return cv2.resize(view, None, fx=1.0 / big, fy=1.0 / big, interpolation=cv2.INTER_AREA)

    @staticmethod
    def poly(view, cx, cy, k, pts, fill, line=(70, 62, 58)):
        q = np.array([(cx + u * k, cy + v * k) for u, v in pts], np.int32)
        if fill is not None:
            cv2.fillPoly(view, [q], fill, cv2.LINE_AA)
        cv2.polylines(view, [q], True, line, max(1, int(0.022 * k)), cv2.LINE_AA)

    @staticmethod
    def disc(view, cx, cy, k, u, v, r, fill, line=(70, 62, 58)):
        cv2.circle(view, (int(cx + u * k), int(cy + v * k)), max(1, int(r * k)), fill, -1, cv2.LINE_AA)
        cv2.circle(view, (int(cx + u * k), int(cy + v * k)), max(1, int(r * k)), line, max(1, int(0.022 * k)), cv2.LINE_AA)

    def school_icon(self, view, cx, cy, k):
        """학교: 빨간 지붕 건물에 깃발과 시계"""
        box = lambda a, b, c, d: ((a, b), (c, b), (c, d), (a, d))
        cv2.line(view, (int(cx), int(cy - 0.40 * k)), (int(cx), int(cy - 0.66 * k)),
                 (70, 62, 58), max(1, int(0.03 * k)), cv2.LINE_AA)
        self.poly(view, cx, cy, k, ((0.02, -0.66), (0.26, -0.58), (0.02, -0.50)), (60, 60, 225))
        self.poly(view, cx, cy, k, box(-0.44, 0.34, 0.44, -0.28), (250, 248, 246))
        self.poly(view, cx, cy, k, ((-0.48, -0.26), (-0.40, -0.42), (0.40, -0.42), (0.48, -0.26)), (60, 60, 225))
        self.disc(view, cx, cy, k, 0.0, -0.12, 0.085, (250, 248, 246))
        cv2.line(view, (int(cx), int(cy - 0.12 * k)), (int(cx), int(cy - 0.175 * k)),
                 (70, 62, 58), max(1, int(0.02 * k)), cv2.LINE_AA)
        self.poly(view, cx, cy, k, box(-0.095, 0.34, 0.095, 0.08), (235, 185, 110))
        for u in (-0.30, 0.30):
            self.poly(view, cx, cy, k, box(u - 0.085, 0.14, u + 0.085, -0.04), (235, 185, 110))

    def home_icon(self, view, cx, cy, k):
        """집: 분홍 지붕에 문과 창"""
        box = lambda a, b, c, d: ((a, b), (c, b), (c, d), (a, d))
        self.poly(view, cx, cy, k, box(0.17, -0.30, 0.29, -0.56), (235, 235, 240))
        self.poly(view, cx, cy, k, box(-0.38, 0.34, 0.38, -0.06), (205, 235, 250))
        self.poly(view, cx, cy, k, ((-0.48, -0.04), (0.0, -0.50), (0.48, -0.04)), (165, 130, 245))
        self.poly(view, cx, cy, k, box(-0.11, 0.34, 0.11, 0.06), (150, 175, 235))
        self.disc(view, cx, cy, k, 0.0, 0.0, 0.07, (190, 225, 245))
        for u in (-0.30, 0.30):
            self.disc(view, cx, cy, k, u, 0.30, 0.09, (150, 205, 170))

    @staticmethod
    def hangul_font():
        """한글 글꼴 파일을 찾는다. 없으면 None"""
        for pat in ('*NanumGothicBold*', '*NanumGothic*', '*Nanum*', '*SansCJK*', '*CJK*'):
            for root in ('/usr/share/fonts', os.path.expanduser('~/.fonts')):
                q = sorted(glob.glob(os.path.join(root, '**', pat), recursive=True))
                q = [f for f in q if f.lower().endswith(('.ttf', '.ttc', '.otf'))]
                if q:
                    return q[0]
        return None

    def name(self, view, cx, cy, k, label, roman):
        """그림 아래에 이름. 한글 글꼴이 없으면 영문으로 쓴다"""
        path = self.hangul_font()
        if path:
            try:
                from PIL import Image, ImageDraw, ImageFont
                img = Image.fromarray(view)
                ImageDraw.Draw(img).text((cx, cy + 0.46 * k), label, anchor='mt',
                                         font=ImageFont.truetype(path, max(10, int(0.30 * k))),
                                         fill=(58, 62, 70))
                view[:] = np.array(img)
                return
            except Exception:
                pass
        scale = k * 0.0075
        w = cv2.getTextSize(roman, 0, scale, 2)[0][0]
        cv2.putText(view, roman, (int(cx - w / 2), int(cy + 0.70 * k)), 0, scale,
                    (70, 62, 58), max(1, int(0.035 * k)), cv2.LINE_AA)

    def icons(self, view, s, x0, y1):
        """갈림길 끝 옆에 학교와 집 그림을 놓는다"""
        for draw, side, label, roman in ((self.school_icon, self.school, '학교', 'SCHOOL'),
                                         (self.home_icon, self.home, '집', 'HOME')):
            x, y = self.ends[side][0], self.ends[side][1]
            cx, cy, k = (x + self.road * 0.5 + self.ICON * 0.62 - x0) * s, (y1 - y) * s, self.ICON * s
            draw(view, cx, cy, k)
            self.name(view, cx, cy, k, label, roman)

    def keep(self, mask, s, x0, y1):
        """출발 쪽 길 끝의 둥근 부분만 지우는 마스크"""
        a, b = int((self.main[0][0] - x0) * s), int((self.tee[0] - self.road * 0.8 - x0) * s)
        part = np.full((mask.shape[0], b - a), 255, np.uint8)
        part[:int((y1 + self.road * 0.8) * s)] = 0
        return part

    def draw(self, state, dist, width=760):
        x0, y0, x1, y1 = self.box
        z = width / (x1 - x0)
        if getattr(self, 'back', None) is None:
            self.back = self.base(z)
        self.z = z
        view = np.full((self.back.shape[0] + 60, self.back.shape[1], 3), 40, np.uint8)
        view[60:] = self.back

        def px(x, y):
            return int((x - x0) * z), int(60 + (y1 - y) * z)
        if len(self.trail) > 1:
            cv2.polylines(view, [np.array([px(q[0], q[1]) for q in self.trail], np.int32)], False, (90, 230, 90), max(3, int(1.6 * z)), cv2.LINE_AA)
        for name, q in self.mark_points().items():
            p, m = px(*q), max(7, int(2.3 * z))
            cv2.rectangle(view, (p[0] - m, p[1] - m), (p[0] + m, p[1] + m), (255, 255, 255), -1)
            cv2.rectangle(view, (p[0] - m + 3, p[1] - m + 3), (p[0] + m - 3, p[1] + m - 3), COLORS[name], -1)
            cv2.putText(view, name.upper(), (p[0] + m + 4, p[1] + 5), 0, 0.5, COLORS[name], 2, cv2.LINE_AA)
        x, y, deg = self.pose
        a = math.radians(deg)
        shape = [(0, 8), (5.5, -5), (-5.5, -5)]             # 차 = 삼각형, 뾰족한 쪽이 앞
        pts = np.array([px(x + u * math.cos(a) + v * math.sin(a), y - u * math.sin(a) + v * math.cos(a)) for u, v in shape], np.int32)
        cv2.fillPoly(view, [pts], (130, 70, 235), cv2.LINE_AA)
        cv2.polylines(view, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(view, state, (10, 24), 0, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(view, 'x %.0f  y %.0f cm   dir %.0f deg   dist %.0f cm' % (x, y, wrap(deg), dist), (10, 48), 0, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return view


def pairs(text):
    return [tuple(map(float, q.split(','))) for q in text.split()]


class MapNode(Node):
    def __init__(self):
        super().__init__('map_node')
        road = self.declare_parameter('road', 20.0).value
        front = self.declare_parameter('front', 20.0).value
        tile = self.declare_parameter('tile', -1.0).value           # 코스 한 칸 길이 (cm). 음수면 도로 폭 x 1.92
        start = self.declare_parameter('start', 10.0).value         # 출발할 때 길 끝에서 바퀴 축까지 (cm)
        school = self.declare_parameter('school', 'left').value     # 학교가 갈림길의 어느 쪽인지
        self.map, self.run, self.dist, self.state = RoadMap(road, front, tile, start, school), None, 0.0, 'WAIT'
        self.map.hold = False
        self.create_subscription(String, '/car_pose', self.on_pose, 5)
        self.create_subscription(String, '/marker', self.on_marker, 5)
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.placed = False
        self.pub_reset = self.create_publisher(Bool, '/map_reset', 1)
        if STANDARD:
            keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub_map = self.create_publisher(OccupancyGrid, '/map', keep)
            self.pub_path = self.create_publisher(Path, '/path', 1)
            self.pub_marks = self.create_publisher(MarkerArray, '/map_markers', 1)
            self.pub_tf = self.create_publisher(TFMessage, '/tf', 10)
            self.create_timer(0.1, self.send_tf)
            self.create_timer(0.5, self.send_map)

    def on_state(self, msg):
        self.state = msg.data
        # 선을 찾는 중에는 제자리에서 도는 것이므로 경로를 그리지 않는다
        self.map.hold = self.state == 'RUN SEARCH'
        if self.state in ('RUN RIGHT', 'RUN LEFT'):
            self.map.at_tee(self.state[4:].lower())

    def on_pose(self, msg):
        x, y, deg, dist, run = map(float, msg.data.split(','))
        if run != self.run:                                 # 새 출발 -> 지도 새로 그리기
            if self.run is not None and not self.placed:
                self.map.reset()
            self.run, self.placed = run, False
            self.map.raw = None
        self.dist = dist
        self.map.set_pose(x, y, deg, time.time())

    def on_marker(self, msg):
        self.map.add_marks(dict((q.split(':')[0], pairs(q.split(':')[1])[0]) for q in msg.data.split()))

    def on_click(self, event, u, v, *_):
        """지도를 누르면 그 자리에 차를 놓은 것으로 함 (멈춘 상태에서만)"""
        if event == cv2.EVENT_LBUTTONDOWN and v > 60 and not self.state.startswith('RUN'):
            x0, _, _, y1 = self.map.box
            if self.map.click(x0 + u / self.map.z, y1 - (v - 60) / self.map.z):
                self.placed = True
                self.pub_reset.publish(Bool(data=True))

    # --- ROS 표준 메시지. 그림의 오른쪽이 X, 위쪽이 Y, 단위 m
    def place(self, pose, x, y, deg=0.0):
        pose.position.x, pose.position.y = x / 100.0, y / 100.0
        a = math.radians(90 - deg) / 2
        pose.orientation.z, pose.orientation.w = math.sin(a), math.cos(a)

    def send_tf(self):
        x, y, deg = self.map.pose
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = 'map', 'base_link'
        t.transform.translation.x, t.transform.translation.y = x / 100.0, y / 100.0
        a = math.radians(90 - deg) / 2
        t.transform.rotation.z, t.transform.rotation.w = math.sin(a), math.cos(a)
        self.pub_tf.publish(TFMessage(transforms=[t]))

    def send_map(self):
        now = self.get_clock().now().to_msg()
        if getattr(self, 'grid', None) is None:             # 한 칸 1cm: 도로 0, 테두리 100, 나머지 모름
            img = self.map.base(1.0, icons=False)[::-1]
            dark = img.sum(2) < 330
            g = np.full(dark.shape, -1, np.int8)
            road = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            g[road > 0] = 0
            g[cv2.morphologyEx(road, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = 100
            self.grid = np.ascontiguousarray(g)
        g = self.grid
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = now, 'map'
        msg.info.resolution = 0.01
        msg.info.height, msg.info.width = int(g.shape[0]), int(g.shape[1])
        msg.info.origin.position.x = self.map.box[0] / 100.0
        msg.info.origin.position.y = self.map.box[1] / 100.0
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', g.tobytes())
        self.pub_map.publish(msg)
        path = Path()
        path.header.stamp, path.header.frame_id = now, 'map'
        for x, y, deg in self.map.trail:
            p = PoseStamped()
            p.header.frame_id = 'map'
            self.place(p.pose, x, y, deg)
            path.poses.append(p)
        self.pub_path.publish(path)
        marks = MarkerArray()
        wipe = Marker()
        wipe.header.frame_id, wipe.action = 'map', Marker.DELETEALL
        marks.markers.append(wipe)
        for k, (name, (x, y)) in enumerate(self.map.mark_points().items()):
            for kind, up in ((Marker.CUBE, 0.0), (Marker.TEXT_VIEW_FACING, 0.06)):
                m = Marker()
                m.header.stamp, m.header.frame_id = now, 'map'
                m.ns, m.id, m.type, m.action = name, 2 * k + (up > 0), kind, Marker.ADD
                self.place(m.pose, x, y)
                m.pose.position.z = up
                m.scale.x = m.scale.y = m.scale.z = 0.05
                b, g_, r_ = [c / 255.0 for c in COLORS[name]]
                m.color.r, m.color.g, m.color.b, m.color.a = r_, g_, b, 1.0
                m.text = name.upper()
                marks.markers.append(m)
        self.pub_marks.publish(marks)


def main():
    rclpy.init()
    node, win, shown = MapNode(), 'Road Map', 0.0
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, node.on_click)
    print('지도 창: r = 차를 출발점으로, 도로를 클릭 = 차를 그 자리로 (멈춘 상태에서), s = 지도 저장', flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if time.time() - shown < 0.15:                  # 지도는 1초에 6번 정도 새로 그림
                continue
            shown = time.time()
            view = node.map.draw(node.state, node.dist)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                node.pub_reset.publish(Bool(data=True))
            elif key == ord('s'):
                path = os.path.expanduser(time.strftime('~/marker_ws/map_%H%M%S.png'))
                cv2.imwrite(path, view)
                print('지도 저장:', path, flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
'''

LLM = r'''# -*- coding: utf-8 -*-
"""명령 노드: 명령 창(tkinter)과 웹 페이지(기본 8000번)에서 로봇을 조종한다.
   창과 페이지는 같이 뜨고 둘 다 쓸 수 있다. 창이 안 뜨면 gui:=false 로 끌 수 있다.
   버튼은 바로 실행하고, 입력칸에 친 문장만 Ollama 가 해석한다.
   발행: /run (Bool: 출발/정지), /goal (String: right 또는 left)"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

OLLAMA = 'http://127.0.0.1:11434/api/generate'
NAMES = {'go': '출발', 'stop': '긴급 정지', 'school': '학교로 가자', 'home': '집으로 가자'}

# 규칙 해석. 위에서부터 먼저 맞는 것을 쓴다 (학교/집이 '가자'보다 앞이어야 한다)
RULES = ((r'긴급|정지|멈춰|멈춤|멈추|스톱|세워|그만|stop', 'stop'),
         (r'학교|스쿨|school', 'school'),
         (r'집|home|house', 'home'),
         (r'출발|시작|가자|달려|go|start', 'go'))

PROMPT = """너는 로봇 명령 해석기다. 사용자의 한국어 문장을 아래 네 가지 중 하나로 분류한다.

go : 그냥 출발하거나 계속 달리라는 뜻
stop : 멈추라는 뜻
school : 학교로 가라는 뜻
home : 집으로 가라는 뜻

위 넷 중 어느 것도 아니면 none 이다.
설명하지 말고 {"action": "..."} 형식의 JSON 한 줄만 출력하라.

문장: %s"""


def by_rule(text):
    for pat, act in RULES:
        if re.search(pat, text, re.I):
            return act
    return None


def by_model(model, text, timeout=25.0):
    """Ollama 에 물어본다. 실패하면 None"""
    body = json.dumps({'model': model, 'prompt': PROMPT % text, 'stream': False,
                       'format': 'json', 'options': {'temperature': 0}}).encode('utf-8')
    req = urllib.request.Request(OLLAMA, body, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode('utf-8')).get('response', '')
    act = json.loads(out).get('action')
    return act if act in NAMES else None


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>로봇 명령</title>
<style>
 body{font-family:sans-serif;margin:0;padding:16px;background:#141418;color:#eee}
 h1{font-size:18px;margin:0 0 12px}
 #state{font-size:26px;font-weight:bold;padding:12px;border-radius:10px;
        background:#23232a;text-align:center;margin-bottom:14px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
 button{font-size:19px;padding:20px 8px;border:0;border-radius:10px;color:#fff;
        background:#3b5bdb;cursor:pointer}
 button:active{opacity:.6}
 .stop{background:#d93636;grid-column:1 / -1;font-size:23px;padding:26px 8px}
 .row{display:flex;gap:8px;margin-top:14px}
 input{flex:1;font-size:17px;padding:12px;border-radius:8px;border:1px solid #444;
       background:#1d1d22;color:#eee}
 #log{margin-top:14px;font-size:14px;line-height:1.7;white-space:pre-wrap;
      background:#1d1d22;border-radius:8px;padding:10px;height:230px;overflow:auto}
</style></head><body>
<h1>로봇 명령</h1>
<div id="state">...</div>
<div class="grid">
 <button class="stop" onclick="cmd('stop')">긴급 정지</button>
 <button onclick="cmd('go')">출발</button>
 <button onclick="cmd('school')">학교로 가자</button>
 <button onclick="cmd('home')" style="grid-column:1 / -1">집으로 가자</button>
</div>
<div class="row">
 <input id="t" placeholder="한국어로 입력 (예: 학교로 가줘)"
        onkeydown="if(event.key=='Enter')say()">
 <button onclick="say()" style="padding:12px 18px;font-size:16px">전송</button>
</div>
<div id="log"></div>
<script>
function cmd(a){fetch('/cmd?a='+a).then(tick)}
function say(){var e=document.getElementById('t');var v=e.value.trim();
 if(!v)return; e.value=''; fetch('/say?t='+encodeURIComponent(v)).then(tick)}
function tick(){fetch('/state').then(r=>r.json()).then(function(d){
 document.getElementById('state').textContent=d.state;
 var g=document.getElementById('log'); g.textContent=d.log.join('\\n');
 g.scrollTop=g.scrollHeight})}
setInterval(tick,600); tick();
</script></body></html>"""


class Panel(object):
    """명령 창. 버튼은 지도 창과 같은 화면에 뜬다"""
    BIG = ('', 15, 'bold')

    def __init__(self, node):
        import tkinter as tk
        self.tk, self.node = tk, node
        self.root = tk.Tk()
        self.root.title('Command')
        self.root.configure(bg='#141418')
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.state = tk.Label(self.root, text='...', font=('', 20, 'bold'),
                              fg='#7ef07e', bg='#23232a', pady=10)
        self.state.pack(fill='x', padx=10, pady=(10, 8))
        self.button('긴급 정지', 'stop', '#d93636', 3).pack(fill='x', padx=10)
        row = tk.Frame(self.root, bg='#141418')
        row.pack(fill='x', padx=10, pady=8)
        for text, act in (('출발', 'go'), ('학교로 가자', 'school'), ('집으로 가자', 'home')):
            self.button(text, act, '#3b5bdb', 2, row).pack(side='left', fill='x',
                                                           expand=True, padx=3)
        bar = tk.Frame(self.root, bg='#141418')
        bar.pack(fill='x', padx=10)
        self.entry = tk.Entry(bar, font=('', 13), bg='#1d1d22', fg='#eee',
                              insertbackground='#eee')
        self.entry.pack(side='left', fill='x', expand=True)
        self.entry.bind('<Return>', lambda e: self.say())
        tk.Button(bar, text='전송', font=('', 11), command=self.say).pack(side='left', padx=4)
        self.log = tk.Text(self.root, height=10, font=('', 10), bg='#1d1d22', fg='#ddd',
                           relief='flat', wrap='word')
        self.log.pack(fill='both', expand=True, padx=10, pady=10)
        self.shown = -1

    def button(self, text, act, color, height, parent=None):
        return self.tk.Button(parent or self.root, text=text, font=self.BIG, height=height,
                              bg=color, fg='white', activebackground=color, relief='flat',
                              command=lambda: self.node.put(act, ' (버튼)'))

    def say(self):
        text = self.entry.get().strip()
        self.entry.delete(0, 'end')
        if text:
            threading.Thread(target=self.node.interpret, args=(text,), daemon=True).start()

    def close(self):
        root, self.root = self.root, None
        root.destroy()

    def update(self):
        """ROS 타이머에서 부른다. 창을 닫았으면 아무것도 하지 않는다"""
        if self.root is None:
            return
        try:
            self.state.config(text=self.node.state)
            with self.node.lock:
                lines = list(self.node.log)
            if len(lines) != self.shown:
                self.shown = len(lines)
                self.log.delete('1.0', 'end')
                self.log.insert('end', '\n'.join(lines[-30:]))
                self.log.see('end')
            self.root.update()
        except Exception:
            self.root = None


class Commander(Node):
    def __init__(self):
        super().__init__('llm_node')
        self.port = int(self.declare_parameter('port', 8000).value)
        self.model = self.declare_parameter('model', 'qwen2.5:1.5b').value
        # 갈림길에서 어느 쪽이 학교이고 어느 쪽이 집인지. 반대로 가면 이 두 줄을 서로 바꾸면 된다
        self.side = {'school': self.declare_parameter('school', 'left').value,
                     'home': self.declare_parameter('home', 'right').value}
        self.pub_run = self.create_publisher(Bool, '/run', 1)
        self.pub_goal = self.create_publisher(String, '/goal', 1)
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.state, self.log, self.queue = 'WAIT', [], []
        self.lock = threading.Lock()
        self.create_timer(0.1, self.work)
        self.panel = None
        if self.declare_parameter('gui', True).value:
            try:
                self.panel = Panel(self)
                self.create_timer(0.05, self.panel.update)
                print('명령 창을 띄웠습니다.', flush=True)
            except Exception as e:
                print('[주의] 명령 창을 못 띄웠습니다 (%s). 웹 페이지를 쓰세요.' % e, flush=True)
        self.serve()

    # --- 기록
    def note(self, text):
        with self.lock:
            self.log = (self.log + ['%s  %s' % (time.strftime('%H:%M:%S'), text)])[-60:]
        print(text, flush=True)

    def on_state(self, msg):
        self.state = msg.data

    # --- 명령을 모았다가 ROS 흐름 안에서 실행 (웹 thread 에서 바로 발행하지 않는다)
    def put(self, action, how):
        if action not in NAMES:
            self.note('[무시] 무슨 명령인지 모르겠습니다')
            return False
        with self.lock:
            self.queue.append(action)
        self.note('%s%s' % (NAMES[action], how))
        return True

    def work(self):
        with self.lock:
            todo, self.queue = self.queue, []
        for action in todo:
            if action == 'stop':
                self.pub_run.publish(Bool(data=False))
            else:
                if action in self.side:
                    self.pub_goal.publish(String(data=self.side[action]))
                self.pub_run.publish(Bool(data=True))

    # --- 자유 문장 해석: 모델 먼저, 실패하면 규칙
    def interpret(self, text):
        try:
            act = by_model(self.model, text)
            if act:
                return self.put(act, ' (모델 해석: "%s")' % text)
            self.note('[모델] 분류 실패 -> 규칙으로 해석')
        except Exception as e:
            self.note('[모델 오류] %s -> 규칙으로 해석' % e)
        act = by_rule(text)
        if act:
            return self.put(act, ' (규칙 해석: "%s")' % text)
        self.note('[거부] "%s" 를 이해하지 못했습니다. 버튼을 쓰거나 다시 말해 주세요.' % text)
        return False

    # --- 웹 서버
    def serve(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, body, kind='text/html'):
                raw = body.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', kind + '; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path == '/state':
                    with node.lock:
                        return self.send(json.dumps({'state': node.state, 'log': node.log}),
                                         'application/json')
                if u.path == '/cmd':
                    node.put(q.get('a', [''])[0], ' (버튼)')
                    return self.send('{}', 'application/json')
                if u.path == '/say':
                    node.interpret(q.get('t', [''])[0][:200])
                    return self.send('{}', 'application/json')
                return self.send(PAGE)

        srv = ThreadingHTTPServer(('0.0.0.0', self.port), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.srv = srv
        print('명령 페이지: http://<젯슨IP>:%d  (버튼 4개 + 한국어 입력)' % self.port, flush=True)


def main():
    rclpy.init()
    node = None
    try:
        node = Commander()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node and getattr(node, 'srv', None):
            node.srv.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
'''

RVIZ = '''Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Class: ""
  Displays:
    - {Class: rviz_default_plugins/Grid, Name: Grid, Enabled: true, Cell Size: 0.2, Plane Cell Count: 20, Color: 90; 90; 90}
    - Class: rviz_default_plugins/Map
      Name: Map
      Enabled: true
      Alpha: 0.9
      Color Scheme: map
      Topic: {Value: /map, Depth: 1, Durability Policy: Transient Local, History Policy: Keep Last, Reliability Policy: Reliable}
      Update Topic: {Value: /map_updates, Depth: 1, Durability Policy: Volatile, History Policy: Keep Last, Reliability Policy: Reliable}
    - Class: rviz_default_plugins/Path
      Name: Path
      Enabled: true
      Color: 25; 220; 25
      Line Style: Billboards
      Line Width: 0.015
      Topic: {Value: /path, Depth: 1, Durability Policy: Volatile, History Policy: Keep Last, Reliability Policy: Reliable}
    - Class: rviz_default_plugins/MarkerArray
      Name: Markers
      Enabled: true
      Topic: {Value: /map_markers, Depth: 1, Durability Policy: Volatile, History Policy: Keep Last, Reliability Policy: Reliable}
    - {Class: rviz_default_plugins/Axes, Name: Car, Enabled: true, Reference Frame: base_link, Length: 0.15, Radius: 0.015}
  Enabled: true
  Global Options: {Background Color: 48; 48; 48, Fixed Frame: map, Frame Rate: 10}
  Tools:
    - Class: rviz_default_plugins/MoveCamera
  Value: true
  Views:
    Current: {Class: rviz_default_plugins/TopDownOrtho, Name: Current View, Scale: 400, X: 0.6, Y: -0.4, Angle: 0}
Window Geometry: {Height: 700, Width: 900}
'''

LAUNCH = r'''import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    values = [('right_id', '100', int), ('left_id', '200', int),
              ('road', '20.0', float), ('front', '20.0', float), ('track', '9.0', float),
              ('look', '9.0', float), ('after', '-1.0', float), ('turn_deg', '90.0', float), ('stop_at', '5.0', float),
              ('go', 'right', str), ('fork', 'true', bool),
              ('tile', '-1.0', float), ('start', '10.0', float),
              ('port', '8000', int), ('model', 'qwen2.5:1.5b', str),
              ('school', 'left', str), ('home', 'right', str), ('gui', 'true', bool)]
    p = {n: ParameterValue(LaunchConfiguration(n), value_type=t) for n, _, t in values}
    vision = Node(package='marker_drive', executable='vision_node', output='screen', emulate_tty=True,
                  parameters=[{k: p[k] for k in ('right_id', 'left_id', 'road', 'front', 'fork')}])
    drive = Node(package='marker_drive', executable='drive_node', output='screen', emulate_tty=True,
                 parameters=[{k: p[k] for k in ('road', 'front', 'track', 'look', 'after', 'turn_deg', 'stop_at', 'go')}])
    # 지도 노드만 NumPy 1.26 을 씀 (ROS 지도 메시지가 NumPy 2 와 안 맞을 수 있어서). 폴더가 없으면 그냥 실행
    old_numpy = os.path.expanduser('~/yolo_np')
    env = {'PYTHONPATH': old_numpy + ':' + os.environ.get('PYTHONPATH', '')} if os.path.isdir(old_numpy) else {}
    mapper = Node(package='marker_drive', executable='map_node', output='screen', emulate_tty=True,
                  additional_env=env, parameters=[{k: p[k] for k in ('road', 'front', 'tile', 'start', 'school')}])
    brain = Node(package='marker_drive', executable='llm_node', output='screen', emulate_tty=True,
                 parameters=[{k: p[k] for k in ('port', 'model', 'school', 'home', 'gui')}])
    config = os.path.join(get_package_share_directory('marker_drive'), 'rviz', 'map.rviz')
    rviz = Node(package='rviz2', executable='rviz2', arguments=['-d', config],
                condition=IfCondition(LaunchConfiguration('rviz')))
    return LaunchDescription([DeclareLaunchArgument('rviz', default_value='false')] + [
        DeclareLaunchArgument(n, default_value=d) for n, d, _ in values] + [
        vision, drive, mapper, brain, rviz,
        RegisterEventHandler(OnProcessExit(target_action=vision, on_exit=[EmitEvent(event=Shutdown())]))])
'''

SETUP = '''from setuptools import setup

setup(
    name='marker_drive',
    version='0.1.0',
    packages=['marker_drive'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/marker_drive']),
        ('share/marker_drive', ['package.xml']),
        ('share/marker_drive/launch', ['launch/mission.launch.py']),
        ('share/marker_drive/rviz', ['rviz/map.rviz']),
    ],
    install_requires=['setuptools'],
    maintainer='jetson',
    maintainer_email='jetson@example.com',
    description='Lane and marker driving',
    license='MIT',
    entry_points={'console_scripts': [
        'vision_node = marker_drive.vision_node:main',
        'drive_node = marker_drive.drive_node:main',
        'map_node = marker_drive.map_node:main',
        'llm_node = marker_drive.llm_node:main',
    ]},
)
'''

XML = '''<?xml version="1.0"?>
<package format="3">
  <name>marker_drive</name>
  <version>0.1.0</version>
  <description>Lane and marker driving</description>
  <maintainer email="jetson@example.com">jetson</maintainer>
  <license>MIT</license>
  <exec_depend>rclpy</exec_depend>
  <exec_depend>std_msgs</exec_depend>
  <exec_depend>launch_ros</exec_depend>
  <exec_depend>nav_msgs</exec_depend>
  <exec_depend>geometry_msgs</exec_depend>
  <exec_depend>visualization_msgs</exec_depend>
  <exec_depend>tf2_msgs</exec_depend>
  <export><build_type>ament_python</build_type></export>
</package>
'''

FILES = {
    'marker_drive/__init__.py': '',
    'marker_drive/vision_node.py': VISION,
    'marker_drive/drive_node.py': DRIVE,
    'marker_drive/map_node.py': MAPPER,
    'marker_drive/llm_node.py': LLM,
    'rviz/map.rviz': RVIZ,
    'launch/mission.launch.py': LAUNCH,
    'resource/marker_drive': '',
    'package.xml': XML,
    'setup.py': SETUP,
    'setup.cfg': '[develop]\nscript_dir=$base/lib/marker_drive\n[install]\ninstall_scripts=$base/lib/marker_drive\n',
}


def main():
    path = os.path.join(HOME, 'face_cam', 'lane.py')
    text = open(path, encoding='utf-8').read() if os.path.isfile(path) else ''
    if 'class OuterLane' not in text:
        sys.exit('[중단] ~/face_cam/lane.py 가 바깥쪽 선 버전이 아닙니다. 보내 드린 lane.py 로 먼저 바꿔 주세요.')
    old = '    e = (np.mean([q[0] for q in rows]) - W / 2) / (W / 2)\n'
    new = ('    use = [q for q in rows if q[1] >= H * 0.7] or rows      # 가까운 선 위주로 (커브 안쪽으로 파고들지 않게)\n'
           '    e = (np.mean([q[0] for q in use]) - W / 2) / (W / 2)\n')
    if old in text:
        with open(os.path.join(HOME, 'face_cam', 'lane_before_course.py'), 'w', encoding='utf-8') as f:
            f.write(text)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text.replace(old, new))
        print('lane.py 커브 주행 보완 (이전 파일은 lane_before_course.py)')
    elif new not in text:
        print('[주의] lane.py 내용이 달라 커브 보완은 넣지 못했습니다.')
    for name, body in FILES.items():
        p = os.path.join(PKG, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(body)
    print('패키지 생성:', PKG, '/ 버전: 실시간 지도 3 + 명령 창·웹 + 갈림길 인식 + 경로 보정')
    if '--no-build' in sys.argv:
        return
    cmd = 'source /opt/ros/humble/setup.bash && cd "%s" && colcon build --packages-select marker_drive' % WS
    if subprocess.call(['bash', '-c', cmd]):
        sys.exit('[빌드 실패] 위의 내용을 보내 주세요.')
    print('\n빌드 완료! 실행 방법:\n  source ~/marker_ws/install/setup.bash\n  ros2 launch marker_drive mission.launch.py')


if __name__ == '__main__':
    main()
