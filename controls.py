import time
import numpy as np

SPIN_DRAG =.45
SPIN_FRICTION = .18
SWIPE_GAIN = 4.0  # rad/s per image-height/second of fingertip motion.
MAX_SPIN_SPEED = 9.0
DEFAULT_SPIN_SPEED = -1.2
POSE_GRACE = .2  # Bridge brief landmark/pose dropouts.


def palm_size(points):
    return max(np.linalg.norm(points[0] - points[9]), .025)


def detect_pinches(hands, aspect, pinching):
    active = {}
    current = {}
    for label, points in hands.items():
        p = np.asarray(points)[:, :2]
        metric = p * [aspect, 1]
        gap = np.linalg.norm(metric[4]-metric[8]) / palm_size(metric)
        threshold = .50 if pinching.get(label, False) else .35
        current[label] = gap < threshold
        if current[label]:
            active[label] = (p[4] + p[8]) / 2
    return active, current


MIN_ZOOM = 1.0
MAX_ZOOM = 6.0
ZOOM_GAIN = 4.0


def thumb_up(points, aspect):
    p = np.asarray(points)[:, :2] * [aspect, 1]
    palm = palm_size(p)
    return (
        np.linalg.norm(p[4] - p[0]) > 1.08 * np.linalg.norm(p[3] - p[0])
        and p[4, 1] < p[3, 1] - .03 * palm
    )


def index_up(points, aspect):
    p = np.asarray(points)[:, :2] * [aspect, 1]
    palm = palm_size(p)
    index_extended = (
        np.linalg.norm(p[8] - p[0]) > 1.08 * np.linalg.norm(p[6] - p[0])
        and p[8, 1] < p[6, 1] - .03 * palm
    )
    middle_down = p[12, 1] > p[10, 1]
    return index_extended and middle_down and not thumb_up(points, aspect)


class Controls:
    def __init__(self):
        self.reset()

    def reset(self):
        self.visible = False
        self.armed = False
        self.yaw, self.pitch = 0.0, 0.12
        self.center = np.array([.5, .5])
        self.diameter = .25
        self.zoom = MIN_ZOOM
        self.pinching = {}
        self.last_time = None
        self.spin_speed = 0.0
        self.pitch_speed = 0.0
        self.swipe_anchor = None
        self.zoom_anchor = None
        self.last_pose_time = -float("inf")
        self.pose_pincher = None

    @property
    def spinning(self):
        return self.spin_speed != 0 or self.pitch_speed != 0

    def update(self, hands, aspect=16/9, now=None):
        now = time.perf_counter() if now is None else now
        dt = 0.0 if self.last_time is None else max(0.0, now-self.last_time)
        self.last_time = now
        active, self.pinching = detect_pinches(hands, aspect, self.pinching)
        if len(active) == 2:
            self._update_globe(active, aspect)
            return
        self.armed = False
        self._update_spin(hands, active, aspect, now, dt)
        self._update_zoom(hands, active, aspect, dt)

    def _update_globe(self, active, aspect):
        self.spin_speed = 0.0
        self.pitch_speed = 0.0
        self.last_pose_time = -float("inf")
        self.pose_pincher = None
        self.swipe_anchor = None
        self.zoom_anchor = None
        a,b = active.values()
        distance = float(np.linalg.norm((a-b)*[aspect,1]))
        if not self.visible:
            if distance < .18:
                self.armed = True
            if self.armed and distance > .25:
                self.visible = True
                self.center = (a+b)/2
                self.diameter = distance*.85
        else:
            self.center += ((a+b)/2-self.center)*.35
            self.diameter += (distance*.85-self.diameter)*.35

    @staticmethod
    def _coast_axis(angle, speed_val, dt):
        speed = abs(speed_val)
        if speed == 0 or dt <= 0:
            return angle, speed_val
        sign = 1.0 if speed_val > 0 else -1.0
        offset = SPIN_FRICTION/SPIN_DRAG
        stop_time = np.log1p(speed/offset)/SPIN_DRAG
        elapsed = min(dt, stop_time)
        decay = np.exp(-SPIN_DRAG*elapsed)
        angle += sign * ((speed+offset)*(1-decay)/SPIN_DRAG-offset*elapsed)
        new_speed = 0.0 if dt >= stop_time else sign * ((speed+offset)*decay-offset)
        return angle, new_speed

    def coast(self, dt):
        self.yaw, self.spin_speed = self._coast_axis(self.yaw, self.spin_speed, dt)
        pitch, self.pitch_speed = self._coast_axis(self.pitch, self.pitch_speed, dt)
        self.pitch = float(np.clip(pitch, -1.45, 1.45))

    def _update_spin(self, hands, active, aspect, now, dt):
        pointer = next((label for label,p in hands.items()
                        if label not in active and thumb_up(p,aspect)),None)
        swipe_speed = None
        tilt_speed = None
        valid_pose = self.visible and len(active) == 1 and pointer is not None
        if valid_pose:
            self.last_pose_time = now
            self.pose_pincher = next(iter(active))
            x = float(hands[pointer][4,0])*aspect
            y = float(hands[pointer][4,1])
            if self.swipe_anchor is not None and self.swipe_anchor[0] == pointer:
                dx = x-self.swipe_anchor[1]
                dy = y-self.swipe_anchor[2]
                if 0 < dt <= .15:
                    if 0 < abs(dx) < .15:
                        vx = dx/dt
                        if abs(vx) > .08:
                            swipe_speed = float(np.clip(SWIPE_GAIN*vx, -MAX_SPIN_SPEED, MAX_SPIN_SPEED))
                    if 0 < abs(dy) < .15:
                        vy = dy/dt
                        if abs(vy) > .08:
                            tilt_speed = float(np.clip(SWIPE_GAIN*vy, -MAX_SPIN_SPEED, MAX_SPIN_SPEED))
            self.swipe_anchor = (pointer,x,y)
        else:
            self.swipe_anchor = None
        if self.visible:
            sustain = valid_pose or (len(active) == 1 and self.pose_pincher in active
                                     and now-self.last_pose_time <= POSE_GRACE)
            if sustain:
                if swipe_speed is not None:
                    self.spin_speed = swipe_speed
                elif tilt_speed is None and abs(self.spin_speed) < .08 and abs(self.pitch_speed) < .08:
                    self.spin_speed = DEFAULT_SPIN_SPEED
                if tilt_speed is not None:
                    self.pitch_speed = tilt_speed
                step = min(dt,.15)
                self.yaw += self.spin_speed*step
                self.pitch = float(np.clip(self.pitch + self.pitch_speed*step, -1.45, 1.45))
            else:
                self.coast(dt)

    def _update_zoom(self, hands, active, aspect, dt):
        zoomer = next((label for label,p in hands.items()
                       if label not in active and index_up(p,aspect)),None)
        if self.visible and len(active) == 1 and zoomer is not None:
            y = float(hands[zoomer][8,1])
            if self.zoom_anchor is not None and self.zoom_anchor[0] == zoomer:
                dy = y-self.zoom_anchor[1]
                if 0 < dt <= .15 and abs(dy) < .15:
                    self.zoom = float(np.clip(self.zoom * np.exp(-dy * ZOOM_GAIN), MIN_ZOOM, MAX_ZOOM))
            self.zoom_anchor = (zoomer, y)
        else:
            self.zoom_anchor = None
