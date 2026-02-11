# -*- coding: utf-8 -*-
"""
Kivy 原生 Camera + TFLite(PyJNIus) 單檔版
- 無 OpenCV
- 左：即時影像 + 點選4點（透視）
- 中：透視黑畫布 + 軌跡
- 右：PET / LSTM信心 / FPS / 配對 / 狀態

重點：
1) 僅在 Android 環境初始化 PyJNIus 與 ToneGenerator。
2) 模型不存在或推論失敗時不崩潰，會顯示狀態訊息。
3) 可直接作為 buildozer 的 main.py 使用。
"""

import os
import time
import math
import threading
from collections import deque, defaultdict
from dataclasses import dataclass

import numpy as np

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.graphics import Color, Rectangle
from kivy.uix.image import Image
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.widget import Widget
from kivy.uix.camera import Camera
from kivy.utils import platform

MAP_W, MAP_H = 640, 640
PERSON_CLASS_IDS = {0}
CAR_CLASS_IDS = {1, 2, 3, 4}
YOLO_TFLITE = "best_yolov11_4_float16.tflite"
LSTM_TFLITE = "collision.tflite"


def _android_classes():
    """僅 Android 時載入 Java 類別。"""
    if platform != "android":
        return None
    from jnius import autoclass

    return {
        "ToneGenerator": autoclass("android.media.ToneGenerator"),
        "AudioManager": autoclass("android.media.AudioManager"),
        "Interpreter": autoclass("org.tensorflow.lite.Interpreter"),
        "ByteBuffer": autoclass("java.nio.ByteBuffer"),
        "FileInputStream": autoclass("java.io.FileInputStream"),
    }


class AndroidBeeper:
    def __init__(self, cooldown=2.0):
        self.cooldown = float(cooldown)
        self.last = 0.0
        self.lock = threading.Lock()
        self.tg = None
        classes = _android_classes()
        if classes:
            self.tg = classes["ToneGenerator"](classes["AudioManager"].STREAM_MUSIC, 100)

    def set_cooldown(self, v):
        self.cooldown = float(v)

    def beep_triplet(self, ms=120, gap=0.1):
        if self.tg is None:
            return
        with self.lock:
            now = time.time()
            if now - self.last < self.cooldown:
                return
            self.last = now
            threading.Thread(target=self._run, args=(int(ms), float(gap)), daemon=True).start()

    def _run(self, ms, gap):
        for _ in range(3):
            self.tg.startTone(self.tg.TONE_PROP_BEEP, ms)
            time.sleep(ms / 1000.0 + gap)


def load_tflite_interpreter(model_path):
    classes = _android_classes()
    if not classes:
        return None
    if not os.path.exists(model_path):
        return None

    fis = classes["FileInputStream"](model_path)
    size = fis.available()
    arr = bytearray(size)
    fis.read(arr)
    buf = classes["ByteBuffer"].wrap(arr)
    return classes["Interpreter"](buf)


def order_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def get_perspective_transform(src, dst):
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    A = np.array(A, dtype=np.float32)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def perspective_transform_points(pts, H):
    pts = np.array(pts, dtype=np.float32)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts, ones])
    out = hom @ H.T
    out = out[:, :2] / out[:, 2:3]
    return out


class ClickableImage(Image):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.on_point = None

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        if self.texture is None:
            return True

        tex_w, tex_h = self.texture.size
        w, h = self.size
        x0, y0 = self.pos

        scale = min(w / tex_w, h / tex_h)
        disp_w = tex_w * scale
        disp_h = tex_h * scale
        pad_x = (w - disp_w) / 2.0
        pad_y = (h - disp_h) / 2.0

        rel_x = touch.x - x0 - pad_x
        rel_y = touch.y - y0 - pad_y

        if rel_x < 0 or rel_y < 0 or rel_x > disp_w or rel_y > disp_h:
            return True

        img_x = rel_x / scale
        img_y = rel_y / scale
        img_y = tex_h - img_y

        if self.on_point:
            self.on_point((float(img_x), float(img_y)))
        return True


@dataclass
class TrackItem:
    tid: int
    cls: int
    conf: float
    cx: float
    cy: float
    mx: float = None
    my: float = None
    in_roi: bool = False


class SimpleTracker:
    def __init__(self, max_lost=20, max_dist=120):
        self.next_id = 1
        self.tracks = {}
        self.max_lost = max_lost
        self.max_dist = max_dist

    def set_params(self, max_lost=None, max_dist=None):
        if max_lost is not None:
            self.max_lost = int(max_lost)
        if max_dist is not None:
            self.max_dist = float(max_dist)

    def update(self, detections):
        results = []
        used = set()

        for det in detections:
            cx, cy = det["cx"], det["cy"]
            best = None
            best_d = 1e18
            for tid, t in self.tracks.items():
                if tid in used:
                    continue
                d = (t["cx"] - cx) ** 2 + (t["cy"] - cy) ** 2
                if d < best_d:
                    best_d = d
                    best = tid

            if best and math.sqrt(best_d) <= self.max_dist:
                self.tracks[best] = {"cx": cx, "cy": cy, "lost": 0}
                used.add(best)
                results.append({**det, "id": best})
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"cx": cx, "cy": cy, "lost": 0}
                used.add(tid)
                results.append({**det, "id": tid})

        dead = []
        for tid, t in self.tracks.items():
            if tid not in used:
                t["lost"] += 1
                if t["lost"] > self.max_lost:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        return results


class LstmRunner:
    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.input_idx = None
        self.output_idx = None
        if interpreter is not None:
            self.input_idx = interpreter.getInputTensor(0).index()
            self.output_idx = interpreter.getOutputTensor(0).index()

    def predict_detail(self, seq_4x4):
        if self.interpreter is None:
            return {"score": 0.0, "safe": 1.0, "minor": 0.0, "severe": 0.0}

        x = seq_4x4.astype(np.float32)[None, ...]

        self.interpreter.resizeInput(self.input_idx, x.shape)
        self.interpreter.allocateTensors()
        self.interpreter.setInput(self.input_idx, x)
        self.interpreter.invoke()
        y = np.array(self.interpreter.getOutput(self.output_idx))

        if y.ndim == 2 and y.shape[1] == 3:
            safe = float(y[0][0])
            minor = float(y[0][1])
            severe = float(y[0][2])
            score = minor + severe
            return {"score": score, "safe": safe, "minor": minor, "severe": severe}

        if y.ndim == 2 and y.shape[1] == 2:
            score = float(y[0][1])
            return {"score": score, "safe": None, "minor": None, "severe": None}

        score = float(np.squeeze(y))
        return {"score": score, "safe": None, "minor": None, "severe": None}


class ProbBar(Widget):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.safe = 0
        self.minor = 0
        self.severe = 0

    def update(self, safe, minor, severe):
        if safe is None:
            safe = minor = severe = 0
        self.safe = float(safe)
        self.minor = float(minor)
        self.severe = float(severe)
        self.canvas.clear()
        w, h = self.size
        total = self.safe + self.minor + self.severe
        if total <= 1e-9:
            total = 1
        sw = w * (self.safe / total)
        mw = w * (self.minor / total)
        rw = w * (self.severe / total)
        with self.canvas:
            Color(0, 1, 0)
            Rectangle(pos=self.pos, size=(sw, h))
            Color(1, 1, 0)
            Rectangle(pos=(self.x + sw, self.y), size=(mw, h))
            Color(1, 0, 0)
            Rectangle(pos=(self.x + sw + mw, self.y), size=(rw, h))


class FinalApp(App):
    def build(self):
        self.title = "即時車禍預測（Kivy原生Camera版）"

        self.cfg = {
            "yolo_conf": 0.45,
            "th": 0.7,
            "topk": 1,
            "grid": 48,
            "offset0": 0,
            "offset1": 3,
            "offset2": 6,
            "offset3": 9,
            "trk_max_lost": 20,
            "trk_max_dist": 120,
            "beep_edge": True,
            "beep_cd": 2.0,
            "pet_on": True,
            "pet_fps": 30.0,
            "pet_min_dist": 90.0,
            "trail_len": 400,
        }

        self.src_points = []
        self.M = None
        self.frame_idx = 0
        self.track_history = defaultdict(lambda: deque(maxlen=int(self.cfg["trail_len"])))
        self.prev_is_danger = False
        self.err_msg = ""

        base = os.getcwd()
        self.yolo_interpreter = load_tflite_interpreter(os.path.join(base, YOLO_TFLITE))
        self.lstm_interpreter = load_tflite_interpreter(os.path.join(base, LSTM_TFLITE))

        self.yolo_in = None
        self.yolo_out = None
        if self.yolo_interpreter is not None:
            self.yolo_in = self.yolo_interpreter.getInputTensor(0).index()
            self.yolo_out = self.yolo_interpreter.getOutputTensor(0).index()
        else:
            self.err_msg = "YOLO模型未載入（確認模型檔案與 Android TensorFlow Lite 依賴）"

        self.lstm = LstmRunner(self.lstm_interpreter)
        self.tracker = SimpleTracker(self.cfg["trk_max_lost"], self.cfg["trk_max_dist"])
        self.beeper = AndroidBeeper(self.cfg["beep_cd"])

        root = BoxLayout(orientation="horizontal", spacing=6, padding=6)

        left = BoxLayout(orientation="vertical", size_hint=(0.46, 1), spacing=6)
        self.cam = Camera(play=True, resolution=(640, 480))
        self.img = ClickableImage(allow_stretch=True, keep_ratio=True)
        self.img.on_point = self.on_point
        left.add_widget(self.img)

        btn = BoxLayout(size_hint=(1, None), height=44, spacing=6)
        btn.add_widget(Button(text="重設4點", on_press=self.reset))
        btn.add_widget(Button(text="套用透視", on_press=self.apply))
        left.add_widget(btn)

        self.lbl_points = Label(text="點選4點:0/4", size_hint=(1, None), height=28)
        left.add_widget(self.lbl_points)

        mid = BoxLayout(orientation="vertical", size_hint=(0.34, 1), spacing=6)
        self.mapimg = Image(allow_stretch=True, keep_ratio=True)
        mid.add_widget(self.mapimg)

        right = BoxLayout(orientation="vertical", size_hint=(0.20, 1), spacing=6)
        self.prob_bar = ProbBar(size_hint=(1, None), height=24)
        right.add_widget(self.prob_bar)
        self.lbl_status = Label(text="狀態:-", size_hint=(1, None), height=32)
        self.lbl_pet = Label(text="PET:-", size_hint=(1, None), height=32)
        self.lbl_prob = Label(text="信心:-", size_hint=(1, None), height=32)
        self.lbl_pair = Label(text="Pair:-", size_hint=(1, None), height=32)
        self.lbl_fps = Label(text="FPS:-", size_hint=(1, None), height=32)
        self.lbl_err = Label(text=self.err_msg, size_hint=(1, None), height=72)
        for w in [self.lbl_status, self.lbl_pet, self.lbl_prob, self.lbl_pair, self.lbl_fps, self.lbl_err]:
            right.add_widget(w)

        root.add_widget(left)
        root.add_widget(mid)
        root.add_widget(right)

        Clock.schedule_interval(self.update, 1 / 30)
        return root

    def on_point(self, pt):
        if len(self.src_points) >= 4:
            return
        self.src_points.append(pt)
        self.lbl_points.text = f"點選4點:{len(self.src_points)}/4"

    def reset(self, *_):
        self.src_points = []
        self.M = None
        self.lbl_points.text = "點選4點:0/4"

    def apply(self, *_):
        if len(self.src_points) != 4:
            self.lbl_points.text = f"需要4點:{len(self.src_points)}/4"
            return
        src = order_points(self.src_points)
        dst = np.array([[0, 0], [MAP_W - 1, 0], [MAP_W - 1, MAP_H - 1], [0, MAP_H - 1]], np.float32)
        self.M = get_perspective_transform(src, dst)
        self.lbl_points.text = "透視已套用"

    def grab_frame(self):
        if not self.cam.texture:
            return None
        tex = self.cam.texture
        w, h = tex.size
        frame = np.frombuffer(tex.pixels, dtype=np.uint8).reshape(h, w, 4)
        frame = frame[:, :, :3]
        frame = np.flipud(frame)
        return frame

    def run_yolo(self, frame):
        if self.yolo_interpreter is None:
            return []

        img = self.resize_np(frame, 640, 640)
        inp = (img.astype(np.float32) / 255.0)[None, ...]

        self.yolo_interpreter.resizeInput(self.yolo_in, inp.shape)
        self.yolo_interpreter.allocateTensors()
        self.yolo_interpreter.setInput(self.yolo_in, inp)
        self.yolo_interpreter.invoke()

        out = np.array(self.yolo_interpreter.getOutput(self.yolo_out)).reshape(-1)
        valid_len = (len(out) // 6) * 6
        out = out[:valid_len]

        dets = []
        for i in range(0, valid_len, 6):
            x, y, bw, bh, conf, cls = out[i : i + 6]
            if conf < self.cfg["yolo_conf"]:
                continue
            dets.append(
                {
                    "cls": int(cls),
                    "conf": float(conf),
                    "cx": float(x + bw / 2.0),
                    "cy": float(y + bh / 2.0),
                }
            )
        return dets

    @staticmethod
    def resize_np(img, w, h):
        ih, iw = img.shape[:2]
        ys = (np.linspace(0, ih - 1, h)).astype(np.int32)
        xs = (np.linspace(0, iw - 1, w)).astype(np.int32)
        return img[ys][:, xs]

    def build_seq(self, car_id, ped_id, frame_idx):
        offs = [self.cfg["offset0"], self.cfg["offset1"], self.cfg["offset2"], self.cfg["offset3"]]
        hc = list(self.track_history.get(car_id, []))
        hp = list(self.track_history.get(ped_id, []))
        if len(hc) < 10 or len(hp) < 10:
            return None
        c_map = {f: (x, y) for (f, x, y) in hc}
        p_map = {f: (x, y) for (f, x, y) in hp}

        seq = []
        for off in offs:
            f = frame_idx - off
            if f not in c_map or f not in p_map:
                return None
            cx, cy = c_map[f]
            px, py = p_map[f]
            seq.append([cx / MAP_W, cy / MAP_H, px / MAP_W, py / MAP_H])
        return np.array(seq, dtype=np.float32)

    def estimate_pet(self, car_id, ped_id):
        fps = float(self.cfg["pet_fps"])
        min_d = float(self.cfg["pet_min_dist"])
        hc = list(self.track_history.get(car_id, []))
        hp = list(self.track_history.get(ped_id, []))
        if len(hc) < 2 or len(hp) < 2:
            return None

        (_, cx1, cy1), (_, cx2, cy2) = hc[-2], hc[-1]
        (_, px1, py1), (_, px2, py2) = hp[-2], hp[-1]

        vcx, vcy = cx2 - cx1, cy2 - cy1
        vpx, vpy = px2 - px1, py2 - py1
        if vcx * vcx + vcy * vcy < 1e-3 or vpx * vpx + vpy * vpy < 1e-3:
            return None

        rx, ry = (px2 - cx2), (py2 - cy2)
        rvx, rvy = (vpx - vcx), (vpy - vcy)
        denom = rvx * rvx + rvy * rvy
        if denom < 1e-6:
            return None

        t_star = -(rx * rvx + ry * rvy) / denom
        if t_star < 0:
            return None

        pet = t_star / max(1e-6, fps)
        min_dx = rx + rvx * t_star
        min_dy = ry + rvy * t_star
        dist = math.sqrt(min_dx * min_dx + min_dy * min_dy)
        if dist > min_d:
            return None
        return float(pet)

    def update(self, _dt):
        frame = self.grab_frame()
        if frame is None:
            return

        self.frame_idx += 1
        t0 = time.time()

        self.tracker.set_params(self.cfg["trk_max_lost"], self.cfg["trk_max_dist"])
        self.beeper.set_cooldown(self.cfg["beep_cd"])

        try:
            dets = self.run_yolo(frame)
        except Exception as exc:
            dets = []
            self.err_msg = f"YOLO推論失敗: {exc}"

        tracks = self.tracker.update(dets)

        vis = frame.copy()
        map_img = np.zeros((MAP_H, MAP_W, 3), np.uint8)

        for px, py in self.src_points:
            x = int(px)
            y = int(py)
            y0, y1 = max(0, y - 3), min(vis.shape[0], y + 3)
            x0, x1 = max(0, x - 3), min(vis.shape[1], x + 3)
            vis[y0:y1, x0:x1] = [255, 255, 0]

        cars, peds = [], []
        for tr in tracks:
            tid, cls, cx, cy = tr["id"], tr["cls"], tr["cx"], tr["cy"]
            mx, my, in_roi = None, None, False
            if self.M is not None:
                out = perspective_transform_points(np.array([[cx, cy]], dtype=np.float32), self.M)[0]
                mx, my = float(out[0]), float(out[1])
                in_roi = 0 <= mx < MAP_W and 0 <= my < MAP_H
                if in_roi:
                    self.track_history[tid].append((self.frame_idx, mx, my))

            item = TrackItem(tid, cls, tr["conf"], cx, cy, mx, my, in_roi)
            if cls in CAR_CLASS_IDS:
                cars.append(item)
            if cls in PERSON_CLASS_IDS:
                peds.append(item)

        for _, hist in self.track_history.items():
            pts = [(int(x), int(y)) for (_, x, y) in hist if 0 <= x < MAP_W and 0 <= y < MAP_H]
            for i in range(1, len(pts)):
                x1, y1 = pts[i - 1]
                x2, y2 = pts[i]
                lx0, lx1 = min(x1, x2), max(x1, x2)
                ly0, ly1 = min(y1, y2), max(y1, y2)
                map_img[ly0 : ly1 + 1, lx0 : lx1 + 1] = [255, 255, 255]

        best_prob = 0.0
        best_pair = None
        best_pet = None
        best_safe = None
        best_minor = None
        best_severe = None

        grid_size = max(8, int(self.cfg["grid"]))
        grid = defaultdict(list)
        for c in cars:
            if c.mx is None:
                continue
            grid[(int(c.mx // grid_size), int(c.my // grid_size))].append(c)

        for p in peds:
            if p.mx is None:
                continue
            pgx = int(p.mx // grid_size)
            pgy = int(p.my // grid_size)
            cand = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cand.extend(grid.get((pgx + dx, pgy + dy), []))
            if not cand:
                continue

            cand.sort(key=lambda c: (c.mx - p.mx) ** 2 + (c.my - p.my) ** 2)
            for c in cand[: self.cfg["topk"]]:
                seq = self.build_seq(c.tid, p.tid, self.frame_idx)
                if seq is None:
                    continue
                try:
                    out = self.lstm.predict_detail(seq)
                except Exception as exc:
                    self.err_msg = f"LSTM推論失敗: {exc}"
                    continue

                score = float(out["score"])
                pet = self.estimate_pet(c.tid, p.tid) if self.cfg["pet_on"] else None
                if score > best_prob:
                    best_prob = score
                    best_pair = (c.tid, p.tid)
                    best_pet = pet
                    best_safe = out["safe"]
                    best_minor = out["minor"]
                    best_severe = out["severe"]

        danger = best_prob >= self.cfg["th"]
        if self.cfg["beep_edge"]:
            if danger and not self.prev_is_danger:
                self.beeper.beep_triplet(ms=120, gap=0.1)
        elif danger:
            self.beeper.beep_triplet(ms=120, gap=0.1)
        self.prev_is_danger = danger

        fps = 1.0 / max(time.time() - t0, 1e-6)

        self.lbl_prob.text = f"信心:{best_prob:.2f}"
        self.lbl_pet.text = "PET:-" if best_pet is None else f"PET:{best_pet:.2f}s"
        self.lbl_pair.text = "Pair:-" if best_pair is None else f"Pair:C{best_pair[0]}-P{best_pair[1]}"
        self.lbl_fps.text = f"FPS:{fps:.1f}"
        self.lbl_status.text = "狀態:⚠️危險" if danger else "狀態:安全"
        self.lbl_err.text = self.err_msg
        self.prob_bar.update(best_safe, best_minor, best_severe)

        self.img.texture = self.np_to_texture(vis)
        self.mapimg.texture = self.np_to_texture(map_img)

    @staticmethod
    def np_to_texture(bgr):
        rgb = bgr[..., ::-1]
        h, w = rgb.shape[:2]
        tex = Texture.create(size=(w, h), colorfmt="rgb")
        tex.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        tex.flip_vertical()
        return tex


if __name__ == "__main__":
    FinalApp().run()
