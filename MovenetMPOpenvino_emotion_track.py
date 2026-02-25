import numpy as np
from collections import namedtuple, deque, Counter
import cv2
from pathlib import Path
from FPS import FPS, now
import argparse
import os
try:
    from openvino.runtime import Core  # 新版 OpenVINO
    OV_RUNTIME = True
except Exception:
    from openvino.inference_engine import IECore  # 旧版 OpenVINO
    OV_RUNTIME = False

from Tracker import TrackerIoU, TrackerOKS, TRACK_COLORS

from flask import Flask, request, jsonify
from flask import send_file
import io
from PIL import Image as PILImage
import time
from ultralytics import YOLO
from base64 import b64decode
import threading
import base64
import torch
import math
from typing import List, Optional, Tuple


# ===== ROI debug dump =====
ROI_DUMP_DIR = "yolo_rois_head"   # 路径
ROI_DUMP_ENABLE = True           # 需要就 True，不需要就 False
ROI_DUMP_EVERY_N = 1             # 1=每帧都存；10=每10帧存1张，防爆盘
_roi_dump_counter = 0

def _ensure_dir(p: str):
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def _draw_text(img, lines, org=(10, 25), line_h=28, scale=0.7, color=(0, 0, 255), thick=2):
    x, y = org
    for s in lines:
        cv2.putText(img, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += line_h

def _dump_roi_image(roi_bgr, x1, y1, x2, y2, 
                    raw_name=None, raw_conf=None, stable_name=None, stable_conf=None, extra=None, prefix="roi"):
    """
    保存 ROI，并在 ROI 上写预测信息。
    """
    global _roi_dump_counter
    if not ROI_DUMP_ENABLE:
        return

    _roi_dump_counter += 1
    if ROI_DUMP_EVERY_N > 1 and (_roi_dump_counter % ROI_DUMP_EVERY_N != 0):
        return

    _ensure_dir(ROI_DUMP_DIR)
    ts = int(time.time() * 1000)

    vis = roi_bgr.copy()
    h, w = vis.shape[:2]

    lines = [
        f"raw={raw_name} conf={raw_conf:.3f}",
        # f"stable={stable_name} conf={stable_conf:.3f}",
        # f"roi_xyxy=({x1},{y1})-({x2},{y2}) size={w}x{h}",
        # f"ts={ts}",
    ]
    if extra:
        if isinstance(extra, (list, tuple)):
            lines += [str(e) for e in extra]
        else:
            lines.append(str(extra))

    # _draw_text(vis, lines, org=(10, 25))

    # fname = f"{prefix}_{ts}_raw-{raw_name}_stb-{stable_name}.jpg"
    # fname = f"{prefix}_{ts}_raw-{raw_name}_stb-{raw_name}.jpg"
    fname = f"{prefix}_{ts}.png"
    path = os.path.join(ROI_DUMP_DIR, fname)
    cv2.imwrite(path, vis)
    print("ROI SAVED")



app = Flask(__name__)

cls_nm = "unk"
conf = 0
cls = ["fist","palm","victory"]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "models/movenet_multipose_lightning_192x192_FP32.xml"

ROI_CLS_MODEL = "/home/leju_kuavo/hw_server/wasai/models/best.pt"  # (legacy) hand gesture model
EMOTION_CLS_MODEL = "/path/to/your/emotion_yolo_cls.pt"  # TODO: replace with your real model path
YOLO_IMGSZ = 224
CONF_TH = 0.6
WIN = 7
MIN_VOTES = 5  # WIN=7时建议 >=5 才输出类别，否则 unknown

model = YOLO(ROI_CLS_MODEL)  # legacy gesture cls
try:
    model_emotion = YOLO(EMOTION_CLS_MODEL)  # emotion cls
except Exception as e:
    print('[warn] failed to load emotion model:', e)
    model_emotion = None
model.to('cuda')
if model_emotion is not None:
    model_emotion.to('cuda')

print("YOLO device:", model.device)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("Current device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(0))
# Dictionary that maps from joint names to keypoint indices.
KEYPOINT_DICT = {
    'nose': 0,
    'left_eye': 1,
    'right_eye': 2,
    'left_ear': 3,
    'right_ear': 4,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_elbow': 7,
    'right_elbow': 8,
    'left_wrist': 9,
    'right_wrist': 10,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16
}

# LINES_BODY are used when drawing the skeleton onto the source image. 
# Each variable is a list of continuous lines.
# Each line is a list of keypoints as defined at https://github.com/tensorflow/tfjs-models/tree/master/pose-detection#keypoint-diagram

LINES_BODY = [[4,2],[2,0],[0,1],[1,3],
            [10,8],[8,6],[6,5],[5,7],[7,9],
            [6,12],[12,11],[11,5],
            [12,14],[14,16],[11,13],[13,15]]

_hist = deque(maxlen=WIN)

def _vote_with_min(labels, min_votes=MIN_VOTES):
    c = Counter(labels)
    best, cnt = c.most_common(1)[0]
    if best == "unk":
        return "unk"
    return best if cnt >= min_votes else "unk"

class Body:
    def __init__(self, score, xmin, ymin, xmax, ymax, keypoints_score, keypoints, keypoints_norm):
        self.score = score # global score
        # xmin, ymin, xmax, ymax : bounding box
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax
        self.keypoints_score = keypoints_score# scores of the keypoints
        self.keypoints_norm = keypoints_norm # keypoints normalized ([0,1]) coordinates (x,y) in the input image
        self.keypoints = keypoints # keypoints coordinates (x,y) in pixels in the input image

    def print(self):
        attrs = vars(self)
        print('\n'.join("%s: %s" % item for item in attrs.items()))

    def str_bbox(self):
        return f"xmin={self.xmin} xmax={self.xmax} ymin={self.ymin} ymax={self.ymax}"

# Padding (all values are in pixel) :
# w (resp. h): horizontal (resp. vertical) padding on the source image to make its ratio same as Movenet model input. 
#               The padding is done on one side (bottom or right) of the image.
# padded_w (resp. padded_h): width (resp. height) of the image after padding
Padding = namedtuple('Padding', ['w', 'h', 'padded_w',  'padded_h'])

class MovenetMPOpenvino:
    def __init__(self, input_src=None,
                xml=DEFAULT_MODEL, 
                device="CPU",
                tracking=False,
                score_thresh=0.2,
                output=None):
        
        self.score_thresh = score_thresh
        self.tracking = tracking
        if tracking is None:
            self.tracking = False
        elif tracking == "iou":
            self.tracking = True
            self.tracker = TrackerIoU()
        elif tracking == "oks":
            self.tracking = True
            self.tracker = TrackerOKS()
         
        # if input_src.endswith('.jpg') or input_src.endswith('.png') :
        #     self.input_type= "image"
        #     self.img = cv2.imread(input_src)
        #     self.video_fps = 25
        #     self.img_h, self.img_w = self.img.shape[:2]
        # else:
        #     self.input_type = "video"
        #     if input_src.isdigit():
        #         input_type = "webcam"
        #         input_src = int(input_src)
        self.img_w = 480 #int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.img_h = 640 #int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        #print("Video FPS:", self.video_fps)
    
        # Load Openvino models
        self.load_model(xml, device)     

        # Rendering flags
        self.show_fps = True
        self.show_bounding_box = True

        if output is None: 
            self.output = None
        else:
            if self.input_type == "image":
                # For an source image, we will output one image (and not a video) and exit
                self.output = output
            else:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                self.output = cv2.VideoWriter(output,fourcc,self.video_fps,(self.img_w, self.img_h)) 

        # Define the padding
        # Note we don't center the source image. The padding is applied
        # on the bottom or right side. That simplifies a bit the calculation
        # when depadding
        if self.img_w / self.img_h > self.pd_w / self.pd_h:
            pad_h = int(self.img_w * self.pd_h / self.pd_w - self.img_h)
            self.padding = Padding(0, pad_h, self.img_w, self.img_h + pad_h)
        else:
            pad_w = int(self.img_h * self.pd_w / self.pd_h - self.img_w)
            self.padding = Padding(pad_w, 0, self.img_w + pad_w, self.img_h)
        print("Padding:", self.padding)
        
    def load_model(self, xml_path, device):
        print("Loading Inference Engine")

        name = os.path.splitext(xml_path)[0]
        bin_path = name + '.bin'
        print("Pose Detection model - Reading network files:\n\t{}\n\t{}".format(xml_path, bin_path))

        if OV_RUNTIME:
            self.ie = Core()
            print("Device info:")
            versions = self.ie.get_versions(device)
            print("{}{}".format(" "*8, device))
            v = versions[device]
            # v 里字段在不同版本可能略不同，尽量兼容打印
            print("{}Build ........... {}".format(" "*8, getattr(v, "build_number", "unknown")))

            # 新版：read_model + compile_model
            self.pd_model = self.ie.read_model(model=xml_path)  # .bin 会自动找到（同名同目录）
            self.pd_compiled = self.ie.compile_model(self.pd_model, device)

            self.pd_input = self.pd_compiled.input(0)
            self.pd_output = self.pd_compiled.output(0)
            self.pd_input_name = self.pd_input.any_name
            self.pd_kps = self.pd_output.any_name  # 取输出名（通常就是 Identity）

            in_shape = list(self.pd_input.shape)   # [1,3,H,W]
            print(f"Input blob: {self.pd_input_name} - shape: {in_shape}")
            _, _, self.pd_h, self.pd_w = in_shape

            out_shape = list(self.pd_output.shape)
            print(f"Output blob: {self.pd_kps} - shape: {out_shape}")

        else:
            # 旧版路径：维持原来的逻辑
            self.ie = IECore()
            print("Device info:")
            versions = self.ie.get_versions(device)
            print("{}{}".format(" "*8, device))
            print("{}MKLDNNPlugin version ......... {}.{}".format(" "*8, versions[device].major, versions[device].minor))
            print("{}Build ........... {}".format(" "*8, versions[device].build_number))

            self.pd_net = self.ie.read_network(model=xml_path, weights=bin_path)
            self.pd_input_blob = next(iter(self.pd_net.input_info))
            print(f"Input blob: {self.pd_input_blob} - shape: {self.pd_net.input_info[self.pd_input_blob].input_data.shape}")
            _, _, self.pd_h, self.pd_w = self.pd_net.input_info[self.pd_input_blob].input_data.shape
            for o in self.pd_net.outputs.keys():
                print(f"Output blob: {o} - shape: {self.pd_net.outputs[o].shape}")

            self.pd_kps = "Identity"
            print("Loading pose detection model into the plugin")
            self.pd_exec_net = self.ie.load_network(network=self.pd_net, num_requests=1, device_name=device)

        self.infer_nb = 0
        self.infer_time_cumul = 0


    def pad_and_resize(self, frame):
        """ Pad and resize the image to prepare for the model input."""

        padded = cv2.copyMakeBorder(frame, 
                                        0, 
                                        self.padding.h,
                                        0, 
                                        self.padding.w,
                                        cv2.BORDER_CONSTANT)

        padded = cv2.resize(padded, (self.pd_w, self.pd_h), interpolation=cv2.INTER_AREA)

        return padded


    def pad_and_resize_with_padding(self, frame, padding: Padding):
        # 完全对齐离线脚本 pad_and_resize(frame_bgr, padding, net_w, net_h)
        padded = cv2.copyMakeBorder(frame, 0, padding.h, 0, padding.w, cv2.BORDER_CONSTANT)
        padded = cv2.resize(padded, (self.pd_w, self.pd_h), interpolation=cv2.INTER_AREA)
        return padded



    def compute_padding(self, img_w: int, img_h: int, net_w: int, net_h: int) -> Padding:
        # 与原 MovenetMPOpenvino.py 一致：
        # 如果 img_w/img_h > net_w/net_h -> pad_h（加到下方）
        # 否则 pad_w（加到右侧）
        if img_w / img_h > net_w / net_h:
            pad_h = int(img_w * net_h / net_w - img_h)
            return Padding(0, pad_h, img_w, img_h + pad_h)
        else:
            pad_w = int(img_h * net_w / net_h - img_w)
            return Padding(pad_w, 0, img_w + pad_w, img_h)


    def _pd_infer(self, frame_nn):
        # frame_nn shape: [1,3,H,W]
        if OV_RUNTIME:
            # 新版：compiled_model(dict) -> dict(output -> ndarray)
            res = self.pd_compiled({self.pd_input_name: frame_nn})
            out = res[self.pd_output]
            return {self.pd_kps: out}
        else:
            return self.pd_exec_net.infer(inputs={self.pd_input_blob: frame_nn})


    def pd_postprocess(self, inference):
        result = np.squeeze(inference[self.pd_kps]) # 6x56
        bodies = []
        for i in range(6):
            kps = result[i][:51].reshape(17,-1)
            bbox = result[i][51:55].reshape(2,2)          
            score = result[i][55]
            if score > self.score_thresh:
                ymin, xmin, ymax, xmax = (bbox * [self.padding.padded_h, self.padding.padded_w]).flatten().astype(int)
                kp_xy =kps[:,[1,0]]
                keypoints = kp_xy * np.array([self.padding.padded_w, self.padding.padded_h])

                body = Body(score=score, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, 
                            keypoints_score = kps[:,2], 
                            keypoints = keypoints.astype(int),
                            keypoints_norm = keypoints / np.array([self.img_w, self.img_h]))
                bodies.append(body)
        return bodies
        

    def pd_postprocess_with_padding(self, inference, padding: Padding, frame_w: int, frame_h: int):
        result = np.squeeze(inference[self.pd_kps])  # 6x56
        bodies = []
        for i in range(6):
            kps = result[i][:51].reshape(17, -1)      # [17,3] (y,x,score) normalized
            bbox = result[i][51:55].reshape(2, 2)     # [[ymin,xmin],[ymax,xmax]]
            score = float(result[i][55])
            if score <= self.score_thresh:
                continue

            ymin, xmin, ymax, xmax = (bbox * [padding.padded_h, padding.padded_w]).flatten().astype(int)

            kp_xy = kps[:, [1, 0]]  # (x,y)
            keypoints = kp_xy * np.array([padding.padded_w, padding.padded_h], dtype=np.float32)

            body = Body(
                score=score,
                xmin=int(xmin), ymin=int(ymin), xmax=int(xmax), ymax=int(ymax),
                keypoints_score=kps[:, 2].astype(np.float32),
                keypoints=keypoints.astype(np.int32),
                # 这里用真实 frame_w/frame_h（不是 self.img_w/self.img_h）
                keypoints_norm=keypoints / np.array([frame_w, frame_h], dtype=np.float32),
            )
            bodies.append(body)
        return bodies


    def pd_render(self, frame, bodies):
        thickness = 3 
        color_skeleton = (255, 180, 90)
        color_box = (0,255,255)
        for body in bodies:
            if self.tracking:
                color_skeleton = color_box = TRACK_COLORS[body.track_id % len(TRACK_COLORS)]
                
            lines = [np.array([body.keypoints[point] for point in line]) for line in LINES_BODY if body.keypoints_score[line[0]] > self.score_thresh and body.keypoints_score[line[1]] > self.score_thresh]
            cv2.polylines(frame, lines, False, color_skeleton, 2, cv2.LINE_AA)
            
            for i,x_y in enumerate(body.keypoints):
                if body.keypoints_score[i] > self.score_thresh:
                    if i % 2 == 1:
                        color = (0,255,0) 
                    elif i == 0:
                        color = (0,255,255)
                    else:
                        color = (0,0,255)
                    cv2.circle(frame, (x_y[0], x_y[1]), 4, color, -11)

            if self.show_bounding_box:
                cv2.rectangle(frame, (body.xmin, body.ymin), (body.xmax, body.ymax), color_box, thickness)

            if self.tracking:
                # Display track_id at the center of the bounding box
                x = (body.xmin + body.xmax) // 2
                y = (body.ymin + body.ymax) // 2
                cv2.putText(frame, str(body.track_id), (x,y), cv2.FONT_HERSHEY_PLAIN, 4, color_box, 3)


    def select_target_body(
        self,
        bodies: List[Body],
        kp_thresh: float,
        min_shoulder_dist: float,
        frame_w: int,
        center_x: int
    ) -> Tuple[Optional[Body], Optional[float]]:
        """
        复刻逻辑：
        - 肩关键点都可信
        - 肩宽 dist > min_shoulder_dist
        - 选肩中心 x 最接近 center_x 的 body
        """
        filtered = []
        for b in bodies:
            kp = b.keypoints
            ks = b.keypoints_score
            # 5:left_shoulder, 6:right_shoulder
            if ks[5] > kp_thresh and ks[6] > kp_thresh:
                dist = abs(int(kp[5][0]) - int(kp[6][0]))
                if dist > min_shoulder_dist:
                    filtered.append((b, dist))

        if not filtered:
            return None, None

        if center_x < 0:
            center_x = frame_w // 2

        best_body = None
        best_shoulder_dist = None
        best_dx = 10**9
        for b, dist in filtered:
            kp = b.keypoints
            cx = int((kp[5][0] + kp[6][0]) / 2)
            dx = abs(cx - center_x)
            if dx < best_dx:
                best_dx = dx
                best_body = b
                best_shoulder_dist = float(dist)

        return best_body, best_shoulder_dist


    def clamp_xyxy(slef, x1, y1, x2, y2, w, h):
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w))
        y2 = max(0, min(int(y2), h))
        if x2 <= x1:
            x2 = min(w, x1 + 1)
        if y2 <= y1:
            y2 = min(h, y1 + 1)
        return x1, y1, x2, y2
    


    


    
# ========================= New Feature: Track + Emotion =========================
    def compute_head_roi(
        self,
        body: Body,
        shoulder_dist: float,
        kp_thresh: float,
        frame_w: int,
        frame_h: int,
        min_half: int = 60,
        max_half: int = 220,
        auto_scale: float = 0.9,
    ):
        """Compute a head/face-ish ROI based on MoveNet keypoints.
        Primary center: nose (kp[0]).
        ROI size: based on shoulder_dist * auto_scale, clamped to [min_half, max_half].
        Fallback: if shoulder_dist missing, use min_half.

        Returns:
            ((x1,y1,x2,y2), (cx,cy), center_score, half)
        """
        kp = body.keypoints
        ks = body.keypoints_score

        nose_i = KEYPOINT_DICT["nose"]
        if ks[nose_i] <= kp_thresh:
            return None

        cx, cy = int(kp[nose_i][0]), int(kp[nose_i][1])

        half = int(min_half)
        if shoulder_dist is not None:
            half = int(max(min_half, min(max_half, shoulder_dist * auto_scale)))

        x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half

        # Optional: widen a bit to include ears/forehead if available
        # Use eyes/ears to adjust bbox if confident
        cand = []
        for name in ["left_eye","right_eye","left_ear","right_ear"]:
            ki = KEYPOINT_DICT[name]
            if ks[ki] > kp_thresh:
                cand.append((kp[ki][0], kp[ki][1]))
        if cand:
            xs = [p[0] for p in cand] + [cx]
            ys = [p[1] for p in cand] + [cy]
            bb_x1, bb_x2 = min(xs), max(xs)
            bb_y1, bb_y2 = min(ys), max(ys)
            # make a padded square around these points
            pad = max(half * 0.4, 20)
            x1 = min(x1, bb_x1 - pad)
            x2 = max(x2, bb_x2 + pad)
            y1 = min(y1, bb_y1 - pad)
            y2 = max(y2, bb_y2 + pad)

        return self.clamp_xyxy(x1, y1, x2, y2, frame_w, frame_h), (cx, cy), float(ks[nose_i]), half


    @staticmethod
    def pan_tilt_from_pixel_intrinsics(
        u: float,
        v: float,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ):
        """Method A: pixel -> angles using camera intrinsics.
        Returns (yaw_rad, pitch_rad) where:
            yaw > 0 : target is to the right, need to yaw right
            pitch > 0 : target is above center, need to pitch up
        """
        if fx is None or fy is None or fx <= 1e-6 or fy <= 1e-6:
            return 0.0, 0.0
        
        x = (u - cx) / fx
        y = (v - cy) / fy
        yaw = math.atan(x)
        pitch = -math.atan(y)
        return float(yaw), float(pitch)


    @staticmethod
    def pan_tilt_from_pixel_fov(
        u: float,
        v: float,
        w: int,
        h: int,
        fov_x_deg: float,
        fov_y_deg: float,
    ):
        """Method B: pixel -> angles using FOV (works when intrinsics are unavailable).
        Approximates fx,fy from FOV and image size.
        """
        fov_x = math.radians(float(fov_x_deg))
        fov_y = math.radians(float(fov_y_deg))
        fx = (w / 2.0) / max(1e-6, math.tan(fov_x / 2.0))
        fy = (h / 2.0) / max(1e-6, math.tan(fov_y / 2.0))
        cx = (w / 2.0)
        cy = (h / 2.0)
        return MovenetMPOpenvino.pan_tilt_from_pixel_intrinsics(u, v, fx, fy, cx, cy)


    def get_track_emotion(
        self,
        frame,
        camera_params: Optional[dict] = None,
        use_intrinsics_first: bool = True,
    ):
        """Main entry for: multi-person -> lock nearest -> nose centering angles -> head ROI -> emotion cls.
        Returns dict suitable for Flask JSON.
        """
        h, w = frame.shape[:2]
        padding = self.compute_padding(w, h, self.pd_w, self.pd_h)

        padded = self.pad_and_resize_with_padding(frame, padding)
        frame_nn = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)[None, :]
        inference = self._pd_infer(frame_nn)
        bodies = self.pd_postprocess_with_padding(inference, padding, frame_w=w, frame_h=h)

        # optional tracker
        if self.tracking:
            bodies = self.tracker.apply(bodies, now())

        # Choose target (nearest proxy = shoulder distance) + center preference
        target_body, shoulder_dist = self.select_target_body(
            bodies=bodies,
            kp_thresh=self.score_thresh,
            min_shoulder_dist=90.0,
            frame_w=w,
            center_x=-1
        )

        # Default response (no target)
        resp = {
            "status": "no_target",
            "track_id": None,
            "nose": None,
            "head_roi_xyxy": [0, 0, 0, 0],
            "yaw_rad": 0.0,
            "pitch_rad": 0.0,
            "yaw_deg": 0.0,
            "pitch_deg": 0.0,
            "emotion": "unknown",
            "confidence": 0.0,
        }

        if target_body is None or shoulder_dist is None:
            return resp

        # Nose point for centering
        kp = target_body.keypoints
        ks = target_body.keypoints_score
        ni = KEYPOINT_DICT["nose"]
        if ks[ni] <= self.score_thresh:
            return resp

        u = float(kp[ni][0])
        v = float(kp[ni][1])
        resp["status"] = "tracking"
        resp["track_id"] = getattr(target_body, "track_id", None)
        resp["nose"] = [u, v]



        # --- Method A/B: compute angles ---
        yaw = pitch = 0.0
        cp = camera_params or {}
        if use_intrinsics_first and isinstance(cp, dict) and "intrinsics" in cp:
            intr = cp.get("intrinsics") or {}
            fx = float(intr.get("fx", 0.0))
            fy = float(intr.get("fy", 0.0))
            cx = float(intr.get("cx", w/2.0))
            cy = float(intr.get("cy", h/2.0))
            yaw, pitch = self.pan_tilt_from_pixel_intrinsics(u, v, fx, fy, cx, cy)
        elif isinstance(cp, dict) and "fov" in cp:
            fov = cp.get("fov") or {}
            fov_x = float(fov.get("fov_x_deg", 60.0))
            fov_y = float(fov.get("fov_y_deg", 45.0))
            yaw, pitch = self.pan_tilt_from_pixel_fov(u, v, w, h, fov_x, fov_y)
        else:
            # Most universal fallback: assume a typical RGB camera FOV
            yaw, pitch = self.pan_tilt_from_pixel_fov(u, v, w, h, 60.0, 45.0)

        resp["yaw_rad"] = float(yaw)
        resp["pitch_rad"] = float(pitch)
        resp["yaw_deg"] = float(math.degrees(yaw))
        resp["pitch_deg"] = float(math.degrees(pitch))
        
        print(f"shoulder_dist={shoulder_dist:.1f} yaw={resp['yaw_deg']:.1f} pitch={resp['pitch_deg']:.1f}")


        # --- Head ROI and emotion model ---
        roi_pack = self.compute_head_roi(
            body=target_body,
            shoulder_dist=float(shoulder_dist),
            kp_thresh=self.score_thresh,
            frame_w=w,
            frame_h=h,
            min_half=60,
            max_half=220,
            auto_scale=0.9
        )
        if roi_pack is None:
            return resp

        (x1, y1, x2, y2), (cx2, cy2), nose_score, half = roi_pack
        resp["head_roi_xyxy"] = [int(x1), int(y1), int(x2), int(y2)]

        roi = frame[y1:y2, x1:x2].copy()
        if roi.size == 0:
            return resp

        # Emotion classification.
        emo_name_raw, emo_conf_raw = yolo_emotion_worker_raw(roi)
        resp["emotion"] = str(emo_name_raw)
        resp["confidence"] = float(emo_conf_raw)

        _dump_roi_image(
            roi_bgr=roi,
            raw_name=emo_name_raw,
            raw_conf=emo_conf_raw,
            # stable_name=stable_name,
            # stable_conf=stable_conf,
            x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
            # extra=[f"shoulder_dist={shoulder_dist:.1f}", f"half={half}"],
            prefix="yolo"
        )

        return resp



    def run(self):

            self.fps = FPS()
            nb_pd_inferences = 0
            glob_pd_rtrip_time = 0

            while True:
                    
                if self.input_type == "image":
                    frame = self.img.copy()
                else:
                    #ok, frame = self.cap.read()
                    shmem = mmap.mmap(-1, SHMEMSIZE, 'tm', mmap.ACCESS_READ)
                    image_bytes = shmem.read(SHMEMSIZE)
                    #print(len(image_bytes))
                    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                    image_array = image_array.reshape((height, width, 3))
                    image_array = image_array[:, :, ::-1]
                    frame = cv2.flip(image_array,0)
                    #if not ok:
                    #    break

                padded = self.pad_and_resize(frame)
                # cv2.imshow("Padded", padded)
                    
                frame_nn = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2,0,1).astype(np.float32)[None,] 
                pd_rtrip_time = now()

                # inference = self.pd_exec_net.infer(inputs={self.pd_input_blob: frame_nn})
                inference = self._pd_infer(frame_nn)

                glob_pd_rtrip_time += now() - pd_rtrip_time
                bodies = self.pd_postprocess(inference)
                if self.tracking:
                    bodies = self.tracker.apply(bodies, now())
                self.pd_render(frame, bodies)
                nb_pd_inferences += 1

                self.fps.update()               

                if self.show_fps:
                    self.fps.draw(frame, orig=(50,50), size=1, color=(240,180,100))
                cv2.imshow("Movenet", frame)

                if self.output:
                    if self.input_type == "image":
                        cv2.imwrite(self.output, frame)
                        break
                    else:
                        self.output.write(frame)

                key = cv2.waitKey(1) 
                if key == ord('q') or key == 27:
                    break
                elif key == 32:
                    # Pause on space bar
                    cv2.waitKey(0)
                elif key == ord('f'):
                    self.show_fps = not self.show_fps
                elif key == ord('b'):
                    self.show_bounding_box = not self.show_bounding_box


            # Print some stats
            if nb_pd_inferences > 1:
                global_fps, nb_frames = self.fps.get_global()

                print(f"FPS : {global_fps:.1f} f/s (# frames = {nb_frames})")
                print(f"# pose detection inferences : {nb_pd_inferences}")
                print(f"Pose detection round trip   : {glob_pd_rtrip_time/nb_pd_inferences*1000:.1f} ms")

            if self.output and self.input_type != "image":
                self.output.release()

    def yolo_worker(data):
        """
        data: (frame, x1, y1, x2, y2)
        更新全局：cls_nm/conf （返回的是 smooth 的类别）
        """
        global cls_nm, conf, model, _hist

        frame, x1, y1, x2, y2 = data

        # 裁剪 ROI
        roi = frame[y1:y2, x1:x2]
        if roi is None or roi.size == 0:
            raw_cls, raw_conf = "unknown", 0.0
        else:
            try:
                r0 = model.predict(roi, imgsz=YOLO_IMGSZ, verbose=False)[0]
                probs = r0.probs.data
                top1_id = int(probs.argmax().item())
                raw_conf = float(probs[top1_id].item())
                raw_cls = r0.names[top1_id]
                # print(f"raw_cls: {raw_cls}")

                if raw_conf < CONF_TH:
                    raw_cls = "unknown"
            except Exception as e:
                print(f"[YOLO-CLS] Error: {e}")
                raw_cls, raw_conf = "unknown", 0.0

        # 平滑：滑窗投票 + 最小票数门槛
        _hist.append(raw_cls)
        smooth_cls = _vote_with_min(list(_hist), MIN_VOTES)

        # 决定最终输出给接口的 class_name/confidence
        # 建议：class_name 用 smooth，confidence 用当前帧 raw_conf（也可以用 smooth 的平均置信度）
        cls_nm = smooth_cls
        conf = raw_conf

        return cls_nm, conf, raw_cls




# =========================
# Classification smoother (engineering stabilization, no retraining)
# - sliding window majority vote with confidence gating
# - hysteresis: keep last stable label briefly when no new winner
# =========================
from collections import deque, Counter

class _ClsSmoother:
    def __init__(self, window: int = 7, min_votes: int = 5, conf_thresh: float = 0.40,
                 max_hold_frames: int = 12, keep_min_votes: int = 2):
        self.window = int(window)
        self.min_votes = int(min_votes)
        self.conf_thresh = float(conf_thresh)
        self.max_hold_frames = int(max_hold_frames)
        self.keep_min_votes = int(keep_min_votes)

        self._labels = deque(maxlen=self.window)
        self._confs = deque(maxlen=self.window)
        self._stable_label = "unknown"
        self._stable_conf = 0.0
        self._hold = 0  # frames held without reaffirmation

    def _gate(self, label: str, conf: float):
        if label is None:
            return "unknown", 0.0
        try:
            conf = float(conf) if conf is not None else 0.0
        except Exception:
            conf = 0.0
        if conf < self.conf_thresh:
            return "unknown", conf
        return str(label), conf

    def update(self, raw_label: str, raw_conf: float):
        label, conf = self._gate(raw_label, raw_conf)
        self._labels.append(label)
        self._confs.append(conf)

        non_unknown = [l for l in self._labels if l != "unknown"]
        if non_unknown:
            cnt = Counter(non_unknown)
            winner, votes = cnt.most_common(1)[0]
        else:
            winner, votes = "unknown", 0

        if winner != "unknown" and votes >= self.min_votes:
            self._stable_label = winner
            confs = [c for l, c in zip(self._labels, self._confs) if l == winner]
            self._stable_conf = float(sum(confs) / max(1, len(confs)))
            self._hold = 0
            return self._stable_label, self._stable_conf

        # hysteresis hold
        if self._stable_label != "unknown":
            stable_votes = sum(1 for l in self._labels if l == self._stable_label)
            if stable_votes >= self.keep_min_votes and self._hold < self.max_hold_frames:
                self._hold += 1
                return self._stable_label, self._stable_conf

        self._stable_label = "unknown"
        self._stable_conf = 0.0
        self._hold = 0
        return "unknown", 0.0

# Global smoother instance (tweakable)
_cls_smoother = _ClsSmoother(window=7, min_votes=5, conf_thresh=0.40, max_hold_frames=12, keep_min_votes=2)


def yolo_cls_worker_raw(roi_bgr):

    results = model.predict(roi_bgr, imgsz=224, verbose=False)
    r = results[0]

    # 分类结果在 r.probs
    if r.probs is None:
        return "unknown", 0.0

    idx = int(r.probs.top1)
    conf = float(r.probs.top1conf)

    # 类名映射：优先用模型自带 names
    names = r.names  # dict: {0:'fist',1:'palm',2:'victory'}
    cls_name = names.get(idx, str(idx))
    print(f"raw_cls: {cls_name}")

    return cls_name, conf

def yolo_emotion_worker_raw(roi_bgr):
    """Emotion classification using Ultralytics YOLO (classification head).
    Replace EMOTION_CLS_MODEL path above with your trained model.
    Returns (emotion_name, confidence).
    """
    try:
        if model_emotion is None:
            return "unknown", 0.0
        results = model_emotion.predict(roi_bgr, imgsz=YOLO_IMGSZ, verbose=False)
        r = results[0]
        if r.probs is None:
            return "unknown", 0.0
        idx = int(r.probs.top1)
        conf = float(r.probs.top1conf)
        names = r.names  # dict: {0:'happy',1:'sad',...}
        cls_name = names.get(idx, str(idx))
        return cls_name, conf
    except Exception as e:
        print("[emotion] infer error:", e)
        return "unknown", 0.0





def yolo_cls_worker(roi_bgr):
    """
    Smoothed classification over time to reduce single-frame jitter.
    Uses 7-frame sliding window majority vote (>=5 votes), confidence gating, and hysteresis hold.
    Returns (stable_class_name, stable_confidence).
    """
    raw_name, raw_conf = yolo_cls_worker_raw(roi_bgr)
    stable_name, stable_conf = _cls_smoother.update(raw_name, raw_conf)
    print(f"stable_cls: {stable_name}")
    return raw_name, raw_conf, stable_name, stable_conf



# =========================
# - /detect    : JSON {image: base64, name: <robot_gesture>} -> {result: eq/success/fail/invalid}
# - /detect11  : multipart form-data {image: file} -> {class_name, confidence, x1,y1,x2,y2}
# - /get_image : GET -> {image: base64_jpg, game_stat: <started/over/...>}
# - /game_stat : POST JSON {game_state: "..."} -> {status:"ok"}
# - /get_result: GET -> {"robot":..., "player":...}
# =========================
pd_flask = MovenetMPOpenvino()
lock = threading.Lock()
img_ret = None
stat = ""
last_result = {"robot": "fist", "player": "fist"}

_VALID_GESTURES = {"fist", "palm", "victory"}

def _norm_class_name(nm: str) -> str:
    # unify casing for downstream clients
    if nm is None:
        return "unknown"
    nm = str(nm)
    if nm.lower() == "moving":
        return "moving"
    return nm.lower()

@app.route('/get_result', methods=['GET'])
def get_result():
    global last_result
    if last_result is not None:
        return jsonify(last_result)
    return jsonify({'error': 'No result available'}), 404

# @app.route('/detect', methods=['POST'])
# def detect():
#     """Robot/control port: accept base64 JSON and return win/lose/eq."""
#     global last_result
#     with lock:
#         if not request.is_json:
#             return jsonify({'error': 'Invalid request format, expected JSON'}), 400

#         data = request.get_json()
#         if 'image' not in data:
#             return jsonify({'error': 'No image uploaded'}), 400

#         img_b64 = data['image']
#         try:
#             img_bytes = b64decode(img_b64)
#         except Exception as e:
#             return jsonify({'error': f'Base64 decode error: {e}'}), 400

#         img = PILImage.open(io.BytesIO(img_bytes)).convert('RGB')
#         img_np = np.array(img)

#         if len(img_np.shape) == 2:
#             img_cv = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
#         else:
#             img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

#         # robot selected gesture
#         selected = data.get('name', 'fist')
#         selected = str(selected).lower()

#         nm, cf, x1, y1, x2, y2 = pd_flask.get_bodies_new(img_cv)
#         nm = _norm_class_name(nm)

#         # Only judge when player gesture is valid (ignore moving/unknown)
#         if nm not in _VALID_GESTURES:
#             # keep last_result unchanged to avoid triggering robot actions
#             return jsonify({"result": "fail", "player": nm})

#         # If selected is invalid, still respond but don't crash
#         if selected not in _VALID_GESTURES:
#             selected = "fist"

#         if nm == selected:
#             result = "eq"
#         elif nm == "fist" and selected == "palm":
#             result = "success"
#         elif nm == "palm" and selected == "victory":
#             result = "success"
#         elif nm == "victory" and selected == "fist":
#             result = "success"
#         else:
#             result = "fail"

#         last_result = {"robot": selected, "player": nm}
#         print(f"[detect] player={nm}, robot={selected}, result={result}, conf={cf:.3f}")
#         return jsonify({"result": result})



@app.route('/detect', methods=['POST']) #只工作在5000端口,控制端会向此接口传输图片并返回结果
def detect():
    global last_result
    with lock:
        if request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({'error': 'No image uploaded'}), 400
            img_b64 = data['image']
            try:
                img_bytes = b64decode(img_b64)
            except Exception as e:
                return jsonify({'error': f'Base64 decode error: {e}'}), 400
            img = PILImage.open(io.BytesIO(img_bytes)).convert('RGB')
            selected = data.get('name', 'fist')  
    
            img_np = np.array(img)
            #print("img_np shape:", img_np.shape, "dtype:", img_np.dtype, "len:",len(img_np.shape))
            img_cv = None
            if len(img_np.shape) == 2:
                img_cv = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
                img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)
            else:
                img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)
                cv2.imwrite("debug_cv2.jpg", img_cv)
                print("img_cv shape: ", img_cv.shape, "dtype: ", img_cv.dtype)

            if img_cv is not None:
                cv2.imwrite("img_used_to_detect.jpg", img_cv)
                nm, cf, x1, y1, x2, y2 = pd_flask.get_bodies_new(img_cv)
                print(f"nm after get_bodies_new: {nm}")
                # nm = _norm_class_name(nm)
                
                if nm in _VALID_GESTURES:
                    if nm == selected:
                        result = "eq"
                    elif nm == "fist" and selected == "palm":
                        result = "success"
                    elif nm == "palm" and selected == "victory":
                        result = "success"
                    elif nm == "victory" and selected == "fist":
                        result = "success"
                    else:
                        result = "fail"
                    print(f"Detected: {nm}, selected: {selected}, Result: {result}")

                    # 把字段写到图上
                    text1 = f"player={nm} conf={cf:.2f}"
                    text2 = f"robot={selected} result={result}"
                    cv2.putText(img_cv, text1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2, cv2.LINE_AA)
                    cv2.putText(img_cv, text2, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2, cv2.LINE_AA)

                    # ROI框
                    cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0,255,255), 2)

                    # 保存
                    cv2.imwrite("debug_cv_out.jpg", img_cv)

                    res = {
                        "result": result
                    }
                    last_result = {"robot":selected,"player":nm}
                    return jsonify(res)
                else:
                    print(f"nm= {nm}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    return jsonify({'error': 'Failed to classify image'}), 500  
                 
            else:
                print("img_cv is None!!!!!!!!!!!!!!!")
                return jsonify({'error': 'Failed to process image'}), 500  
        else:
            return jsonify({'error': 'Invalid request format, expected JSON'}), 400      
        #return send_file("debug_cv.jpg", mimetype='image/jpeg')



# @app.route('/detect11', methods=['POST'])
# def detect11():
#     """Image streaming port: accept multipart image and return raw classification."""
#     global img_ret
#     with lock:
#         if 'image' not in request.files:
#             print("No image uploaded")
#             return jsonify({'error': 'No image uploaded'}), 400

#         file = request.files['image']
#         img_bytes = file.read()
#         img = PILImage.open(io.BytesIO(img_bytes)).convert('RGB')
#         img_np = np.array(img)

#         if len(img_np.shape) == 2:
#             img_cv = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
#             img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)
#         else:
#             img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
#             img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)

#         nm, cf, x1, y1, x2, y2 = pd_flask.get_bodies_new(img_cv)
#         # print(f"nm after get_bodies_new in detect11: {nm}")
#         # nm = _norm_class_name(nm)

#         # save last frame for /get_image
#         img_ret = img_cv.copy()

#         result = {
#             "class_name": nm,
#             "confidence": float(cf),
#             "x1": int(x1),
#             "y1": int(y1),
#             "x2": int(x2),
#             "y2": int(y2)
#         }
#         return jsonify(result)



# Track emotion endpoint: accepts base64 image + optional camera params, returns head pan/tilt + emotion.
@app.route('/detect11', methods=['POST'])
def detect11():
    """Accept base64 image JSON and return head pan/tilt angles + emotion.
    Request JSON example:
    {
      "image": "<base64>",
      "camera": {
        "intrinsics": {"fx": 615.0, "fy": 615.0, "cx": 640.0, "cy": 360.0}
        // OR
        // "fov": {"fov_x_deg": 60.0, "fov_y_deg": 45.0}
      }
    }
    """
    with lock:
        if 'image' not in request.files:
            print("No image uploaded")
            return jsonify({'error': 'No image uploaded'}), 400

        file = request.files['image']
        img_bytes = file.read()
        img = PILImage.open(io.BytesIO(img_bytes)).convert('RGB')
        img_np = np.array(img)

        if len(img_np.shape) == 2:
            img_cv = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        else:
            img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)


        # if not request.is_json:
        #     return jsonify({'error': 'Invalid request format, expected JSON'}), 400
        # data = request.get_json()
        # print(f"data: {data}")
        

        # If robot camera stream is upside-down:
        img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)
        cv2.imwrite("head_frame.jpg", img_cv)

        # 相机内参或FOV参数
        # print(f"FILES: {request.files}")
        # print(f"FORM: {request.form}")
        # print(f"REQUEST: {request}")

        camera_params = request.form.get("camera", None)
        # if camera_params is None:
        #     return jsonify({'error': 'No camera parameters provided'}), 400
        
        result = pd_flask.get_track_emotion(img_cv, camera_params=camera_params)
        
        return jsonify(result)

@app.route('/get_image', methods=['GET'])
def get_image():
    global img_ret, stat
    if img_ret is None:
        return jsonify({'error': 'No image available'}), 404
    _, buffer = cv2.imencode('.jpg', img_ret)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    return jsonify({'image': img_b64, 'game_stat': stat})

@app.route('/game_stat', methods=['POST'])
def game_stat():
    global stat
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON'}), 400
    data = request.get_json()
    game_stat_value = data.get("game_state")
    if game_stat_value is None:
        return jsonify({'error': 'No game_stat provided'}), 400
    stat = game_stat_value
    print(f"Received game_stat: {game_stat_value}")
    return jsonify({'status': 'ok'})

 #return send_file("debug_cv.jpg", mimetype='image/jpeg')


if __name__ == "__main__":
    import sys
    #if len(sys.argv) > 1 and sys.argv[1] == 'flask':
    # app.run(host='0.0.0.0', port=5001)
    app.run(host='0.0.0.0', port=int(os.getenv('PORT','5000')), threaded=True)

    '''
    else:


        parser = argparse.ArgumentParser()
        parser.add_argument('-i', '--input', type=str, default='0', 
                            help="Path to video or image file to use as input (default=%(default)s)")
        # parser.add_argument("-p", "--precision", type=int, choices=[16, 32], default=32,
        #                     help="Precision (default=%(default)i")                    
        parser.add_argument("--xml", type=str,
                            help="Path to an .xml file for model")
        parser.add_argument("-r", "--res", default="256x256", choices=["192x192", "192x256", "256x256", "256x320", "320x320", "480x640", "736x1280"])
        # parser.add_argument("-d", "--device", default='CPU', type=str,
        #                     help="Target device to run the model (default=%(default)s)") 
        parser.add_argument("-t", "--tracking", choices=["iou", "oks"],
                            help="Enable tracking and specify method")
        parser.add_argument("-s", "--score_threshold", default=0.2, type=float,
                            help="Confidence score (default=%(default)f)")                     
        parser.add_argument("-o","--output",
                            help="Path to output video file")
        
        args = parser.parse_args()

        
        # if args.device == "MYRIAD" or args.device == "GPU":
        #     args.precision = 16
        if not args.xml:
            args.xml = SCRIPT_DIR / f"models/movenet_multipose_lightning_{args.res}_FP32.xml"

        pd = MovenetMPOpenvino(input_src=args.input, 
                        xml=args.xml,
                        # device=args.device, 
                        tracking=args.tracking,
                        score_thresh=args.score_threshold,
                        output=args.output)
        pd.run()
    '''