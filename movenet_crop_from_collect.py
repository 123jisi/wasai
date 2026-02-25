#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
movenet_crop_from_collect_mp.py

读取 collect_data_slam.py 输出目录 base_dir 下的 color_frames/*.png
用 MoveNet MultiPose Lightning (OpenVINO IR) 推理 -> 选中心近距离人 -> 右手腕 -> 裁剪 ROI
输出：
  base_dir/hand_rois/{timestamp}.png
  base_dir/roi_meta.jsonl    (每行一帧的元数据)

用法：
  conda activate movenet_crop
  python movenet_crop_from_collect_mp.py --base_dir xxx \
      --model_xml ~/ws/wasai/models/movenet_multipose_lightning_192x192_FP32.xml \
      --stride 3 --save_vis
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from openvino.runtime import Core


@dataclass
class Padding:
    # 与原脚本一致：只在底部或右侧 padding（不居中）
    w: int
    h: int
    padded_w: int
    padded_h: int


@dataclass
class Body:
    score: float
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    keypoints_score: np.ndarray  # [17]
    keypoints: np.ndarray        # [17,2] 像素坐标 (x,y) 在 padded 图坐标系里
    # track_id / keypoints_norm 


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True,
                    help="collect_data_slam 输出目录（包含 color_frames/ depth_frames/ ...）")
    ap.add_argument("--model_xml", type=str, default=str(Path.home() / "ws/wasai/models/movenet_multipose_lightning_192x192_FP32.xml"),
                    help="OpenVINO IR 模型 xml 路径（需要同名 .bin 在同目录）")
    ap.add_argument("--device", type=str, default="CPU", help="OpenVINO device: CPU/GPU/AUTO")
    ap.add_argument("--score_thresh", type=float, default=0.2, help="人体检测阈值（对应原脚本 score_thresh）")
    ap.add_argument("--kp_thresh", type=float, default=0.2, help="关键点阈值（用于判断肩/腕是否可信）")
    ap.add_argument("--min_shoulder_dist", type=float, default=110.0, help="肩宽像素阈值（近距离过滤）")
    ap.add_argument("--center_x", type=int, default=-1, help="选中心人的参考 x（-1 表示用图像中心）")
    ap.add_argument("--roi_half", type=int, default=112, help="手 ROI 半尺寸（最终裁剪大小约 2*roi_half）")
    ap.add_argument("--auto_roi", action="store_true", help="根据肩宽自适应 ROI（更稳）")
    ap.add_argument("--auto_roi_scale", type=float, default=1.0,
                    help="auto_roi 时 half=max(roi_half, shoulder_dist*auto_roi_scale)")
    ap.add_argument("--min_roi", type=int, default=60, help="ROI 最小边长，小于则丢弃")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧处理一帧（加速离线裁剪）")
    ap.add_argument("--save_vis", action="store_true", help="保存可视化：整帧画框+骨架（debug 用）")
    return ap.parse_args()


def compute_padding(img_w: int, img_h: int, net_w: int, net_h: int) -> Padding:
    # 与原 MovenetMPOpenvino.py 一致：
    # 如果 img_w/img_h > net_w/net_h -> pad_h（加到下方）
    # 否则 pad_w（加到右侧）
    if img_w / img_h > net_w / net_h:
        pad_h = int(img_w * net_h / net_w - img_h)
        return Padding(0, pad_h, img_w, img_h + pad_h)
    else:
        pad_w = int(img_h * net_w / net_h - img_w)
        return Padding(pad_w, 0, img_w + pad_w, img_h)


def pad_and_resize(frame_bgr: np.ndarray, padding: Padding, net_w: int, net_h: int) -> np.ndarray:
    padded = cv2.copyMakeBorder(frame_bgr, 0, padding.h, 0, padding.w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    padded = cv2.resize(padded, (net_w, net_h), interpolation=cv2.INTER_AREA)
    return padded


def ov_infer(compiled, input_layer, output_layer, frame_bgr: np.ndarray, padding: Padding, net_w: int, net_h: int):
    padded = pad_and_resize(frame_bgr, padding, net_w, net_h)
    # 原脚本：RGB + CHW + float32 + batch
    frame_nn = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)[None, :]
    out = compiled([frame_nn])[output_layer]
    return np.array(out)  # 期望 [1,6,56]


def pd_postprocess(out: np.ndarray, padding: Padding, score_thresh: float) -> List[Body]:
    # 对齐原脚本：result = squeeze -> 6x56
    result = np.squeeze(out)
    if result.shape != (6, 56):
        raise RuntimeError(f"Unexpected output shape: {result.shape}, expected (6,56).")

    bodies: List[Body] = []
    for i in range(6):
        kps = result[i][:51].reshape(17, -1)          # [17,3] (y,x,score) in normalized coords
        bbox = result[i][51:55].reshape(2, 2)         # [[ymin,xmin],[ymax,xmax]] normalized
        score = float(result[i][55])
        if score <= score_thresh:
            continue

        ymin, xmin, ymax, xmax = (bbox * [padding.padded_h, padding.padded_w]).flatten().astype(int)

        # 原脚本：kp_xy = kps[:,[1,0]] 把 (y,x) 变成 (x,y)
        kp_xy = kps[:, [1, 0]]  # [17,2] normalized (x,y)
        keypoints = kp_xy * np.array([padding.padded_w, padding.padded_h], dtype=np.float32)  # 在 padded 坐标系

        body = Body(
            score=score,
            xmin=int(xmin), ymin=int(ymin), xmax=int(xmax), ymax=int(ymax),
            keypoints_score=kps[:, 2].astype(np.float32),
            keypoints=keypoints.astype(np.int32),
        )
        bodies.append(body)
    return bodies


def select_target_body(
    bodies: List[Body],
    kp_thresh: float,
    min_shoulder_dist: float,
    frame_w: int,
    center_x: int
) -> Tuple[Optional[Body], Optional[float]]:
    """
    复刻你原脚本逻辑：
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


def clamp_xyxy(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w))
    y2 = max(0, min(int(y2), h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def compute_hand_roi(
    body: Body,
    shoulder_dist: float,
    kp_thresh: float,
    roi_half: int,
    auto_roi: bool,
    auto_roi_scale: float,
    frame_w: int,
    frame_h: int,
):
    kp = body.keypoints
    ks = body.keypoints_score
    # 10:right_wrist
    if ks[10] <= kp_thresh:
        return None

    cx, cy = int(kp[10][0]), int(kp[10][1])
    half = roi_half
    if auto_roi and shoulder_dist is not None:
        half = int(max(roi_half, shoulder_dist * auto_roi_scale))

    x1, y1, x2, y2 = cx - half, cy - half, cx + half, cy + half
    return clamp_xyxy(x1, y1, x2, y2, frame_w, frame_h), (cx, cy), float(ks[10]), half


def draw_vis(frame, body: Body, roi_xyxy):
    # 简单可视化：bbox + ROI + 关键点
    cv2.rectangle(frame, (body.xmin, body.ymin), (body.xmax, body.ymax), (0, 255, 255), 2)
    x1, y1, x2, y2 = roi_xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
    for i, (x, y) in enumerate(body.keypoints):
        if body.keypoints_score[i] > 0.2:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)


def main():
    args = parse_args()
    base_dir = Path(args.base_dir)
    color_dir = base_dir / "color_frames"
    if not color_dir.exists():
        raise FileNotFoundError(f"找不到 {color_dir}，请确认 --base_dir 指向 collect_data_slam 输出目录。")

    model_xml = Path(args.model_xml).expanduser().resolve()
    if not model_xml.exists():
        raise FileNotFoundError(f"找不到模型 xml：{model_xml}")
    model_bin = model_xml.with_suffix(".bin")
    if not model_bin.exists():
        raise FileNotFoundError(f"找不到模型 bin：{model_bin}（必须与 xml 同名同目录）")

    # 输出目录
    out_roi_dir = base_dir / "hand_rois"
    out_roi_dir.mkdir(parents=True, exist_ok=True)
    out_vis_dir = base_dir / "vis_movenet"
    if args.save_vis:
        out_vis_dir.mkdir(parents=True, exist_ok=True)
    meta_path = base_dir / "roi_meta.jsonl"

    # OpenVINO load
    core = Core()
    model = core.read_model(str(model_xml))
    compiled = core.compile_model(model, args.device)
    input_layer = compiled.input(0)
    output_layer = compiled.output(0)

    # 推理输入尺寸（从模型 input shape 拿）
    # 原脚本注释: [1,3,256,256] 或 lightning 192/256/...，这里直接读 shape
    in_shape = list(input_layer.shape)  # e.g. [1,3,192,192]
    if len(in_shape) != 4:
        raise RuntimeError(f"Unexpected input shape: {in_shape}")
    net_h = int(in_shape[2])
    net_w = int(in_shape[3])

    # 遍历帧
    frames = sorted([p for p in color_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")],
                    key=lambda p: float(p.stem) if p.stem.replace(".", "", 1).isdigit() else p.name)

    kept, skipped = 0, 0
    with open(meta_path, "a", encoding="utf-8") as fmeta:
        for i, fp in enumerate(frames):
            if args.stride > 1 and (i % args.stride != 0):
                continue

            frame = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if frame is None:
                skipped += 1
                continue

            h, w = frame.shape[:2]
            padding = compute_padding(w, h, net_w, net_h)

            out = ov_infer(compiled, input_layer, output_layer, frame, padding, net_w, net_h)
            bodies = pd_postprocess(out, padding, args.score_thresh)

            target_body, shoulder_dist = select_target_body(
                bodies=bodies,
                kp_thresh=args.kp_thresh,
                min_shoulder_dist=args.min_shoulder_dist,
                frame_w=w,
                center_x=args.center_x
            )

            rec = {
                "ts": fp.stem,
                "src": str(fp),
                "orig_wh": [w, h],
                "net_wh": [net_w, net_h],
                "padding": {"w": padding.w, "h": padding.h, "padded_w": padding.padded_w, "padded_h": padding.padded_h},
                "has_target": target_body is not None,
            }

            if target_body is None:
                fmeta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                skipped += 1
                continue

            roi_pack = compute_hand_roi(
                body=target_body,
                shoulder_dist=shoulder_dist if shoulder_dist is not None else 0.0,
                kp_thresh=args.kp_thresh,
                roi_half=args.roi_half,
                auto_roi=args.auto_roi,
                auto_roi_scale=args.auto_roi_scale,
                frame_w=w,
                frame_h=h
            )
            if roi_pack is None:
                rec["has_roi"] = False
                rec["reject_reason"] = "wrist_low_score"
                rec["body_score"] = float(target_body.score)
                rec["shoulder_dist"] = shoulder_dist
                fmeta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                skipped += 1
                continue

            (x1, y1, x2, y2), (cx, cy), wrist_score, half = roi_pack
            roi_w, roi_h = x2 - x1, y2 - y1
            if roi_w < args.min_roi or roi_h < args.min_roi:
                rec["has_roi"] = False
                rec["reject_reason"] = "roi_too_small"
                rec["roi_xyxy"] = [x1, y1, x2, y2]
                rec["roi_wh"] = [roi_w, roi_h]
                rec["wrist_xy"] = [cx, cy]
                rec["wrist_score"] = wrist_score
                rec["body_score"] = float(target_body.score)
                rec["shoulder_dist"] = shoulder_dist
                rec["roi_half"] = half
                fmeta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                skipped += 1
                continue

            crop = frame[y1:y2, x1:x2].copy()
            out_roi_path = out_roi_dir / f"{fp.stem}.png"
            cv2.imwrite(str(out_roi_path), crop)

            if args.save_vis:
                vis = frame.copy()
                draw_vis(vis, target_body, (x1, y1, x2, y2))
                cv2.imwrite(str(out_vis_dir / f"{fp.stem}.png"), vis)

            rec.update({
                "has_roi": True,
                "roi_path": str(out_roi_path),
                "roi_xyxy": [x1, y1, x2, y2],
                "roi_wh": [roi_w, roi_h],
                "wrist_xy": [cx, cy],
                "wrist_score": wrist_score,
                "body_score": float(target_body.score),
                "shoulder_dist": shoulder_dist,
                "roi_half": half,
            })
            fmeta.write(json.dumps(rec, ensure_ascii=False) + "\n")

            kept += 1
            if kept % 200 == 0:
                print(f"[INFO] kept={kept}, skipped={skipped}, last={fp.name}")

    print(f"[DONE] processed={len(frames)} (stride={args.stride}), kept={kept}, skipped={skipped}")
    print(f"[OUT] hand_rois: {out_roi_dir}")
    print(f"[OUT] meta: {meta_path}")
    if args.save_vis:
        print(f"[OUT] vis: {out_vis_dir}")


if __name__ == "__main__":
    main()
