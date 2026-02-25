#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import cv2

def extract_frames(video_path: Path, fps: int = 30, force: bool = False):
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = video_path.parent / f"{video_path.stem}_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 若不允许覆盖且目录非空则退出
    if not force and any(out_dir.iterdir()):
        raise RuntimeError(
            f"Output dir not empty: {out_dir}\n"
            f"Use --force to overwrite (it will still keep existing files, but will continue writing)."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps is None or src_fps <= 0:
        src_fps = fps  # fallback

    frame_idx = 0
    saved = 0

    # 为了“按 30fps 抽帧”，采用时间步进采样：每 1/30 秒取一帧（更稳，适配源fps不等于30的情况）
    dt = 1.0 / fps
    t = 0.0

    while True:
        # 定位到目标时间点
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break

        # 文件名：000000_time000000.000.jpg（帧序号 + 时间）
        out_path = out_dir / f"{saved:06d}_time{t:010.3f}.jpg"
        cv2.imwrite(str(out_path), frame)

        saved += 1
        t += dt
        frame_idx += 1

    cap.release()
    return out_dir, saved, src_fps

def main():
    parser = argparse.ArgumentParser(description="Extract frames at 30 fps into a folder next to the video.")
    parser.add_argument("video", type=str, help="Path to video file")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS to extract (default: 30)")
    parser.add_argument("--force", action="store_true", help="Allow writing even if output dir not empty")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    out_dir, saved, src_fps = extract_frames(video_path, fps=args.fps, force=args.force)

    print(f"Video: {video_path}")
    print(f"Source FPS (reported): {src_fps}")
    print(f"Saved frames: {saved}")
    print(f"Output dir: {out_dir}")

if __name__ == "__main__":
    main()
