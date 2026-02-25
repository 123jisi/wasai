import argparse
from pathlib import Path
import numpy as np
from ultralytics import YOLO
import cv2
from collections import deque, Counter

def vote(labels):
    c = Counter(labels)
    return c.most_common(1)[0][0]

def draw_text(img, lines, org=(10, 25), dy=28):
    vis = img.copy()
    x, y = org
    for i, s in enumerate(lines):
        cv2.putText(vis, s, (x, y + i * dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return vis

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--roi_dir", required=True)
    ap.add_argument("--conf_th", type=float, default=0.6)
    ap.add_argument("--win", type=int, default=7)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out_dir", default=".", help="输出可视化保存目录（会自动建 vis_raw/ vis_smooth/）")
    ap.add_argument("--ext", default="jpg", choices=["jpg", "png"], help="保存格式")
    ap.add_argument("--jpeg_q", type=int, default=95, help="jpg质量 1-100")
    args = ap.parse_args()

    clf = YOLO(args.model)
    roi_dir = Path(args.roi_dir)
    files = sorted(roi_dir.glob("*.png"), key=lambda p: float(p.stem))

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "vis_raw"
    smooth_dir = out_dir / "vis_smooth"
    raw_dir.mkdir(parents=True, exist_ok=True)
    smooth_dir.mkdir(parents=True, exist_ok=True)

    hist = deque(maxlen=args.win)
    raw_switch = 0
    smooth_switch = 0
    last_raw = None
    last_smooth = None
    unknown_cnt = 0

    # show 控制
    paused = False
    last_vis = None

    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue

        r = clf.predict(img, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        cls_id = int(np.argmax(probs))
        conf = float(probs[cls_id])
        label = r.names[cls_id]

        raw = label if conf >= args.conf_th else "unknown"
        if raw == "unknown":
            unknown_cnt += 1

        if last_raw is not None and raw != last_raw:
            raw_switch += 1
        last_raw = raw

        hist.append(raw)
        smooth = vote(list(hist))

        if last_smooth is not None and smooth != last_smooth:
            smooth_switch += 1
        last_smooth = smooth

        ts = p.stem

        # 生成两张不同文案的可视化图
        vis_raw = draw_text(img, [
            f"ts={ts}",
            f"raw={raw}  conf={conf:.2f}",
            f"conf_th={args.conf_th}"
        ])

        vis_smooth = draw_text(img, [
            f"ts={ts}",
            f"smooth={smooth}  (win={args.win})",
            f"raw={raw}  conf={conf:.2f}"
        ])

        # 保存
        raw_out = raw_dir / f"{ts}.{args.ext}"
        smooth_out = smooth_dir / f"{ts}.{args.ext}"

        if args.ext == "jpg":
            cv2.imwrite(str(raw_out), vis_raw, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_q])
            cv2.imwrite(str(smooth_out), vis_smooth, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_q])
        else:
            cv2.imwrite(str(raw_out), vis_raw)
            cv2.imwrite(str(smooth_out), vis_smooth)

        # 可选显示
        if args.show:
            combo = np.hstack([vis_raw, vis_smooth]) if vis_raw.shape == vis_smooth.shape else vis_raw
            cv2.putText(combo, "keys: p=pause/resume, n=next, q/esc=quit", (10, combo.shape[0]-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("raw | smooth", combo)
            last_vis = combo

            while True:
                key = cv2.waitKey(1 if not paused else 0) & 0xFF
                if key in (ord('q'), 27):
                    cv2.destroyAllWindows()
                    print("[EXIT] user quit.")
                    break
                elif key == ord('p'):
                    paused = not paused
                    break
                elif key == ord('n'):
                    if paused:
                        break
                elif key == 255:
                    if not paused:
                        break
            else:
                # never
                pass

    n = len(files)
    print(f"frames={n}, unknown={unknown_cnt} ({unknown_cnt/max(n,1):.1%})")
    print(f"raw_switch={raw_switch}, smooth_switch={smooth_switch}, win={args.win}, conf_th={args.conf_th}")
    print(f"saved raw vis -> {raw_dir}")
    print(f"saved smooth vis -> {smooth_dir}")

    if args.show and last_vis is not None:
        cv2.putText(last_vis, "END. Press q/esc to close.", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("raw | smooth", last_vis)
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (ord('q'), 27):
                break
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
