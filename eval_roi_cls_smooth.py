import argparse
from pathlib import Path
import numpy as np
from ultralytics import YOLO
import cv2
from collections import deque, Counter

def vote(labels, confs, win=7):
    # 简单多数投票；也可以改成加权投票
    c = Counter(labels)
    return c.most_common(1)[0][0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--roi_dir", required=True)
    ap.add_argument("--conf_th", type=float, default=0.65)
    ap.add_argument("--win", type=int, default=7)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    clf = YOLO(args.model)
    roi_dir = Path(args.roi_dir)
    files = sorted(roi_dir.glob("*.png"), key=lambda p: float(p.stem))

    hist = deque(maxlen=args.win)
    raw_switch = 0
    smooth_switch = 0
    last_raw = None
    last_smooth = None
    unknown_cnt = 0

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
        smooth = vote(list(hist), None, win=args.win)

        if last_smooth is not None and smooth != last_smooth:
            smooth_switch += 1
        last_smooth = smooth

        if args.show:
            vis = img.copy()
            cv2.putText(vis, f"raw={raw}({conf:.2f}) smooth={smooth}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("roi", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    n = len(files)
    print(f"frames={n}, unknown={unknown_cnt} ({unknown_cnt/max(n,1):.1%})")
    print(f"raw_switch={raw_switch}, smooth_switch={smooth_switch}, win={args.win}, conf_th={args.conf_th}")

if __name__ == "__main__":
    main()
