import os, glob, cv2, requests
import numpy as np

SERVER = "http://127.0.0.1:5001/detect"
IMG_DIR = "/home/ren/ws/orbbec_data_collection_linux/dataset_raw/scene01_office_bright/robot_test"
OUT_MP4 = "robot_test.mp4"
FPS = 30

imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")), key=lambda p: float(os.path.splitext(os.path.basename(p))[0]))
assert len(imgs) > 0, "no images"

# 读取第一帧决定视频尺寸
first = cv2.imread(imgs[0])
h, w = first.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
vw = cv2.VideoWriter(OUT_MP4, fourcc, FPS, (w, h))

for i, p in enumerate(imgs):
    img = cv2.imread(p)
    with open(p, "rb") as f:
        files = {"image": (os.path.basename(p), f, "image/png")}
        j = requests.post(SERVER, files=files, timeout=10).json()

    cls = j.get("class_name", "NA")
    conf = float(j.get("confidence", 0.0))
    x1, y1, x2, y2 = int(j.get("x1", 0)), int(j.get("y1", 0)), int(j.get("x2", 0)), int(j.get("y2", 0))

    # 画 ROI 框
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,255), 2)

    # 写文字
    txt = f"{cls} {conf:.2f}"
    cv2.putText(img, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)
    cv2.putText(img, os.path.basename(p), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    vw.write(img)

    if i % 100 == 0:
        print("frame", i, "->", txt)

vw.release()
print("saved:", OUT_MP4)
