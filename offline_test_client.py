import os, glob, time, requests

SERVER = "http://127.0.0.1:5001/detect"
img_dir = "/home/ren/ws/orbbec_data_collection_linux/dataset_raw/scene01_office_bright/mixed/color_frames"

imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))
print("num imgs:", len(imgs))

for i, p in enumerate(imgs):
    with open(p, "rb") as f:
        files = {"image": (os.path.basename(p), f, "image/png")}
        r = requests.post(SERVER, files=files, timeout=10)
    j = r.json()
    print(f"[{i:05d}] {os.path.basename(p)} -> {j['class_name']} ({j['confidence']:.3f}) roi=({j['x1']},{j['y1']},{j['x2']},{j['y2']})")
    time.sleep(0.03)  # 控制回放速度，0.03≈33FPS
