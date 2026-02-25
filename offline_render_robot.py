import os, re, glob, cv2
from ultralytics import YOLO

# ====== 1)机器人dump出来的ROI文件夹 ======
IMG_DIR = "/home/ren/ws/orbbec_data_collection_linux/dataset_raw/scene01_office_bright/robot_test_roi"
# IMG_DIR = "/home/ren/ws/orbbec_data_collection_linux/dataset_raw/scene01_office_bright/mixed/hand_rois"

# ====== 2)本地YOLO分类模型权重 ======
MODEL_PATH = "/home/ren/ws/yolo_train/runs/classify/roi_cls_runs/static_fast_sz224/weights/best.pt"
# ====== 3) 输出文件夹 ======
OUT_DIR = "./roi_annotated_roi"
os.makedirs(OUT_DIR, exist_ok=True)

# 读取图片（支持 jpg/png/jpeg）
exts = ("*.jpg", "*.jpeg", "*.png")
imgs = []
for e in exts:
    imgs.extend(glob.glob(os.path.join(IMG_DIR, e)))

def extract_ts(p: str) -> int:
    base = os.path.basename(p)
    m = re.search(r"(\d{10,})", base)
    return int(m.group(1)) if m else 0

imgs = sorted(imgs, key=lambda p: (extract_ts(p), os.path.basename(p)))
assert len(imgs) > 0, f"no images found in {IMG_DIR} (jpg/jpeg/png)."

# 加载本地YOLO分类模型
model = YOLO(MODEL_PATH)

def get_cls(res):
    """从分类结果中解析 (cls_name, conf)"""
    # r = res[0]
    # print("result:", r)
    if res.probs is None:
        return "unknown", 0.0
    idx = int(res.probs.top1)
    conf = float(res.probs.top1conf)
    names = res.names
    # print("names:", names)
    if isinstance(names, (list, tuple)):
        cls_name = names[idx] if idx < len(names) else str(idx)
    else:
        cls_name = names.get(idx, str(idx))
    return cls_name, conf

# 批量推理并保存带字图片
for i, p in enumerate(imgs):
    img = cv2.imread(p)
    if img is None:
        print("[skip] cannot read:", p)
        continue

    res = model.predict(img, imgsz=224, verbose=False)[0]
    cls_name, conf = get_cls(res)

    vis = img.copy()
    base = os.path.basename(p)
    txt1 = f"{cls_name}  cf={conf:.2f}"
    txt2 = base

    # 写字
    cv2.putText(vis, txt1, (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA)
    # cv2.putText(vis, txt2, (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
    #             0.7, (255, 255, 255), 2, cv2.LINE_AA)

    out_path = os.path.join(OUT_DIR, f"{i:05d}_{cls_name}_{conf:.2f}_{base}")
    ok = cv2.imwrite(out_path, vis)
    if not ok:
        print("[warn] imwrite failed:", out_path)

print(f"done. saved {len(imgs)} annotated images to: {OUT_DIR}")
