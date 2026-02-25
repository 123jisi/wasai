#!/usr/bin/env python
from ultralytics import YOLO
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import time
from std_msgs.msg import String
import collections
import mediapipe as mp
import threading
import queue
import joblib
#from MovenetMPOpenvino import MovenetMPOpenvino 
#import onnxruntime as ort
# import torch
# import torchvision.transforms as transforms
# from torchvision import models


# import torch
# import torchvision.transforms as transforms
# from torchvision import models

# resnet18 = models.resnet18(pretrained=False)
# resnet18.fc = torch.nn.Linear(resnet18.fc.in_features, 3)
# resnet18.load_state_dict(torch.load("resnet18_hand.pth", map_location="cpu"))
# resnet18.eval()
# resnet18.to("cpu") 
# resnet_transform = transforms.Compose([
#     transforms.Resize((128, 128)),
#     transforms.ToTensor(),
# ])

#onnx_session = ort.InferenceSession("best.onnx", providers=['CPUExecutionProvider'])
import numpy as np

#pd = MovenetMPOpenvino()
result_pub = None
dir_pub = None
#model = YOLO('best.onnx')  # Load a custom model
model = YOLO('best-hw.pt')  #classify4.pt是本地拍摄图片完成的训练, classify5.pt 是包括本地和网络图片集
last_time = time.time()
fps = 0
cls = ["fist","palm","victory"]
cls_nm = "unk"
conf = 0
depth_image = None  # 全局变量用于保存最新的深度图像
cy_history = []
history_length = 5  # 可根据实际情况调整
direction = "unknown"
depth_value = None
# 用于滑动窗口平均帧率
fps_window = collections.deque(maxlen=30)
last_time = time.time()

bridge = CvBridge()
drop = True
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(static_image_mode=False,model_complexity=1, max_num_hands=1, min_detection_confidence=0.03,min_tracking_confidence=0.03)
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(static_image_mode=False,model_complexity=1, min_detection_confidence=0.5)

yolo_queue = queue.Queue(maxsize=2)

x_min_new = 0
y_min_new = 0
x_max_new = 0
y_max_new = 0
clf = joblib.load("gesture_svm.pkl")


def yolo_onnx_worker():
    global yolo_queue, cls, cls_nm, conf
    while True:
        data = yolo_queue.get()
        if data is None:
            continue
        hand_img, x_min_new, y_min_new, x_max_new, y_max_new = data

        # 预处理 hand_img
        img = cv2.resize(hand_img, (320, 320))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None]  # NCHW
        img = np.ascontiguousarray(img)

        # ONNX 推理
        outputs = onnx_session.run(None, {"images": img})
        pred = outputs[0]  # (1, num_boxes, 85) for yolov8.
        pred = np.transpose(pred[0], (1, 0))

        print(f"1:{pred.shape}")
        # 后处理（只保留置信度最高的框，简单NMS可选）
        # 下面是简化版，仅供参考，实际可用ultralytics的后处理代码
        #pred = pred[0]  # (num_boxes, 85)
        boxes = []
        #print(f"{pred.shape}")
        for det in pred:
            #print(det)
            conf_score = det[4]
            if conf_score < 0.5:
                continue
            class_scores = det[5:]
            cls_id = int(np.argmax(class_scores))
            cls_conf = class_scores[cls_id]
            if cls_conf < 0.5:
                continue
            x, y, w, h = det[:4]
            x1 = int((x - w / 2) * hand_img.shape[1] / 320)
            y1 = int((y - h / 2) * hand_img.shape[0] / 320)
            x2 = int((x + w / 2) * hand_img.shape[1] / 320)
            y2 = int((y + h / 2) * hand_img.shape[0] / 320)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            print(cls_id, conf_score, x1, y1, x2, y2, cx, cy)
            boxes.append((cls_id, conf_score, x1, y1, x2, y2, cx, cy))

        cls_nm = "unk"
        conf = 0
        for cls_id, conf_score, x1, y1, x2, y2, cx, cy in boxes:
            cls_nm = cls[cls_id]
            conf = conf_score
            if cx >= x_min_new and cy >= y_min_new and cx <= x_max_new and cy <= y_max_new:
                break

def yolo_worker():
    global yolo_queue, cls, cls_nm, conf
    while True:
        start_time = time.time()
        data = yolo_queue.get()
        if data is None:
            rospy.sleep(0.01)  # 如果队列为空，稍作等待
            continue
        hand_img, x_min_new, y_min_new, x_max_new, y_max_new = data
        #sub = hand_img[y_min_new:y_max_new, x_min_new:x_max_new]
        # YOLO 检测
        try:

            results = model(hand_img, conf=0.5, verbose=False)
            boxes = results[0].boxes
            cls_nm = "unk"
            conf = 0
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_nm = cls[cls_id]
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                if cx >= x_min_new and cy >= y_min_new and cx <= x_max_new and cy <= y_max_new:
                    break
            if cls_nm == "unk":
                #sub = hand_img[y_min_new:y_max_new, x_min_new:x_max_new]
                #svm(sub)
                cls_nm = "fist"
        except Exception as e:
            print(f"YOLOv8 Error: {e}")
            cls_nm = "unk"
            conf = 0
        print(f"yolo:{time.time()-start_time:.3f}")

def yolo_classify_worker():
    global yolo_queue, cls, cls_nm, conf
    while True:
        start_time = time.time()
        data = yolo_queue.get()
        if data is None:
            continue
        hand_img, x_min_new, y_min_new, x_max_new, y_max_new = data

        # 使用ultralytics YOLO模型进行分类
        results = model(hand_img, verbose=False)
        pred_class = int(results[0].probs.top1)
        cls_nm = cls[pred_class]
        conf = float(results[0].probs.top1conf)
        print(f"yolo:{time.time()-start_time:.3f}")

def extract_features(hand_landmarks):
    keypoints = []
    for lm in hand_landmarks.landmark:
        keypoints.append([lm.x, lm.y])
    keypoints = np.array(keypoints)
    wrist = keypoints[0]
    rel_keypoints = keypoints - wrist
    max_range = np.max(np.abs(rel_keypoints))
    if max_range > 0:
        norm_keypoints = rel_keypoints / max_range
    else:
        norm_keypoints = rel_keypoints
    features = norm_keypoints.flatten()
    return features

def convert_feature_order(features):
    # 输入: [x0, y0, x1, y1, ..., x20, y20] (共42)
    xs = features[0::2][:21]
    ys = features[1::2][:21]
    return np.concatenate([xs, ys])


def svm_worker():
    global yolo_queue, cls, cls_nm, conf,hands_detector
    while True:
        start_time = time.time()
        data = yolo_queue.get()
        if data is None:
            continue
        hand_img, x_min_new, y_min_new, x_max_new, y_max_new = data

        results = hands_detector.process(hand_img)
        if results.multi_hand_landmarks:
            #print("got hand")
            hand_landmarks = results.multi_hand_landmarks[0]
            features = extract_features(hand_landmarks)
            features_for_predict = convert_feature_order(features)  # 转换为训练时的顺序
            #print(f"features : {features},  {features_for_predict}")
            #pred = clf.predict(features_for_predict.reshape(1, -1))
            if features.shape[0] == 42:
                #print(f"features shape: {features.shape},  {features_for_predict.shape}")
                pred = clf.predict(features_for_predict.reshape(1, -1))[0]
                prob = clf.predict_proba(features_for_predict.reshape(1, -1))[0]
                cls_nm = cls[pred]
                conf = prob.max()
        
        print(f"svm:{time.time()-start_time:.3f}")


def svm(hand_img):
    global yolo_queue, cls, cls_nm, conf,hands_detector
    start_time = time.time()
    #img_rgb = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(hand_img)
    if results.multi_hand_landmarks:
        #print("got hand")
        hand_landmarks = results.multi_hand_landmarks[0]
        features = extract_features(hand_landmarks)
        features_for_predict = convert_feature_order(features)  # 转换为训练时的顺序
        #print(f"features : {features},  {features_for_predict}")
        #pred = clf.predict(features_for_predict.reshape(1, -1))
        if features.shape[0] == 42:
            #print(f"features shape: {features.shape},  {features_for_predict.shape}")
            pred = clf.predict(features_for_predict.reshape(1, -1))[0]
            prob = clf.predict_proba(features_for_predict.reshape(1, -1))[0]
            cls_nm = cls[pred]
            conf = prob.max()
    
    print(f"svm:{time.time()-start_time:.3f}")

def resnet18_worker():
    global yolo_queue, cls, cls_nm, conf
    while True:
        start_time = time.time()
        data = yolo_queue.get()
        if data is None:
            continue
        hand_img, x_min_new, y_min_new, x_max_new, y_max_new = data

        # OpenCV图像转PIL再转Tensor
        img_rgb = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)
        img_pil = cv2.resize(img_rgb, (128, 128))
        img_tensor = torch.from_numpy(img_pil).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)  # batch维
        img_tensor = img_tensor.to("cpu")  # 如有GPU可改为"cuda"

        # 分类推理
        with torch.no_grad():
            outputs = resnet18(img_tensor)
            pred_class = int(torch.argmax(outputs, 1))
            cls_nm = cls[pred_class]
            conf = float(torch.softmax(outputs, 1)[0, pred_class])
        print(f"resnet18 classify: {cls_nm}, conf: {conf:.2f}")    

# 启动YOLO线程
yolo_thread = threading.Thread(target=yolo_worker, daemon=True)
yolo_thread.start()

def depth_callback(msg):
    global depth_image
    bridge = CvBridge()
    try:
        # 深度图像通常是16UC1格式
        depth_image = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
    except CvBridgeError as e:
        rospy.logerr("Depth CvBridge Error: {0}".format(e))


def get_min_hand_cy_with_mediapipe(cv_image):
    """
    使用mediapipe检测手的位置,返回cy值最小的手的边界框和中心点。
    返回: (x_min, y_min, x_max, y_max, cx, cy) 或 None
    """
    mp_results = hands_detector.process(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
    hand_boxes = []
    if mp_results.multi_hand_landmarks:
        h, w, _ = cv_image.shape
        for hand_landmarks in mp_results.multi_hand_landmarks:
            x_list = [int(lm.x * w) for lm in hand_landmarks.landmark]
            y_list = [int(lm.y * h) for lm in hand_landmarks.landmark]
            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)
            cx = int((x_min + x_max) / 2)
            cy = int((y_min + y_max) / 2)

            
            # 获取深度值
            depth_v = 0
            if depth_image is not None:
                h, w = depth_image.shape
                if 0 <= cx < w and 0 <= cy < h:
                    depth_v = depth_image[cy, cx]
            # 过滤掉深度值过大的手
            if depth_v < 850:
                hand_boxes.append((x_min, y_min, x_max, y_max, cx, cy, depth_v))
        # 返回cy最小的手
        if hand_boxes:
            return min(hand_boxes, key=lambda b: b[5])
    return None

def get_right_pose(cv_image):
    small_img = cv2.resize(cv_image, (160, 120))
    results = pose_detector.process(cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB))
    if results.pose_landmarks:
        h, w, _ = cv_image.shape
        # 获取左/右肩、肘、腕的坐标
        right_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        right_elbow = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW]
        right_wrist = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]
        # 转为像素坐标
        sx, sy = int(right_shoulder.x * w), int(right_shoulder.y * h)
        ex, ey = int(right_elbow.x * w), int(right_elbow.y * h)
        wx, wy = int(right_wrist.x * w), int(right_wrist.y * h)
        # 获取深度值
        depth_v = 0
        if depth_image is not None:
            h, w = depth_image.shape
            if 0 <= ex < w and 0 <= ey < h:
                depth_v = depth_image[ey, ex]
        if depth_v < 1200:
            return (sx, sy, ex, ey, wx, wy, depth_v)
    return None

def get_right_pose2(cv_image):
    return(0,0,0,0,112,500,0)

skip = False


def finger_status(hand_img, hand_landmarks):
    global cls_nm, conf, clf,cls
    res = "unk"
    tips = [4, 8, 12, 16, 20]
    pips = [1, 5, 9, 13, 17]
    status = []
    extended_left = sum(-1 for tip in tips if hand_landmarks.landmark[tip].x <= hand_landmarks.landmark[tip-3].x)
    extended_right = sum(1 for tip in tips if hand_landmarks.landmark[tip].x > hand_landmarks.landmark[tip-3].x)
    
    bigUp = hand_landmarks.landmark[4].y < hand_landmarks.landmark[1].y

    if extended_left <= -4 or extended_right  >=4:
        if bigUp:
            res = "palm"
        else:
            features = extract_features(hand_landmarks)
            features_for_predict = convert_feature_order(features)  # 转换为训练时的顺序
            if features.shape[0] == 42:
                pred = clf.predict(features_for_predict.reshape(1, -1))[0]
                #prob = clf.predict_proba(features_for_predict.reshape(1, -1))[0]
                res = cls[pred]
                #conf = prob.max()
    else:
        res = "victory"
        if bigUp:
            features = extract_features(hand_landmarks)
            features_for_predict = convert_feature_order(features)  # 转换为训练时的顺序
            if features.shape[0] == 42:
                pred = clf.predict(features_for_predict.reshape(1, -1))[0]
                res = cls[pred]

    cv2.putText(hand_img, f"Value: {extended_left}, {extended_right} {bigUp}  {res}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return res

def gesture_name(status):
    if status == [False, True, True, False, False]:
        return "victory"
    elif status == [False, False, False, False, False]:
        return "fist"
    elif status == [True, True, True, True, True]:
        return "palm"
    else:
        return "n/a"
    
def mp_gesture(hand_img):
    global hands_detector,cls_nm,conf
    h, w, _ = hand_img.shape
    img_rgb = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                #cv2.circle(hand_img, (x, y), 5, (0, 0, 255), -1)  # 红色圆点
            
            for i in [4, 8, 12, 16, 20]:
                x1 = int(hand_landmarks.landmark[i].x * w)
                y1 = int(hand_landmarks.landmark[i].y * h)
                cv2.circle(hand_img, (x1, y1), 5, (0, 255, 0), -1)
            
            #for i in [2, 6, 10, 14, 18]:
            for i in [1, 5, 9, 13, 17]:
                x2 = int(hand_landmarks.landmark[i].x * w)
                y2 = int(hand_landmarks.landmark[i].y * h)
                cv2.circle(hand_img, (x2, y2), 5, (255, 0, 0), -1)

            status = finger_status(hand_img, hand_landmarks)
            gesture = gesture_name(status)
            cls_nm = gesture
    cv2.imshow('Hand', hand_img)

def image_callback2(msg):
    global last_time, fps, result_pub, cy_history, direction,bridge,drop,depth_image,depth_value,cls_nm,conf
    global yolo_queue, x_min_new, y_min_new, x_max_new, y_max_new,skip

    # 计算滑动平均帧率上
    current_time = time.time()
    dt = current_time - last_time
    last_time = current_time
    if dt > 0:
        fps_window.append(1.0 / dt)
    if len(fps_window) > 0:
        avg_fps = sum(fps_window) / len(fps_window)
    else:
        avg_fps = 0.0
        
    try:
        depth_value = None
        cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
        skip = not skip
        handbox = None
        if skip:
            handbox = None
            # data = (cv_image, x_min_new, y_min_new, x_max_new, y_max_new)
            # try:
            #     yolo_queue.put_nowait(data)
            # except queue.Full:
            #     pass
        else:

            start_time = time.time()
            #handbox = get_min_hand_cy_with_mediapipe(cv_image)
            handbox = get_right_pose(cv_image)
            #print(f"mp:{time.time()-start_time:.3f}")
        if handbox is not None:
            # x_min, y_min, x_max, y_max, hand_cx, hand_cy,depth_value = handbox
            # expand = 30
            # h, w, _ = cv_image.shape
            # x_min_new = max(x_min - expand, 0)
            # y_min_new = max(y_min - expand, 0)
            # x_max_new = min(x_max + expand, w - 1)
            # y_max_new = min(y_max + expand, h - 1)
            sx,sy,ex,ey,wx,wy,depth_value = handbox
            hand_cx = wx
            hand_cy = wy
            expand = 112
            h, w, _ = cv_image.shape
            x_min_new = max(wx - expand, 0)
            y_min_new = max(wy - (expand), 0)
            x_max_new = min(wx + expand, w - 1)
            y_max_new = min(wy + (expand), h - 1)

            # x_min_new = 0 #max(wx - expand, 0)
            # y_min_new = 200 #max(wy - (expand), 0)
            # x_max_new = 250 #min(wx + expand, w - 1)
            # y_max_new = 640 #min(wy + (expand), h - 1)
            try:
                #hand_img = cv_image.copy()
                #rgb_img = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                #pd.get_bodies(cv_image)
                cv2.imshow("Movenet", cv_image)
                hand_img = cv_image[y_min_new:y_max_new, x_min_new:x_max_new]
                if hand_img is not None and hand_img.size > 0:
                    data = (cv_image, x_min_new, y_min_new, x_max_new, y_max_new)
                    yolo_queue.put_nowait(data)
                    #mp_gesture(cv_image)
            except queue.Full:
                pass  # 丢弃

            # 方向判断逻辑
            cy_history.append(hand_cy)
            if len(cy_history) > history_length:
                cy_history.pop(0)
            # 计算平均变化量
            if len(cy_history) == history_length:
                delta = cy_history[-1] - cy_history[0]
                # 设置阈值，避免偶尔抖动
                threshold = 30
                if abs(delta) < threshold:
                    direction = "static"
                    if delta > 10:
                        direction = "down"
                elif delta < 0:
                    direction = "up"
                else:
                    direction = "down"
                
            else:
                direction = "unknown"
            
            if result_pub is not None:
                send_msg = f"{cls_nm},{conf:.2f},{hand_cx},{hand_cy},{direction}"
                result_pub.publish(send_msg)
            cv2.rectangle(cv_image, (x_min_new, y_min_new), (x_max_new, y_max_new), (0, 255, 0), 2)
            cv2.putText(cv_image, f"{cls_nm}", (hand_cx, hand_cy), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            # 画线表示手臂
            cv2.line(cv_image, (sx, sy), (ex, ey), (0, 255, 0), 3)
            cv2.line(cv_image, (ex, ey), (wx, wy), (0, 255, 0), 3)
            
            cv2.putText(cv_image, f"FPS: {avg_fps:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(cv_image, f"Direction: {direction} Conf:{conf}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('YOLOv8 Detection', cv_image)
            cv2.waitKey(1)

    except CvBridgeError as e:
        rospy.logerr("CvBridge Error: {0}".format(e))
    
    

def image_callback3(msg):
    global last_time, fps, result_pub, cy_history, direction, bridge, drop, depth_image, depth_value
    try:
        min_msg = None
        cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")

        # 计算滑动平均帧率
        current_time = time.time()
        dt = current_time - last_time
        last_time = current_time
        if dt > 0:
            fps_window.append(1.0 / dt)
        if len(fps_window) > 0:
            avg_fps = sum(fps_window) / len(fps_window)
        else:
            avg_fps = 0.0

        # 使用已定义的mp_hands和hands_detector检测右手
        h, w, _ = cv_image.shape
        results = hands_detector.process(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                if label == "Left":
                    # 画关键点
                    for lm in hand_landmarks.landmark:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(cv_image, (cx, cy), 4, (0, 255, 0), -1)
                    # 画包围框
                    x_list = [int(lm.x * w) for lm in hand_landmarks.landmark]
                    y_list = [int(lm.y * h) for lm in hand_landmarks.landmark]
                    x_min, x_max = min(x_list), max(x_list)
                    y_min, y_max = min(y_list), max(y_list)
                    cv2.rectangle(cv_image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
                    cv2.putText(cv_image, "Right Hand", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(cv_image, f"FPS: {avg_fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Detection', cv_image)
    except CvBridgeError as e:
        rospy.logerr("CvBridge Error: {0}".format(e))
    cv2.waitKey(1)

def image_callback(msg):
    global last_time, fps, result_pub, cy_history, direction,bridge,drop,depth_image,depth_value
    try:
        # drop = not drop
        # if drop:
        #     return
        min_msg = None
        cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
        
        #results = model.predict(cv_image, conf=0.5,verbose=False)
        results = model(cv_image, conf=0.5,verbose=False,imgsz=320)
        boxes = results[0].boxes
        detection_msgs = []

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            detection_msgs.append({
                "msg": f"{cls[cls_id]},{conf:.2f},{cx},{cy}",
                "cy": cy,
                "cx": cx
            })

        min_msg = None
        min_cy = None
        # 找到y值最小的box
        if detection_msgs:
            min_box = min(detection_msgs, key=lambda d: d["cy"])
            min_msg = min_box["msg"]
            min_cy = min_box["cy"]
            min_cx = min_box["cx"]
            
            # 获取深度值
            depth_value = None
            if depth_image is not None:
                h, w = depth_image.shape
                if 0 <= min_cy < h and 0 <= min_cx < w:
                    depth_value = depth_image[min_cy, min_cx]

            if depth_value is not None and depth_value < 850:
                # 方向判断逻辑
                cy_history.append(min_cy)
                if len(cy_history) > history_length:
                    cy_history.pop(0)
                # 计算平均变化量
                if len(cy_history) == history_length:
                    delta = cy_history[-1] - cy_history[0]
                    # 设置阈值，避免偶尔抖动
                    threshold = 20
                    if abs(delta) < threshold:
                        direction = "static"
                        if delta > 10:
                            direction = "down"
                    elif delta < 0:
                        direction = "up"
                    else:
                        direction = "down"
                    
                else:
                    direction = "unknown"
                
                if result_pub is not None:
                    result_pub.publish(f"{min_msg},{direction}")

        annotated_frame = results[0].plot()
        
         # 计算滑动平均帧率
        current_time = time.time()
        dt = current_time - last_time
        last_time = current_time
        if dt > 0:
            fps_window.append(1.0 / dt)
        if len(fps_window) > 0:
            avg_fps = sum(fps_window) / len(fps_window)
        else:
            avg_fps = 0.0
            
        cv2.putText(annotated_frame, f"FPS: {avg_fps:.2f} {min_msg}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Direction: {direction} Depth:{depth_value}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('YOLOv8 Detection', annotated_frame)
    except CvBridgeError as e:
        rospy.logerr("CvBridge Error: {0}".format(e))
    cv2.waitKey(1)

def main():
    global result_pub,dir_pub
    rospy.init_node('image_subscriber', anonymous=True)
    rospy.Subscriber("/camera/color/image_raw", Image, image_callback2)
    #rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, depth_callback)
    result_pub = rospy.Publisher("/yolo_hand_result", String, queue_size=10)
    #dir_pub = rospy.Publisher("/yolo_hand_dir", String, queue_size=10)
    rospy.spin()

if __name__ == '__main__':
    main()
