import rospy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from flask import Flask, jsonify,request
import threading
import base64
import cv2
import numpy as np
import json

app = Flask(__name__)
cmd_pub = None
latest_image = None
lock = threading.Lock()
first=True
def image_callback(msg):
    global first
    global latest_image
    with lock:
        latest_image = msg.data  # CompressedImage.data is bytes
        if first:
            with open("first_image.jpg", "wb") as f:
                f.write(latest_image)
            rospy.loginfo("First image received, saved as first_image.jpg")
            first = False

def ros_spin():
    rospy.init_node('image_server_node', anonymous=True)
    rospy.Subscriber('/camera/color/image_raw/compressed', CompressedImage, image_callback)
    rospy.spin()

@app.route('/get_image', methods=['GET'])
def get_image():
    with lock:
        if latest_image is None:
            return jsonify({'error': 'No image received yet'}), 404
        img_b64 = base64.b64encode(latest_image).decode('utf-8')
    return jsonify({'image': img_b64})

@app.route('/set_cmd', methods=['POST'])
def set_cmd():
    global cmd_pub
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON'}), 400
    data = request.get_json()
    try:
        json_str = json.dumps(data, ensure_ascii=False)
        if cmd_pub is not None:
            cmd_pub.publish(json_str)
            print("Command published:", json_str)
            return jsonify({'status': 'ok'})
        else:
            return jsonify({'error': 'Publisher not ready'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    

if __name__ == '__main__':
    rospy.init_node('image_server_node', anonymous=True)
    rospy.Subscriber('/camera/color/image_raw/compressed', CompressedImage, image_callback)
    cmd_pub = rospy.Publisher('/set_cmd', String, queue_size=10)
    # 启动 Flask 服务在子线程
    flask_thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000))
    flask_thread.daemon = True
    flask_thread.start()
    rospy.spin()