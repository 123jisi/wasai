# coding: utf-8

#!/usr/bin/env python3

import rospy
import json
import math
import numpy as np
from humanoid_plan_arm_trajectory.srv import planArmTrajectoryBezierCurve, planArmTrajectoryBezierCurveRequest
from humanoid_plan_arm_trajectory.msg import bezierCurveCubicPoint, jointBezierTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from kuavo_msgs.srv import changeArmCtrlMode, changeArmCtrlModeRequest
from kuavo_msgs.msg import sensorsData
from kuavo_msgs.msg import robotHandPosition, robotHeadMotionData
from kuavo_msgs.msg import armTargetPoses
import random
from std_msgs.msg import String 
import time
import asyncio
import websockets
from queue import Queue
import threading
from kuavo_msgs.srv import playmusic, playmusicRequest
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
import cv2
import requests

cv_image = None
otherws = None
cmd_queue = Queue()
g_gesture = None
def start_ws_server_thread(queue):
        print("WebSocket服务器已启动，等待连接...")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(ws_server(queue))

async def send_result_to_other_host(result=None):
    global otherws
    #global OTHER_WS_HOST
    #async with websockets.connect(OTHER_WS_HOST) as ws:
    try:
        await otherws.send(json.dumps({"result": f"{result}"}))
    except websockets.ConnectionClosed:
        print("WebSocket连接已关闭，无法发送结果")
    except Exception as e:
        print(f"发送结果到其他主机时发生错误: {e}")

async def ws_server(queue):
    async def handler(websocket,path):
        global OTHER_WS_HOST,otherws,g_gesture
        client_ip, client_port = websocket.remote_address
        otherws = websocket
        print(f"收到来自 {client_ip}:{client_port} 的连接")
        #OTHER_WS_HOST = f"ws://{client_ip}:{8765}"
        async for message in websocket:
            data = json.loads(message)
            cmd = data.get("cmd")
            if cmd:
                queue.put(cmd)
                g_gesture = data.get("name")
                print(f"收到命令: {cmd}, 手势: {g_gesture}")
            #await websocket.send(json.dumps({"result": "success"}))
    async with websockets.serve(handler, "0.0.0.0", 8760):
        print("WebSocket服务器已启动，等待连接2...")
        await asyncio.Future()  # run forever


class ComprehensiveRobotControl:
    def __init__(self):
        # 初始化节点
        rospy.init_node('fist_guesing')
        
        # 初始化状态变量
        self.joint_state = JointState()
        self.hand_state = robotHandPosition()
        self.head_state = robotHeadMotionData()
        self.arm_target_pose = armTargetPoses()
        self.current_arm_joint_state = []
        self.gesture = None
        self.dir = None
        self.game_state = "init"  # 初始状态为准备
        
        # 发布者
        self.arm_pub = rospy.Publisher('/kuavo_arm_traj', JointState, queue_size=1, tcp_nodelay=True)
        self.hand_pub = rospy.Publisher('/control_robot_hand_position', robotHandPosition, queue_size=1, tcp_nodelay=True)
        self.head_pub = rospy.Publisher('/robot_head_motion_data', robotHeadMotionData, queue_size=1, tcp_nodelay=True)
        self.targetpos_pub = rospy.Publisher('/kuavo_arm_target_poses', armTargetPoses, queue_size=10)
        # 订阅者
        rospy.Subscriber('/bezier/arm_traj', JointTrajectory, self.traj_callback, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber('/sensors_data_raw', sensorsData, self.sensors_data_callback, queue_size=1, tcp_nodelay=True)
        #rospy.Subscriber("/yolo_hand_result", String, self.gesture_callback)

        

        # 其它主机的WebSocket地址
        

    
    

    def load_tact_file(self, file_path):
        """加载并解析.tact文件"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data

    def process_frame(self, frame):
        """处理单个关键帧数据"""
        servos = frame['servos']
        
        # 处理手指数据 (14-26)
        left_hand = [max(0, int(pos)) for pos in servos[14:20]]
        right_hand = [max(0, int(pos)) for pos in servos[20:26]]
        self.hand_state.left_hand_position = left_hand
        self.hand_state.right_hand_position = right_hand
        
        # 处理头部数据 (26-28)
        self.head_state.joint_data = servos[26:28]

    def change_control_mode(self, mode):
        """切换控制模式"""
        try:
            rospy.wait_for_service('humanoid_change_arm_ctrl_mode')
            change_mode = rospy.ServiceProxy('humanoid_change_arm_ctrl_mode', changeArmCtrlMode)
            req = changeArmCtrlModeRequest()
            req.control_mode = mode
            change_mode(req)
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")

    def sensors_data_callback(self, msg):
        """处理传感器数据回调"""
        self.current_arm_joint_state = msg.joint_data.joint_q[12:26]
        self.current_arm_joint_state = [round(pos, 2) for pos in self.current_arm_joint_state]
        self.current_arm_joint_state.extend([0] * 14)

    def traj_callback(self, msg):
        """处理轨迹回调"""
        if len(msg.points) == 0:
            return
        point = msg.points[0]
        self.joint_state.name = [
            "l_arm_pitch", "l_arm_roll", "l_arm_yaw",
            "l_forearm_pitch", "l_hand_yaw", "l_hand_pitch", "l_hand_roll",
            "r_arm_pitch", "r_arm_roll", "r_arm_yaw", 
            "r_forearm_pitch", "r_hand_yaw", "r_hand_pitch", "r_hand_roll"
        ]
        # 将关节位置和速度从弧度转换为角度
        self.joint_state.position = [math.degrees(pos) for pos in point.positions[:14]]
        self.joint_state.velocity = [math.degrees(vel) for vel in point.velocities[:14]]
        self.joint_state.effort = [0] * 14


    def plan_arm_trajectory(self, action_data):
        """规划手臂轨迹"""
        service_name = '/bezier/plan_arm_trajectory'
        try:
            rospy.wait_for_service(service_name)
            plan_service = rospy.ServiceProxy(service_name, planArmTrajectoryBezierCurve)
            req = self.create_bezier_request(action_data)
            res = plan_service(req)
            return res.success
        except rospy.ServiceException as e:
            rospy.logerr(f"轨迹规划服务调用失败: {e}")
            return False

    def create_bezier_request(self, action_data):
        """创建贝塞尔曲线请求"""
        req = planArmTrajectoryBezierCurveRequest()
        # 为每个关节创建贝塞尔曲线轨迹
        for key, value in action_data.items():
            msg = jointBezierTrajectory()
            for frame in value:
                point = bezierCurveCubicPoint()
                point.end_point = frame[0]
                point.left_control_point = frame[1]
                point.right_control_point = frame[2]
                msg.bezier_curve_points.append(point)
            req.multi_joint_bezier_trajectory.append(msg)
        
        req.start_frame_time = 0
        req.end_frame_time = 22  # 可根据实际需求调整
        req.joint_names = self.joint_state.name
        return req
    

    def create_action_data(self):
        """
        直接创建动作数据，而不是从.tact文件读取
        
        Returns:
            list: 包含关键帧数据的列表
        """
        frames = [
            {
                "servos": [20,0,0,-30,0,0,0,20,0,0,-30,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                "keyframe": 50,
                "attribute": {str(i+1): {"CP": [[0,0],[36,0]]} for i in range(28)}
            },
            {
                "servos": [20, 0, 0, -30, 0, 0, 0, -25, 0, 38, -49, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "keyframe": 120,
                "attribute": {str(i+1): {"CP": [[-36,0],[40,0]]} for i in range(28)}
            }
            # 可以继续添加更多关键帧...
        ]
        return {"frames": frames}
    
    def do_action(self, action_data, count):
        # 规划并执行轨迹
        if self.plan_arm_trajectory(action_data):
            rate = rospy.Rate(100)  # 100Hz控制频率
            frame_count = 0  # 帧计数器
            print("轨迹规划成功，开始执行动作")
            while not rospy.is_shutdown():
                # 发布手臂轨迹
                self.arm_pub.publish(self.joint_state)
                
                frame_count += 1
                rate.sleep()
                #print(f"当前帧: {frame_count}, 关节状态: {self.joint_state.position}")
                # 检查是否完成所有帧的执行
                if frame_count > count:  # 
                    break

    def do_wave_action(self, action_data, count):
        # 规划并执行轨迹
        if self.plan_arm_trajectory(action_data):
            rate = rospy.Rate(100)  # 100Hz控制频率
            frame_count = 0  # 帧计数器
            print("轨迹规划成功，开始执行动作")
            while not rospy.is_shutdown():
                # 发布手臂轨迹
                self.arm_pub.publish(self.joint_state)

                if frame_count == 10:
                    # print("握拳准备")
                    self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                    self.hand_state.right_hand_position = [80, 20, 50, 50, 50, 50]  # 右手位置
                    self.hand_pub.publish(self.hand_state)

                if frame_count == count*2-100:
                    #selected = random.choice([0, 1, 2])
                    rospy.loginfo(f"检测到的手势: {self.gesture}")
                    
                    if self.gesture == "victory": #if(selected == 0):
                        print("握拳")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                        self.hand_state.right_hand_position = [80, 20, 100, 100, 100, 100]  # 右手位置
                    
                    elif self.gesture == "fist": #elif(selected == 1):
                        print("手掌")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  
                        self.hand_state.right_hand_position = [0, 0, 0, 0, 0, 0]
                    
                    else : #elif(selected == 2):
                        print("剪刀")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                        self.hand_state.right_hand_position = [80, 80, 0, 0, 80, 80]

                    self.hand_pub.publish(self.hand_state)
                frame_count += 1
                rate.sleep()
                #print(f"当前帧: {frame_count}, 关节状态: {self.joint_state.position}")
                # 检查是否完成所有帧的执行
                if frame_count > count*2 :  # 
                    break            


    def do_updown_action(self, action_data, count):
        result = None
        # 规划并执行轨迹

        if self.plan_arm_trajectory(action_data):
            rate = rospy.Rate(100)  # 100Hz控制频率
            frame_count = 0  # 帧计数器
            selected = g_gesture #random.choice(['fist', 'palm', 'victory']) #victory is just scissor

            print("轨迹规划成功，开始执行动作")
            while not rospy.is_shutdown():
                # 发布手臂轨迹
                self.arm_pub.publish(self.joint_state)

                if frame_count == 1:
                    # print("握拳准备")
                    self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                    self.hand_state.right_hand_position = [80, 20, 50, 50, 50, 50]  # 右手位置,虚握
                    self.hand_pub.publish(self.hand_state)

                elif frame_count == count:
                    if(selected == "fist"):
                        print("机器人:握拳")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                        self.hand_state.right_hand_position = [80, 20, 100, 100, 100, 100]  # 右手位置
                    
                    elif(selected == "palm"):
                        print("机器人:手掌")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  
                        self.hand_state.right_hand_position = [0, 0, 0, 0, 0, 0]
                    
                    else : 
                        print("机器人:剪刀")
                        self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                        self.hand_state.right_hand_position = [80, 80, 0, 0, 80, 80]
                    self.hand_pub.publish(self.hand_state)

                elif frame_count == count*2+40:

                    # try:
                    #     if cv_image is not None:
                    #         result = self.upload_cv_image(cv_image)
                    #         if isinstance(result, np.ndarray):
                    #             cv2.imshow('Result', result)
                    #         else:
                    #             img_with_result=self.draw_result_on_image(cv_image, result)
                    #             cv2.imshow('Result', img_with_result)
                    # except Exception as e:
                    #     rospy.logerr(f"上传图片失败: {e}")
                
                    asyncio.run(send_result_to_other_host("ok")) #报告控制端,动作已完成
                    rospy.loginfo(f"动作已完成: 发送反馈到控制端")
                    # if self.gesture == selected:
                    #     result = "eq"
                    # elif self.gesture == "fist" and selected == "palm":
                    #     result = "success"
                    # elif self.gesture == "palm" and selected == "victory":
                    #     result = "success"
                    # elif self.gesture == "victory" and selected == "fist":
                    #     result = "success"
                    # else:
                    #     result = "fail"
                    break

                frame_count += 1
                rate.sleep()
                #if frame_count > count*2 :  # 
                #    break           
        return result

    def get_cmd(self):
        global cmd_queue
        try:
            cmd = cmd_queue.get_nowait()
            print(f"收到WebSocket命令: {cmd}")
            return cmd
        except:
            pass
        return None
    
    def playMusic(self,fname):
        try:
            rospy.wait_for_service('/play_music')
            mu = rospy.ServiceProxy('/play_music', playmusic)
            req = playmusicRequest()
            req.music_number = f"/home/lab/.config/lejuconfig/music/{fname}.mp3"  # 音乐文件路径
            req.volume = 100 
            mu(req)
            #print(f"play music: {fname}")

        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")

    def execute_action(self, prepare_data, recover_data,updown_data):
        global cv_image
        """执行动作序列"""
        # 加载动作文件
        #data = self.load_tact_file(tact_file)
        #data = self.create_action_data()
        prepare_frames = prepare_data['frames']
        recover_frames = recover_data['frames']
        updown_frames = updown_data['frames']
        # 切换到轨迹控制模式
        
        
        # 生成贝塞尔曲线轨迹数据（仅用于手臂）
        prepare_action_data = self.process_frames_to_bezier(prepare_frames)
        recover_action_data = self.process_frames_to_bezier(recover_frames)
        updown_action_data = self.process_frames_to_bezier(updown_frames)
        
        prepare_count = prepare_frames[-1]['keyframe']
        recover_count = recover_frames[-1]['keyframe']
        updown_count = updown_frames[-1]['keyframe']
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            rate.sleep()
            #print("等待准备命令...")
            cmd = self.get_cmd()

            if cmd =="ready_cn" or cmd == "ready_en":  #国内
                print("收到准备命令，开始执行动作")
                self.game_state = "started"

                if "cn" in cmd or "en" in cmd:
                    threading.Thread(target=self.playMusic,args=(cmd,),daemon=True).start()

                self.change_control_mode(2)
                self.do_action(prepare_action_data, prepare_count)

                rospy.sleep(0.5)
                
                self.head_state.joint_data = [0, 0]  
                self.head_pub.publish(self.head_state)

                #if "cn" in cmd or "en" in cmd:
                #    threading.Thread(target=self.playMusic,args=(cmd,),daemon=True).start()
                if("cn" in cmd):
                    rospy.sleep(1) 
                    threading.Thread(target=self.playMusic,args=('start_cn',),daemon=True).start()
                elif("en" in cmd):
                    rospy.sleep(1) 
                    threading.Thread(target=self.playMusic,args=('start_en',),daemon=True).start()

                if("en" in cmd):
                    self.do_action(updown_action_data, updown_count+50)
                    self.do_action(updown_action_data, updown_count)
                else:
                    self.do_action(updown_action_data, updown_count)
                    self.do_action(updown_action_data, updown_count)
                
                if("en" in cmd):
                    rospy.sleep(0.5)
                result = self.do_updown_action(updown_action_data, updown_count)
                self.game_state = "over"
                
                #asyncio.run(send_result_to_other_host(result))
                rospy.sleep(2)  # 等待结果发送完成
                self.do_action(recover_action_data, recover_count)
                #rospy.sleep(2) 
                print("动作执行完成了")
                self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                self.hand_state.right_hand_position = [0, 0, 0, 0, 0, 0]  # 右手位置
                self.hand_pub.publish(self.hand_state)

                self.head_state.joint_data = [0, 0]  # 头部恢复
                self.head_pub.publish(self.head_state)
                self.change_control_mode(1)


            elif cmd == "ready" : #德国
                print("收到准备命令，开始执行动作")
                self.change_control_mode(2)
                self.do_action(prepare_action_data, prepare_count)
                
                self.head_state.joint_data = [0, 10]  
                self.head_pub.publish(self.head_state)

            elif cmd == "start" :#德国
                print("收到开始命令，开始执行动作")
               
                result = self.do_updown_action(updown_action_data, updown_count)
                asyncio.run(send_result_to_other_host(result))
                rospy.sleep(2)  # 等待结果发送完成
                print("动作执行完成了")
                self.hand_state.left_hand_position = [0, 0, 0, 0, 0, 0]  # 左手位置
                self.hand_state.right_hand_position = [0, 0, 0, 0, 0, 0]  # 右手位置
                self.hand_pub.publish(self.hand_state)

                self.head_state.joint_data = [0, 0]  # 头部恢复
                self.head_pub.publish(self.head_state)
                self.change_control_mode(1)

            elif cmd == "upload":
                try:
                    if cv_image is not None:
                        result = self.upload_cv_image(cv_image)
                        if isinstance(result, np.ndarray):
                            cv2.imshow('Result', result)
                            #cv2.imwrite('result.jpg', result)  # 可选：保存图片
                        else:
                            #print("Upload result:", result)
                            img_with_result=self.draw_result_on_image(cv_image, result)
                            cv2.imshow('Result', img_with_result)
                except Exception as e:
                    rospy.logerr(f"上传图片失败: {e}")


            #elif cmd == "stop":
            #    asyncio.run( send_result_to_other_host())

    def draw_result_on_image(self,image, result):
 
        if isinstance(result, dict):
            results = [result]
        elif isinstance(result, list):
            results = result
        else:
            return image

        for res in results:
            x1, y1, x2, y2 = res["x1"], res["y1"], res["x2"], res["y2"]
            label = f'{res["class_name"]} {res["confidence"]:.2f}'
            # 画框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)
            # 写文字
            cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            self.gesture = res["class_name"]
        return image


    def upload_cv_image(self,cv_image, url="http://192.168.40.142:6000/detect11"):
        _, img_encoded = cv2.imencode('.jpg', cv_image)
        files = {'image': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}
        response = requests.post(url, files=files)
        # 如果返回的是图片二进制内容
        if response.headers.get('Content-Type', '').startswith('image/'):
            nparr = np.frombuffer(response.content, np.uint8)
            result_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return result_img
        else:
            # 返回json或其他内容
            #print("Response content:", response.text)
            return response.json()
        
    def process_frames_to_bezier(self, frames):
        """处理帧数据为贝塞尔曲线格式"""
        action_data = {}
        for frame in frames:
            servos = frame['servos']
            keyframe = frame['keyframe']
            attribute = frame['attribute']
            
            for index, value in enumerate(servos[:14]):  # 只处理前14个关节
                key = index + 1
                if key not in action_data:
                    action_data[key] = []
                
                if value is not None:
                    CP = attribute[str(key)]['CP']
                    left_CP, right_CP = CP
                    
                    action_data[key].append([
                        [round(keyframe/100, 1), math.radians(value)],
                        [round((keyframe+left_CP[0])/100, 1), math.radians(value+left_CP[1])],
                        [round((keyframe+right_CP[0])/100, 1), math.radians(value+right_CP[1])]
                    ])
        
        return action_data
    
    def run_asyncio_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def start_server(self):
        self.server = await websockets.serve(self.websocket_handler, self.host, self.port, max_size=2**25)

    async def websocket_handler(self, websocket, path):
        print("WebSocket连接已建立")

    def run(self):
        """主运行函数"""
        global cmd_queue
        # 设置动作文件路径
        tact_file = rospy.get_param('~tact_file', './action_files/起手上海.tact')
        prepare_data = self.load_tact_file(tact_file)
        #prepare_frames = data['frames']

        tact_file = rospy.get_param('~tact_file', './action_files/收手上海.tact')
        recover_data = self.load_tact_file(tact_file)
        # wave_frames = data['frames']
        tact_file = rospy.get_param('~tact_file', './action_files/UpDownOnce_上海.tact')
        updown_data = self.load_tact_file(tact_file)
        try:
            
            ws_thread = threading.Thread(target=start_ws_server_thread, args=(cmd_queue,), daemon=True)
            ws_thread.start()

            up_thread = threading.Thread(target=self.upload_thread, args=(0,), daemon=True)
            up_thread.start()

            self.execute_action(prepare_data, recover_data,updown_data)
           
        except Exception as e:
            rospy.logerr(f"执行动作失败: {e}")
        finally:
            # 确保恢复自然控制模式
            self.change_control_mode(1)

    def upload_thread(self,int):
        while not rospy.is_shutdown():
            try:
                if cv_image is not None:
                    self.upload_cv_image(cv_image)

                if self.game_state != "":
                    try:
                        
                        requests.post("http://192.168.40.142:6000/game_stat", json={"game_state": self.game_state})
                        self.game_state = ""  # 重置状态
                    except Exception as e:
                        rospy.logerr(f"上传game_state失败: {e}")

            except Exception as e:
                rospy.logerr(f"上传图片失败: {e}")
            rospy.sleep(0.06)  

    def gesture_callback(self,msg):
        # 处理接收到的消息
        #rospy.loginfo(f"Received: {msg.data}")
        cls_nm, conf, cx, cy, dir = msg.data.split(',')
        self.gesture = cls_nm
        self.dir = dir

bridge = CvBridge()
def image_callback(msg):
    global bridge,cv_image
    try:
        cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
        cv2.imshow('Detection', cv_image)
        key = cv2.waitKey(1) & 0xFF
        #if key == ord(' '):  # 空格键
        #result = upload_cv_image(cv_image)
        #if isinstance(result, np.ndarray):
        #    cv2.imshow('Result', result)
            #cv2.imwrite('result.jpg', result)  # 可选：保存图片
        #else:
        #    print("Upload result:", result)
    except CvBridgeError as e:
        rospy.logerr("CvBridge Error: {0}".format(e))

if __name__ == '__main__':
    try:
        rospy.Subscriber("/camera/color/image_raw", Image, image_callback)
        controller = ComprehensiveRobotControl()
        #controller.playMusic("Goodbye.wav")
        #controller.playMusic("ready_cn")
        
        controller.run()
    except rospy.ROSInterruptException:
        pass