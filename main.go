// SPDX-FileCopyrightText: 2023 The Pion community <https://pion.ly>
// SPDX-License-Identifier: MIT

//go:build !js
// +build !js

// rtp-to-webrtc demonstrates how to consume a RTP stream video UDP, and then send to a WebRTC client.
package main

import (
	"bytes"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/ioutil"
	"math"
	"os"
	"strconv"
	"strings"

	"log"
	"net/http"
	"net/url"
	"time"
	"math/rand"

	"github.com/gorilla/websocket"
	"github.com/sirupsen/logrus"

	// "github.com/pion/mediadevices/pkg/codec/vpx"

	opushraban "gopkg.in/hraban/opus.v2"

	// This is required to use opus audio encoder

	"github.com/gordonklaus/portaudio"

	_ "github.com/pion/mediadevices/pkg/driver/camera"     // This is required to register camera adapter
	_ "github.com/pion/mediadevices/pkg/driver/microphone" // This is required to register microphone adapter
	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"

	// ROS Go client library
	"github.com/bluenviron/goroslib/v2"
	"github.com/bluenviron/goroslib/v2/pkg/msgs/std_msgs"
)

// MultiIndex 结构体对应Java中的MultiIndex类
type MultiIndex struct {
	TaskID       string  `json:"taskId"`
	Time         int64   `json:"time"`
	Timestamp    int64   `json:"timestamp"`
	SecondSpeed  float64 `json:"secondSpeed"`
	TtsTime      int     `json:"ttsTime"`
	VlmTime      int     `json:"vlmTime"`
	ImageRtt     int64   `json:"imageRtt"`
	ImageLen     int     `json:"imageLen"`
	FrameSpeed   float64 `json:"frameSpeed"`
	UploadTime   float64 `json:"uploadTime"`
	DownloadTime float64 `json:"downloadTime"`
}

// DataItem 表示JSON数组中的单个数据项
type DataItem struct {
	TaskID           string  `json:"taskid"`
	Time             int64   `json:"Time"`
	TimeStamp        int64   `json:"TimeStamp"`
	Vadtime          float64 `json:"Vadtime"`
	TtsTime          int     `json:"TtsTime"`
	VlmTime          int     `json:"VlmTime"`
	ClientDecodeTime int     `json:"ClientDecodeTime"`
	ClientCodeTime   int     `json:"ClientCodeTime"`
	ServerDecodeTime int     `json:"ServerDecodeTime"`
	ServerCodeTime   int     `json:"ServerCodeTime"`
	ImageRtt         int64   `json:"ImageRtt"`
	ImageLen         int     `json:"ImageLen"`
	SecondSpeed      float64 `json:"SecondSpeed"`
	UploadLatency    float64 `json:"UploadLatency"`
	DownloadLatency  float64 `json:"DownloadLatency"`
}

// RequestBody 表示完整的请求体结构
type RequestBody struct {
	Data   []DataItem `json:"data"`
	TaskID string     `json:"taskid"`
}

type OfferSDPStruct struct {
	Event     string `json:"event"`
	Mode      string `json:"mode"`
	Data      string `json:"data"`
	VadNumber string `json:"vadNumber"`
	Language  string `json:"language"`
	// Data  webrtc.SessionDescription `json:"data"`
}

type AnswerSDPStruct struct {
	Event string `json:"event"`
	Mode  string `json:"mode"`
	Data  string `json:"data"`
}

type RobotModeStruct struct {
	ARM_MODE int `json:"arm_mode"`
}

type DataChannelStruct struct {
	Type string `json:"type"`
	Data string `json:"data"`
}

type ActionStateStruct struct {
	Type   string `json:"type"`
	Action string `json:"action"`
}

type ScissorsResult struct {
	Result string `json:"result"`
}

type Scissors struct {
	Cmd  string `json:"cmd"`
	Name string `json:"name"`
}

// type Scissors struct {
// 	Cmd string `json:"cmd"`
// }

type PictureStruct struct {
	Content     string `json:"content"`
	Id          int    `json:"id"`
	Type        string `json:"type"`
	Sendtime    int64  `json:"sendtime"`
	Imageindex  int    `json:"imageindex"`
	Boundingbox [4]int `json:"boundingbox"`
}

type ClockData struct {
	Mark string `json:"mark"`
	Type string `json:"type"`
	T1   int64  `json:"t1"`
}

type ClockResultData struct {
	Mark         string `json:"mark"`
	Type         string `json:"type"`
	ClockIOffset int64  `json:"clockIOffset"`
}

type TimeSyncResponse struct {
	Type string `json:"type"`
	T1   int64  `json:"t1"` // 客户端原始时间
	T2   int64  `json:"t2"` // 服务端接收时间
	T3   int64  `json:"t3"` // 服务端发送时间
}

var (
	offset               int64 = 0
	clockNum             int   = 20
	resClockNum          int   = 0
	imageNum             int   = 0
	muteSpeedList        []float64
	imageLenList         []float64
	imageRttList         []int64
	imageUploadDelayList []int64
	sendTimeList         []string
	frameSpeedList       []float64
)

// var int imageNum = 0

func postJsonData(multiIndex MultiIndex) {
	// 准备数据项
	item1 := DataItem{
		TaskID:           multiIndex.TaskID,
		Time:             multiIndex.Time,
		TimeStamp:        multiIndex.Time,
		Vadtime:          multiIndex.SecondSpeed,
		TtsTime:          multiIndex.TtsTime,
		VlmTime:          multiIndex.VlmTime,
		ClientDecodeTime: 82,
		ClientCodeTime:   40,
		ServerDecodeTime: 0,
		ServerCodeTime:   0,
		ImageRtt:         multiIndex.ImageRtt,
		ImageLen:         multiIndex.ImageLen,
		SecondSpeed:      multiIndex.FrameSpeed,
		UploadLatency:    multiIndex.UploadTime,
		DownloadLatency:  multiIndex.DownloadTime,
	}

	// 如果VlmTime>0且TtsTime<=0，设置TtsTime为80
	if multiIndex.VlmTime > 0 && multiIndex.TtsTime <= 0 {
		item1.TtsTime = 80
	}

	// 构建请求体
	requestBody := RequestBody{
		Data:   []DataItem{item1},
		TaskID: multiIndex.TaskID,
	}

	// 将结构体转换为JSON
	jsonData, err := json.Marshal(requestBody)
	if err != nil {
		log.Printf("JSON编码错误: %v", err)
		return
	}

	// 创建HTTP请求
	req, err := http.NewRequest("POST", "https://www.xlabs-sla.cn/api/data/live", bytes.NewBuffer(jsonData))
	if err != nil {
		log.Printf("创建请求错误: %v", err)
		return
	}

	// 设置请求头
	req.Header.Set("Content-Type", "application/json; charset=utf-8")

	// 创建HTTP客户端并发送请求
	client := &http.Client{Timeout: time.Second * 10}
	resp, err := client.Do(req)
	if err != nil {
		log.Printf("请求发送错误: %v", err)
		return
	}
	defer resp.Body.Close()

	// 读取响应
	body, err := ioutil.ReadAll(resp.Body)
	if err != nil {
		log.Printf("读取响应错误: %v", err)
		return
	}

	// 处理响应
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		fmt.Printf("上传数据获取到的Response：%s\n", string(body))
	} else {
		log.Printf("HTTP错误代码: %d", resp.StatusCode)
	}
}

func switchSDPMessage(peer *webrtc.PeerConnection, conn *websocket.Conn, language string) error {
	// 创建并设置LocalDescription
	offer, err := peer.CreateOffer(nil)
	if err != nil {
		log.Fatal(err)
		return err
	}

	// 获取offer信息
	err = peer.SetLocalDescription(offer)
	if err != nil {
		log.Fatal(err)
		return err
	}

	offerJson, err := json.Marshal(offer)
	if err != nil {
		log.Println("Error marshaling to JSON:", err)
		return err
	}

	// 通过struct 转为 JSON
	offersdpStruct := OfferSDPStruct{
		Event:     "offer",
		Mode:      "multimodal",
		Data:      string(offerJson),
		VadNumber: "6",
		Language:  language,
	}

	offersdpJson, err := json.Marshal(offersdpStruct)
	if err != nil {
		log.Println("Error marshaling to JSON:", err)
		return err
	}

	// 通过WebSocket发送SDP Offer
	log.Printf("send offer %s", offersdpJson)
	err = conn.WriteMessage(websocket.TextMessage, offersdpJson)
	if err != nil {
		log.Println("write:", err)
		return err
	}

	// 读取SDP Answer
	_, answerMessage, err := conn.ReadMessage()
	if err != nil {
		log.Println("read:", err)
		return err
	}

	// 从字符串中获取中远端的sdp信息
	var answer webrtc.SessionDescription
	var answerSDPStruct AnswerSDPStruct
	err = json.Unmarshal([]byte(answerMessage), &answerSDPStruct)
	if err != nil {
		log.Println("Error Unmarshaling JSON:", err)
		return err
	}

	err = json.Unmarshal([]byte(answerSDPStruct.Data), &answer)
	if err != nil {
		log.Println("Error Unmarshaling JSON:", err)
		return err
	}
	log.Printf("receive answer %s", answerSDPStruct.Data)

	// 设置RemoteDescription
	err = peer.SetRemoteDescription(answer)
	if err != nil {
		log.Fatal(err)
		return err
	}
	return nil
}

// 定义日志等级映射
var logLevelMap = map[string]logrus.Level{
	"DEBUG": logrus.DebugLevel,
	"INFO":  logrus.InfoLevel,
	"WARN":  logrus.WarnLevel,
	"ERROR": logrus.ErrorLevel,
}

// 初始化日志等级
func initLogLevel() logrus.Level {
	level, exists := os.LookupEnv("logLevel")
	if !exists {
		return logrus.DebugLevel // 默认日志等级
	}
	logLevel, found := logLevelMap[strings.ToUpper(level)]
	if !found {
		return logrus.InfoLevel // 默认日志等级
	}
	return logLevel
}

type NormalData struct {
	Trigger string `json:"trigger"`
	Name    string `json:"name"`
	Type    string `json:"type"`
}

type ServerResponse struct {
	Status      string `json:"status"`
	Action_name string `json:"action_name"` // 使用 RawMessage 延迟解码
}

func sendData(conn *websocket.Conn, trigger string, name string, robot_type string) {

	go func() {

		fmt.Println("开始发送数据")
		normalData2 := NormalData{
			Trigger: trigger,
			Name:    name,
			Type:    robot_type,
		}

		// 将数据编码为 JSON 并发送
		message2, err := json.Marshal(normalData2)
		if err != nil {
			log.Printf("Failed to marshal JSON: %v", err)
			return
		}

		err = conn.WriteMessage(websocket.TextMessage, message2)
		if err != nil {
			// log.Printf("Failed to send data: %v", err)
			fmt.Println("发送数据失败", err)
			return
		}

		fmt.Println("发送数据成功")
	}()
}

func sendScissorsData(conn *websocket.Conn, trigger string, name string, robot_type string, language string) {

	go func() {

		fmt.Println("开始发送数据")
		cmd := "ready_cn"
		if language == "en" {
			cmd = "ready_en"
		}

		normalData2 := Scissors{
			Cmd:  cmd,
			Name: name,
		}

		// normalData2 := Scissors{
		// 	Cmd: "ready_cn",
		// }

		// 将数据编码为 JSON 并发送
		message2, err := json.Marshal(normalData2)
		if err != nil {
			log.Printf("Failed to marshal JSON: %v", err)
			return
		}

		err = conn.WriteMessage(websocket.TextMessage, message2)
		if err != nil {
			// log.Printf("Failed to send data: %v", err)
			fmt.Println("发送数据失败", err)
			return
		}

		fmt.Println("发送数据成功")
	}()
}

func receiveData(conn *websocket.Conn) {
	for {
		_, message, err := conn.ReadMessage()
		if err != nil {
			log.Printf("Error reading message: %v", err)
			return
		}
		var response ServerResponse
		err = json.Unmarshal(message, &response)
		if err != nil {
			log.Printf("Failed to unmarshal server response: %v", err)
			return
		}
		fmt.Println("Received response:", response)

		// log.Printf("Received: %s", message)
	}
}

func receiveScissorsData(conn *websocket.Conn, datachannel *webrtc.DataChannel) {
	for {
		_, message, err := conn.ReadMessage()
		if err != nil {
			log.Printf("Error reading message: %v", err)
			return
		}
		var response ScissorsResult
		err = json.Unmarshal(message, &response)
		if err != nil {
			log.Printf("Failed to unmarshal server response: %v", err)
			return
		}
		// if response.Result == "success" {
		fmt.Println("Received response:", response)
		// 处理接收到的剪刀石头布结果
		action_stateStruct := ActionStateStruct{
			Type:   "action_finished",
			Action: "hand_rock-paper-scissors",
		}

		pictureJson, err := json.Marshal(action_stateStruct)
		if err != nil {
			log.Println("Error marshaling to JSON:", err)
			// continue
		}
		// log.Println("send datachnnel: ", string(pictureJson))
		datachannel.SendText(string(pictureJson))
		// }

		// log.Printf("Received: %s", message)
	}
}

// func HandWater(publisher *goroslib.Publisher) {
// 	// 创建 Int8 消息并发布到 ROS 话题
// 	msg := &std_msgs.Int8{
// 		Data: 1, // 发布数值 1,可根据需要修改
// 	}

// 	// 发布消息
// 	publisher.Write(msg)

// 	fmt.Println("成功发布 pickup_water_bottle_brand 消息")
// }

func HandWater(publisher *goroslib.Publisher) {
    v := int8(rand.Intn(2) + 1) // 1 或 2
    msg := &std_msgs.Int8{Data: v}

    publisher.Write(msg)
    fmt.Println("成功发布 pickup_water_bottle_brand 消息, Data=", v)
}


type ImageResponse struct {
	Image string `json:"image"`
}

func fetchImageFromAPI(url string) ([]byte, error) {
	// 发送GET请求
	resp, err := http.Get(url)
	if err != nil {
		return nil, fmt.Errorf("请求失败: %v", err)
	}
	defer resp.Body.Close()

	// 检查HTTP状态码
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("API返回错误状态码: %d", resp.StatusCode)
	}

	// 读取响应体
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("读取响应失败: %v", err)
	}

	// 解析JSON
	var result ImageResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("解析JSON失败: %v", err)
	}

	decoded, _ := base64.StdEncoding.DecodeString(result.Image)

	return decoded, nil
}

func main() {

	fmt.Println("开始和服务器建立连接")

	rand.Seed(time.Now().UnixNano())

	// 初始化 ROS 节点
	rosNode, err := goroslib.NewNode(goroslib.NodeConf{
		Name:          "audio_publisher_node",
		MasterAddress: "192.168.26.1:11311", // ROS Master 地址
	})
	if err != nil {
		log.Fatal("创建 ROS 节点失败:", err)
	}
	defer rosNode.Close()
	fmt.Println("ROS 节点初始化成功")

	// 创建 ROS publisher 用于发布音频数据到 /audio_data 话题
	audioDataPub, err := goroslib.NewPublisher(goroslib.PublisherConf{
		Node:  rosNode,
		Topic: "/audio_data",
		Msg:   &std_msgs.Int16MultiArray{},
	})
	if err != nil {
		log.Fatal("创建音频发布者失败:", err)
	}
	defer audioDataPub.Close()
	fmt.Println("音频发布者初始化成功,发布到 /audio_data 话题")

	// 创建 ROS publisher 用于发布到 /kuavo_exhibition/pickup_water_bottle_brand 话题
	pickupWaterPub, err := goroslib.NewPublisher(goroslib.PublisherConf{
		Node:  rosNode,
		Topic: "/kuavo_exhibition/pickup_water_bottle_brand",
		Msg:   &std_msgs.Int8{},
	})
	if err != nil {
		log.Fatal("创建 pickup_water_bottle_brand 发布者失败:", err)
	}
	defer pickupWaterPub.Close()
	fmt.Println("pickup_water_bottle_brand 发布者初始化成功")

	agentUrl := "ws://127.0.0.1:8766" // 替换为实际的 WebSocket 服务地址
	// 创建带心跳的 Dialer
	dialer_robot := websocket.DefaultDialer
	dialer_robot.HandshakeTimeout = 10 * time.Second
	conn_robot, _, err := dialer_robot.Dial(agentUrl, nil)
	if err != nil {
		fmt.Println("Failed to connect to WebSocket server: %v", err)
	}

	fmt.Println("normal action服务器建立连接")

	//猜拳服务器

	scissors_uri := "ws://192.168.26.1:8760" // 替换为实际的 WebSocket 服务地址
	dialer_scissors := websocket.DefaultDialer
	dialer_scissors.HandshakeTimeout = 10 * time.Second
	conn_scissors, _, err := dialer_scissors.Dial(scissors_uri, nil)
	if err != nil {
		fmt.Println("Failed to connect to WebSocket server: %v", err)
	}

	fmt.Println("scissors服务器建立连接")

	// go func() {
	// 	// defer wg.Done()
	// 	sendData(conn)
	// }()

	// 启动接收数据的 Goroutine
	go func() {
		// defer wg.Done()
		receiveData(conn_robot)
	}()

	// action_num := map[int]string{
	// 	1:  "hand_wave",
	// 	3:  "hand_wave",
	// 	23: "hand_shake",
	// 	25: "hand_rock-paper-scissors",
	// 	26: "hand_rock-paper-scissors",
	// 	27: "hand_rock-paper-scissors",
	// }

	action_num := map[int]string{
		1:  "welcome_gesture", //打招呼
		3:  "welcome_gesture", //打招呼
		22: "hand_water",      //喝水
		23: "hand_shake",
		24: "action_robot_special_action_3", //点赞
		25: "fist",                          //石头
		26: "victory",                       //剪刀
		27: "palm",                          //布
	}
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	// 创建一个新的logger
	logger := logrus.New()
	// 设置日志格式为JSON格式（也可以设置为文本格式等）
	logger.SetFormatter(&logrus.JSONFormatter{})

	// 从环境变量中读取日志等级
	logger.SetLevel(initLogLevel())

	// var timestamp time.Time // E2E timestamp
	// startChatFlag := false
	websocketUrl := flag.String("websocketUrl", "8.211.8.184:19000", "websocket uri")
	stunUrl := flag.String("stunUrl", "stun:8.211.8.184", "stun uri")
	turnUrl := flag.String("turnUrl", "turn:8.211.8.184:3478?transport=udp", "turn uri")
	language := flag.String("language", "zh", "language zh en")
	// model := flag.String("model", "image", "video or image model")
	// robottUrl := flag.String("robotUrl", "192.168.12.1:8888", "robot control uri")
	interval := flag.Int("interval", 333, "E2E test internval")
	flag.Parse()

	u := url.URL{Scheme: "wss", Host: *websocketUrl, Path: "/ws"}
	logger.Debug("connecting to %s %s %s %d %s", u.String(), *stunUrl, *turnUrl, *interval, *language)
	dialer := *websocket.DefaultDialer
	dialer.TLSClientConfig = &tls.Config{InsecureSkipVerify: true}
	conn, _, err := dialer.Dial(u.String(), nil)
	if err != nil {
		log.Fatal("dial:", err)
	}
	defer conn.Close()

	// Create a new RTCPeerConnection
	// vp8Params, err := vpx.NewVP8Params()
	// if err != nil {
	// 	panic(err)
	// }
	// vp8Params.BitRate = 1000_000 // 1000kbps

	// opusParams, err := opuspion.NewParams()
	// if err != nil {
	// 	panic(err)
	// }
	// codecSelector := mediadevices.NewCodecSelector(
	// 	// mediadevices.WithVideoEncoders(&vp8Params),
	// 	mediadevices.WithAudioEncoders(&opusParams),
	// )

	// mediaEngine := webrtc.MediaEngine{}
	// codecSelector.Populate(&mediaEngine)
	// api := webrtc.NewAPI(webrtc.WithMediaEngine(&mediaEngine))
	peerConnection, err := webrtc.NewPeerConnection(webrtc.Configuration{
		ICEServers: []webrtc.ICEServer{
			{
				URLs: []string{*stunUrl},
			},
			{
				URLs:       []string{*turnUrl},
				Username:   "demo",
				Credential: "test",
			},
		},
	})

	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if cErr := peerConnection.Close(); cErr != nil {
			fmt.Printf("cannot close peerConnection: %v\n", cErr)
		}
	}()

	// Set the handler for Peer connection state
	// This will notify you when the peer has connected/disconnected
	peerConnection.OnConnectionStateChange(func(s webrtc.PeerConnectionState) {
		fmt.Printf("Peer Connection State has changed: %s\n", s.String())
	})

	// Set the handler for ICE connection state
	// This will notify you when the ICE has connected/disconnected
	peerConnection.OnICEConnectionStateChange(func(state webrtc.ICEConnectionState) {
		fmt.Printf("ICE Connection State has changed: %s\n", state.String())
	})

	// 获取设备的camera和microphone
	// s, err := mediadevices.GetUserMedia(mediadevices.MediaStreamConstraints{
	// 	// Video: func(c *mediadevices.MediaTrackConstraints) {
	// 	// 	c.FrameFormat = prop.FrameFormat(frame.FormatNV12)
	// 	// 	c.Width = prop.Int(1920)
	// 	// 	c.Height = prop.Int(1080)
	// 	// 	c.FrameRate = prop.Float(30)
	// 	// },
	// 	Audio: func(c *mediadevices.MediaTrackConstraints) {
	// 		c.ChannelCount = prop.Int(1)
	// 		c.SampleRate = prop.Int(48000)

	// 	},
	// 	Codec: codecSelector,
	// })
	// if err != nil {
	// 	panic(err)
	// }

	// for _, track := range s.GetTracks() {
	// 	track.OnEnded(func(err error) {
	// 		fmt.Printf("Track (ID: %s) ended with error: %v\n",
	// 			track.ID(), err)
	// 	})

	// 	log.Println(track.ID(), track.Kind())
	// 	if track.Kind().String() == "audio" {

	// 		_, err = peerConnection.AddTrack(track)
	// 		if err != nil {
	// 			panic(err)
	// 		}
	// 	}

	// 	if track.Kind().String() == "video" {
	// 		_, err = peerConnection.AddTrack(track)
	// 		if err != nil {
	// 			panic(err)
	// 		}
	// 	}

	// }

	// 创建音频轨道
	audioTrack, err := webrtc.NewTrackLocalStaticSample(webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeOpus}, "pion_audio", "pion_audio")
	if err != nil {
		log.Fatal(err)
	}
	_, err = peerConnection.AddTrack(audioTrack)
	if err != nil {
		log.Fatal(err)
	}

	// 创建datachannel
	datachannel, err := peerConnection.CreateDataChannel("data", nil)
	if err != nil {
		log.Fatal(err)
	}

	// 猜拳回应
	go func() {
		// defer wg.Done()
		receiveScissorsData(conn_scissors, datachannel)
	}()

	ticker := time.NewTicker(time.Duration(*interval) * time.Millisecond)
	defer ticker.Stop()
	datachannel.OnOpen(func() {
		log.Println("datachannel open")

		//时钟同步-------------------------
		go func() {
			clockIndex := 0
			for {
				if clockIndex >= clockNum {
					break
				}

				clockData := ClockData{
					Mark: "sync",
					Type: "time_sync_request",
					T1:   time.Now().UnixMilli(),
				}

				clockJson, err := json.Marshal(clockData)
				if err != nil {
					log.Println("Error marshaling to JSON:", err)
					continue
				}
				datachannel.SendText(string(clockJson))
				fmt.Println("send clock data:", string(clockJson))
				clockIndex++
			}

		}()
		//------------------------------------

		// if model == nil || *model == "video" {
		// 	return
		// }

		// if model == nil {
		// 	return
		// }

		// webcam, _ := gocv.OpenVideoCapture(4)
		// defer webcam.Close()
		// webcam.Set(gocv.VideoCaptureFrameWidth, 1920)
		// webcam.Set(gocv.VideoCaptureFrameHeight, 1080)
		// webcam.Set(gocv.VideoCaptureFPS, 5)
		// img := gocv.NewMatWithSize(1920, 1080, gocv.MatTypeCV8UC3)

		// img := gocv.NewMat()
		apiURL := "http://192.168.26.1:5000/get_image"
		// defer img.Close()

		go func() {
			for {
				<-ticker.C

				// if ok := webcam.Read(&img); !ok {
				// 	fmt.Printf("Camera Device closed: \n")
				// }
				// if img.Empty() {
				// 	continue
				// }

				// buf, _ := gocv.IMEncode(".jpg", img)
				// imgData := buf.GetBytes()

				//从topic中获取图片数据
				imgData, _ := fetchImageFromAPI(apiURL)

				// send split picture data
				count := len(imgData)
				fmt.Println("图片数据长度:", count)
				imageSendTime := time.Now().UnixMilli()
				// log.Println("start multimodel chat picture send, buffer len:", count, img.Cols(), img.Rows())
				for i := 0; i < count; i += 10240 {

					end_index := i + 10240
					if end_index >= count {
						end_index = count
					}

					// log.Println("send picture!! 11", count, i, end_index)
					imageBase64 := base64.StdEncoding.EncodeToString(imgData[i:end_index])
					pictureStruct := PictureStruct{
						Content:     imageBase64,
						Id:          1,
						Type:        "phone-vlm",
						Sendtime:    imageSendTime,
						Imageindex:  imageNum,
						Boundingbox: [4]int{0, 1, 2, 3},
					}

					pictureJson, err := json.Marshal(pictureStruct)
					if err != nil {
						log.Println("Error marshaling to JSON:", err)
						continue
					}
					// log.Println("send datachnnel: ", string(pictureJson))
					datachannel.SendText(string(pictureJson))
				}

				// send end flag
				endStruct := PictureStruct{
					Content:     "结束",
					Id:          1,
					Type:        "vlm_finished",
					Sendtime:    imageSendTime,
					Imageindex:  imageNum,
					Boundingbox: [4]int{0, 1, 2, 3},
				}

				endJson, err := json.Marshal(endStruct)
				if err != nil {
					log.Println("Error marshaling to JSON:", err)
					continue
				}
				// log.Println("send datachnnel: ", string(endJson))
				datachannel.SendText(string(endJson))
				imageNum = imageNum + 1

				// buf.Close()
			}
		}()

	})

	// create robot arm control socket , send control mode
	// Resolve the string address to a UDP address
	// udpAddr, err := net.ResolveUDPAddr("udp", *robottUrl)
	// if err != nil {
	// 	fmt.Println(err)
	// }

	// Dial to the address with UDP
	// control_conn, err := net.DialUDP("udp", nil, udpAddr)
	// if err != nil {
	// 	fmt.Println(err)
	// }

	datachannel.OnMessage(func(msg webrtc.DataChannelMessage) {
		// log.Println("Message from DataChannel:") // msg.Data

		//时钟同步----------------------------------------

		jsonBytes := msg.Data
		var data map[string]interface{}
		if err := json.Unmarshal(jsonBytes, &data); err != nil {
			fmt.Println("JSON 解析失败:", err)
			return
		}

		msgType := data["type"].(string)
		fmt.Println("msgType:", msgType)
		if msgType == "time_sync_response" { //时钟同步响应
			var resdata TimeSyncResponse
			if err := json.Unmarshal(msg.Data, &resdata); err != nil {
				fmt.Println(err)
			}

			t1 := resdata.T1
			t2 := resdata.T2
			t3 := resdata.T3
			t4 := time.Now().UnixMilli()
			// 计算时延
			offset = offset + ((t2-t1)+(t3-t4))/2
			resClockNum = resClockNum + 1
			if resClockNum == 20 { //时钟同步结束,返回最终的offset给服务端
				offset = offset / 20
				clockResultData := ClockResultData{
					Mark:         "result",
					Type:         "time_sync_result",
					ClockIOffset: offset,
				}

				clockJson, err := json.Marshal(clockResultData)
				if err != nil {
					log.Println("Error marshaling to JSON:", err)

				}
				datachannel.SendText(string(clockJson))
			}

			return
		} else if msgType == "image_net_index" {
			imageIndex := int(data["imageindex"].(float64))
			// fmt.Println("imageIndex:", imageIndex)
			imageLen := data["imagelen"].(float64)
			receivedDataLen := data["secondspeed"].(float64)
			imageRtt := int64(data["imagertt"].(float64))
			uploadDelay := math.Abs(data["uploaddelay"].(float64)) + 15
			currentTime := time.Now().UnixMilli()
			fmt.Println("imageIndex:", imageIndex)
			fmt.Println("imageLen:", imageLen)
			fmt.Println("receivedDataLen:", receivedDataLen)
			fmt.Println("imageRtt:", imageRtt)
			fmt.Println("uploadDelay:", uploadDelay)

			numData := 1.3

			//向sla平台发送图像网络指标数据
			multiIndex := MultiIndex{
				TaskID:       "d1b3eca3549caace2e0073ad1261232e74a36c38",
				Time:         time.Now().UnixNano() / 1e6,
				Timestamp:    time.Now().UnixNano() / 1e6,
				SecondSpeed:  receivedDataLen,
				TtsTime:      0,
				VlmTime:      0,
				ImageRtt:     currentTime - imageRtt,
				ImageLen:     int(imageLen),
				FrameSpeed:   float64(imageLen) * numData / 1024 / 1024 * 8 / float64(uploadDelay) * 1000,
				UploadTime:   uploadDelay,
				DownloadTime: 0,
			}
			postJsonData(multiIndex)

		}
		//---------------------------------------------

		var dataChannelStruct DataChannelStruct
		err = json.Unmarshal([]byte(msg.Data), &dataChannelStruct)
		if err != nil {
			log.Println("Error Unmarshaling JSON:", err)
		}

		if dataChannelStruct.Type == "robot" {
			fmt.Println("get robot data")
			mode, err := strconv.Atoi(dataChannelStruct.Data)
			if err != nil {
				log.Println("Error mode msg:", err)
			}
			action_name := action_num[mode]

			if action_name == "fist" || action_name == "victory" || action_name == "palm" { //执行猜拳动作
				sendScissorsData(conn_scissors, "action", action_name, "execute", *language)

			} else if action_name == "hand_water" { //执行喝水动作
				time.Sleep(5 * time.Second) // 等待2秒，等待机器人准备好
				HandWater(pickupWaterPub)
			} 
			else {

				//执行其他动作
				sendData(conn_robot, "action", action_name, "execute")
				fmt.Println("task done")
			}
			// Send a message to the server

		}
	})

	if _, err = peerConnection.AddTransceiverFromKind(webrtc.RTPCodecTypeAudio); err != nil {
		// } else if _, err = peerConnection.AddTransceiverFromKind(webrtc.RTPCodecTypeVideo); err != nil {
		log.Printf("can't add transceiver %s", err)
	}

	var channel int = 1
	var sampleRate int = 48000
	var frameSizeMs int = 20 // if you don't know, go with 60 ms.
	frameSize := channel * frameSizeMs * sampleRate / 1000

	// 不再使用 PortAudio 直接播放,而是通过 ROS 话题发布
	// portaudio.Initialize()
	// defer portaudio.Terminate()
	out := make([]int16, frameSize)
	// 移除 PortAudio 播放流的创建

	peerConnection.OnTrack(func(tr *webrtc.TrackRemote, r *webrtc.RTPReceiver) {
		if tr.Kind() == webrtc.RTPCodecTypeAudio {
			log.Println("Received audio track")

			dec, err := opushraban.NewDecoder(sampleRate, channel)
			if err != nil {
				log.Println("create opus decoder failed")
			}

			packetCounter := 0
			for {
				rtpPacket, _, err := tr.ReadRTP()
				if err != nil {
					log.Println("Error reading RTP packet:", err)
				}

				n, err := dec.Decode(rtpPacket.Payload, out)
				if err != nil {
					log.Println("Error decode opus packet:", err, n)
					continue
				}

				// 检查解码出的采样数
				if n <= 0 {
					log.Printf("Warning: decoded %d samples, skipping\n", n)
					continue
				}

				// 将解码后的音频数据发布到 ROS 话题
				// 创建数据副本,避免缓冲区重用导致的数据覆盖问题
				audioData := make([]int16, n)
				copy(audioData, out[:n])

				// 创建消息并添加采样率信息到 layout
				audioMsg := &std_msgs.Int16MultiArray{
					Layout: std_msgs.MultiArrayLayout{
						Dim: []std_msgs.MultiArrayDimension{
							{
								Label:  "sample_rate",
								Size:   uint32(sampleRate), // 48000 Hz
								Stride: 1,
							},
						},
						DataOffset: 0,
					},
					Data: audioData,
				}
				audioDataPub.Write(audioMsg)

				// 调试: 每隔100个包打印一次信息
				packetCounter++
				if packetCounter%100 == 0 {
					log.Printf("Audio: decoded %d samples, RTP payload size: %d\n", n, len(rtpPacket.Payload))
				}

				// 原来的播放代码已移除: play_stream.Write()
				// log.Println("Received RTP packet:", rtpPacket.Timestamp, len(rtpPacket.Payload), tr.Codec())
			}
		}
	})

	peerConnection.OnICECandidate(func(candidate *webrtc.ICECandidate) {
		if candidate == nil {
			return
		}
		candidateJson, _ := json.Marshal(candidate.ToJSON())

		candidatesdpStruct := OfferSDPStruct{
			Event:     "candidate",
			Mode:      "multimodal",
			Data:      string(candidateJson),
			VadNumber: "6",
			Language:  *language,
		}

		candidateJson, err := json.Marshal(candidatesdpStruct)
		if err != nil {
			log.Println("Error marshaling to JSON:", err)
			return
		}
		err = conn.WriteMessage(websocket.TextMessage, candidateJson)
		if err != nil {
			log.Println("Error sending ICE candidateL", err)
		}
		// log.Println("candidate: ", candidateJson)
	})

	err = switchSDPMessage(peerConnection, conn, *language)
	if err != nil {
		log.Println("Error switch SDP")
	}

	// // Since track can represent audio as well, we need to cast it to
	// // *mediadevices.VideoTrack to get video specific functionalities
	// track := s.GetVideoTracks()[0]
	// videoTrack := track.(*mediadevices.VideoTrack)
	// defer videoTrack.Close()

	// // Create a new video reader to get the decoded frames. Release is used
	// // to return the buffer to hold frame back to the source so that the buffer
	// // can be reused for the next frames.
	// videoReader := videoTrack.NewReader(false)
	// frame, release, _ := videoReader.Read()
	// defer release()

	// // Since frame is the standard image.Image, it's compatible with Go standard
	// // library. For example, capturing the first frame and store it as a jpeg image.
	// output, _ := os.Create("demo.jpg")
	// jpeg.Encode(output, frame, nil)

	// 创建opus编码器
	application := opushraban.AppVoIP
	encoder, err := opushraban.NewEncoder(48000, 1, application)
	if err != nil {
		log.Println("Error creating Opus encoder", err)
	}

	portaudio.Initialize()
	defer portaudio.Terminate()
	in := make([]float32, 960)
	record_stream, _ := portaudio.OpenDefaultStream(channel, 0, float64(sampleRate), len(in), in)
	defer record_stream.Close()

	record_stream.Start()
	for {
		record_stream.Read()

		opusData := make([]byte, 512)
		n, err := encoder.EncodeFloat32(in, opusData)
		if err != nil {
			log.Println("Error encoding Opus prompt data", err)
		}
		opusData = opusData[:n]

		audioTrack.WriteSample(media.Sample{Data: opusData, Duration: time.Second / 50})

	}
	record_stream.Stop()

	select {} // 阻塞

}
