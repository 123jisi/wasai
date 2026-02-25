from flask import Flask, request, jsonify

app = Flask(__name__)

# 用于保存所有客户端的速率
all_speeds = {"fast":"0","slow":"0","faststep":"0","slowstep":"0"}

@app.route('/set_speed', methods=['POST'])
def set_speed():
    data = request.get_json()
    name = data.get("name", "0")
    newname = f"{name}step"
    all_speeds[name] = data.get("speed", "0")
    all_speeds[newname] = data.get("step", "0")
    print("收到参数:", data)
    return jsonify({"status": "ok", "received": data})

@app.route('/get_speed', methods=['GET'])
def get_speed():
    if all_speeds:
        return jsonify(all_speeds)
    else:
        return jsonify({"status": "no data"}), 404

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7000)