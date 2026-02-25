export LD_LIBRARY_PATH=/home/leju_kuavo/anaconda3/envs/python39/lib:$LD_LIBRARY_PATH
gunicorn -w 1 -b 0.0.0.0:5000 MovenetMPOpenvino_shanghai:app &
gunicorn -w 1 -b 0.0.0.0:6000 MovenetMPOpenvino_shanghai:app &
gunicorn -w 1 -b 0.0.0.0:7000 SpeedServer:app
#python MovenetMPOpenvino_shanghai.py
