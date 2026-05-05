眉毛形态检测
python eyebrow_detector.py input_picture.jpg output_picture.jpg --line-threshold 5.0

卡粉检查（还没调整好）
python powder_crease_detector.py input_picture.jpg output_picture.jpg --show

依赖安装
python==3.9.25
pip install "numpy>=1.21.6,<2" opencv-python mediapipe
