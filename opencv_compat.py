"""
统一导入 OpenCV Python 绑定，并在损坏安装时给出可操作的报错。

常见原因：opencv-python / opencv-python-headless / opencv-contrib-python 混装、
只残留 site-packages/cv2 子目录而无 cv2.*.so，导致 import cv2 得到空命名空间、无 VideoCapture。
"""


def ensure_cv2():
    import cv2

    if hasattr(cv2, "VideoCapture"):
        return cv2

    loc = getattr(cv2, "__file__", None)
    if loc is None and hasattr(cv2, "__path__"):
        loc = list(cv2.__path__)
    raise ImportError(
        "OpenCV (cv2) 不完整：当前模块没有 VideoCapture，无法读摄像头/视频。\n"
        "这通常不是「版本号写错」，而是包损坏或 opencv-python 与 headless 冲突。\n"
        "请在本机 conda/venv 中执行（MediaPipe+scipy+langchain 建议 numpy<2 + contrib）：\n"
        "  pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
        "  pip install 'numpy>=1.21.6,<2' 'opencv-contrib-python==4.9.0.80'\n"
        "  # 勿装 opencv-contrib-python 4.13+ 的默认升级链，其会拉 numpy>=2 与上述栈冲突。\n"
        "  # 完整说明见 backend/tests/constraints-vision.txt\n"
        "或仅需基础包：pip install 'opencv-python>=4.5,<5'（与 contrib/headless 仍只能择一）。\n"
        f"当前 cv2 位置: {loc!r}"
    )
