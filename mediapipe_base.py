import os
import sys

_m_dir = os.path.dirname(os.path.abspath(__file__))
if _m_dir not in sys.path:
    sys.path.insert(0, _m_dir)
from opencv_compat import ensure_cv2

cv2 = ensure_cv2()
import mediapipe as mp
import time
import numpy as np

class MediapipeMesh:
    """
    人脸网格检测器类，封装MediaPipe的人脸网格检测功能
    
    参数:
        static_image_mode (bool): True用于静态图片，False用于视频流
        max_num_faces (int): 最大检测人脸数量
        min_detection_confidence (float): 检测置信度阈值
        min_tracking_confidence (float): 跟踪置信度阈值
        draw_landmarks (bool): 是否绘制人脸关键点
        draw_contours (bool): 是否绘制人脸轮廓
        draw_irises (bool): 是否绘制瞳孔区域
        show_fps (bool): 是否显示FPS
        refine_landmarks (bool): 是否启用精细关键点（虹膜等 478 点）。默认 False 以兼容部分环境下 graph 解析问题，仅 468 点即可时建议 False。
    """
    
    def __init__(self, 
                 static_image_mode=False,
                 max_num_faces=5,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5,
                 draw_landmarks=True,
                 draw_contours=True,
                 draw_irises=True,
                 show_fps=True,
                 refine_landmarks=True):
        # refine_landmarks=False 使用更简单的 graph，避免部分环境下 "Failed to parse CalculatorGraph"；
        # 仅需 468 点时可设为 False，需要虹膜等 478 点时设为 True。
        self.mp_face_mesh = mp.solutions.face_mesh
        self.model = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            refine_landmarks=refine_landmarks,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # 初始化绘图工具
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # 配置选项
        self.draw_landmarks = draw_landmarks
        self.draw_contours = draw_contours
        self.draw_irises = draw_irises
        self.show_fps = show_fps
        
        # 性能跟踪
        self.frame_count = 0
        self.start_time = time.time()
    
    def process_frame(self, frame):
        """
        处理单帧图像，检测人脸并绘制关键点
        
        参数:
            frame: 输入图像帧 (BGR格式)
        
        返回:
            processed_frame: 处理后的图像帧
            results: MediaPipe检测结果
        """
        # 记录处理开始时间
        start_time = time.time()
        
        # 转换图像格式
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 进行人脸检测
        results = self.model.process(img_rgb)
        
        # 绘制检测结果
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 绘制人脸网格
                if self.draw_landmarks:
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                
                # 绘制人脸轮廓
                if self.draw_contours:
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
                    )
                
                # 绘制瞳孔区域
                if self.draw_irises:
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_IRISES,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                    )
        else:
            # 未检测到人脸
            frame = cv2.putText(frame, 'NO FACE DETECTED', (25, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.25, (218, 112, 214), 2)
        
        # 计算并显示FPS
        if self.show_fps:
            end_time = time.time()
            fps = 1 / (end_time - start_time) if (end_time - start_time) > 0 else 30
            frame = cv2.putText(frame, f'FPS: {int(fps)}', (25, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 2)
        
        return frame, results
    
    def process_video(self, source=0, window_name='Face Mesh Detection'):
        """
        处理视频流（摄像头或视频文件）
        
        参数:
            source: 视频源（摄像头索引或视频文件路径）
            window_name: 显示窗口名称
        
        说明:
            cv2.imshow 需要 OpenCV HighGUI（应安装 opencv-python，而非 opencv-python-headless）；
            Linux 需图形环境与 DISPLAY。排查与摄像头用法见 tests/test_xiantiao.py 顶部注释及 --check-gui。
        """
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"无法打开视频源: {source}")
            return
        
        while cap.isOpened():
            success, frame = cap.read()
            
            if not success:
                print("无法读取视频帧")
                break
            
            # 处理当前帧
            processed_frame, _ = self.process_frame(frame)
            
            # 显示处理后的帧
            cv2.imshow(window_name, processed_frame)
            
            # 按'q'键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
    
    def process_image(self, image_path, output_path=None):
        """
        处理静态图片
        
        参数:
            image_path: 输入图片路径
            output_path: 输出图片路径（可选）
        
        返回:
            processed_image: 处理后的图片
            results: 检测结果
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图片: {image_path}")
            return None, None
        
        processed_image, results = self.process_frame(image)
        
        if output_path:
            cv2.imwrite(output_path, processed_image)
            print(f"处理后的图片已保存至: {output_path}")
        
        return processed_image, results

if __name__ == "__main__":
    # 创建人脸网格检测器实例
    detector = MediapipeMesh(
        static_image_mode=False,  # 视频流模式
        max_num_faces=2,          # 最多检测2张人脸
        draw_landmarks=True,      # 绘制人脸网格
        draw_contours=False,       # 绘制人脸轮廓
        draw_irises=False,         # 绘制瞳孔区域
        show_fps=False             # 显示FPS
    )
    
    print("选择测试模式:")
    print("1. 摄像头实时检测")
    print("2. 处理静态图片")
    print("3. 处理视频文件")
    
    choice = input("请输入选项 (1/2/3): ")
    if choice == "1":
        # 测试摄像头实时检测
        print("启动摄像头实时检测...")
        print("按 'q' 键退出")
        detector.process_video(source=0, window_name='Face Mesh Detection')
    
    elif choice == "2":
        # 测试静态图片处理
        image_path = input("请输入图片路径: ")
        output_path = input("请输入输出图片路径 (可选): ")
        if not output_path:
            output_path = None
        
        processed_image, results = detector.process_image(image_path, output_path)
        
        if processed_image is not None:
            # 显示处理后的图片
            cv2.imshow('Processed Image', processed_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # 打印检测结果
            if results and results.multi_face_landmarks:
                print(f"检测到 {len(results.multi_face_landmarks)} 张人脸")
            else:
                print("未检测到人脸")
    
    elif choice == "3":
        # 测试视频文件处理
        video_path = input("请输入视频文件路径: ")
        print("处理视频文件...")
        print("按 'q' 键退出")
        detector.process_video(source=video_path, window_name='Video Processing')
    
    else:
        print("无效选项")