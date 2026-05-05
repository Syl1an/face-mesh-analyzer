#!/usr/bin/env python3
"""
眉尾/眉峰 与 眼角/瞳孔外侧、鼻翼 三点共线分析器
新增：眉头-鼻梁侧面垂直度分析
可配置各类索引，并在图像上绘制连线。
"""

import numpy as np
import cv2

# ----- 默认关键点索引 -----
# 眉尾（外侧末端）
LEFT_BROW_TAIL = 70        # 左眉尾最外侧（可调整为 55）
RIGHT_BROW_TAIL = 300      # 右眉尾最外侧（可调整为 285）

# 眉尾分析用的眼角、鼻翼
LEFT_EYE_OUTER = 130        # 左外眼角
LEFT_NOSE_ALAR = 49        # 左鼻翼
RIGHT_EYE_OUTER = 359      # 右外眼角
RIGHT_NOSE_ALAR = 279      # 右鼻翼

# 眉峰（拱形最高点）
LEFT_BROW_PEAK = 63        # 左眉峰
RIGHT_BROW_PEAK = 293      # 右眉峰

# 瞳孔外侧（虹膜外缘点，需 refine_landmarks=True）
LEFT_IRIS_OUTER = 471      # 左眼虹膜左侧点（太阳穴侧）
RIGHT_IRIS_OUTER = 474     # 右眼虹膜右侧点（太阳穴侧）

# 眉峰分析用的鼻翼（与眉尾相同）
LEFT_NOSE_PEAK = 49
RIGHT_NOSE_PEAK = 279

# ---------- 垂直度分析用索引 ----------
LEFT_BROW_INNER = 55         # 左眉头内侧
RIGHT_BROW_INNER = 285       # 右眉头内侧
LEFT_NOSE_BRIDGE_SIDE = 198    # 左鼻梁侧（默认值，可根据实际效果调整）
RIGHT_NOSE_BRIDGE_SIDE = 420   # 右鼻梁侧（默认值，可根据实际效果调整）


class EyebrowCollinearityAnalyzer:
    """
    参数:
        angle_threshold (float): 夹角阈值（度），默认5.0
        left_tail_idx, right_tail_idx: 眉尾索引
        left_peak_idx, right_peak_idx: 眉峰索引
        left_brow_inner, right_brow_inner: 眉头内侧索引
        left_nose_bridge_side, right_nose_bridge_side: 鼻梁侧索引
    """
    def __init__(self, angle_threshold=5.0,
                 left_tail_idx=LEFT_BROW_TAIL, right_tail_idx=RIGHT_BROW_TAIL,
                 left_peak_idx=LEFT_BROW_PEAK, right_peak_idx=RIGHT_BROW_PEAK,
                 left_brow_inner=LEFT_BROW_INNER, right_brow_inner=RIGHT_BROW_INNER,
                 left_nose_bridge_side=LEFT_NOSE_BRIDGE_SIDE, right_nose_bridge_side=RIGHT_NOSE_BRIDGE_SIDE):
        self.angle_threshold = angle_threshold
        self.left_tail_idx = left_tail_idx
        self.right_tail_idx = right_tail_idx
        self.left_peak_idx = left_peak_idx
        self.right_peak_idx = right_peak_idx
        self.left_brow_inner = left_brow_inner
        self.right_brow_inner = right_brow_inner
        self.left_nose_bridge_side = left_nose_bridge_side
        self.right_nose_bridge_side = right_nose_bridge_side

    # ---------- 通用几何计算 ----------
    @staticmethod
    def _calc_angle(p1, p2, p3):
        """向量 (p1->p2) 与 (p1->p3) 的夹角（度）"""
        v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        v2 = np.array([p3[0] - p1[0], p3[1] - p1[1]])
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(abs(cos_angle))
        return np.degrees(angle_rad)

    @staticmethod
    def _check_collinear(p1, p2, p3, threshold):
        """返回 (夹角, 是否共线)"""
        if None in (p1, p2, p3):
            return None
        angle = EyebrowCollinearityAnalyzer._calc_angle(p1, p2, p3)
        return angle, angle < threshold

    @staticmethod
    def _calc_vertical_angle(pt_a, pt_b):
        """计算两点连线与竖直方向的夹角（度）"""
        if None in (pt_a, pt_b):
            return None
        v = np.array([pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]], dtype=np.float64)
        norm = np.linalg.norm(v)
        if norm < 1e-8:
            return 0.0
        vertical = np.array([0.0, 1.0])   # 竖直向量（y轴向下）
        cos_val = np.abs(np.dot(v, vertical)) / norm
        cos_val = np.clip(cos_val, 0.0, 1.0)
        angle_rad = np.arccos(cos_val)
        return np.degrees(angle_rad)

    # ---------- 眉尾-眼角-鼻翼分析 ----------
    def analyze_tail_face(self, landmarks_dict):
        """分析眉尾三点共线（原有功能）"""
        left = self._check_collinear(
            landmarks_dict.get(self.left_tail_idx),
            landmarks_dict.get(LEFT_EYE_OUTER),
            landmarks_dict.get(LEFT_NOSE_ALAR),
            self.angle_threshold
        )
        right = self._check_collinear(
            landmarks_dict.get(self.right_tail_idx),
            landmarks_dict.get(RIGHT_EYE_OUTER),
            landmarks_dict.get(RIGHT_NOSE_ALAR),
            self.angle_threshold
        )
        return {
            'left_angle': left[0] if left else None, 'left_ok': left[1] if left else None,
            'right_angle': right[0] if right else None, 'right_ok': right[1] if right else None
        }

    def analyze_tail_from_results(self, results):
        """从 MediaPipe 结果中分析眉尾共线"""
        tail_list = []
        if not results or not results.multi_face_landmarks:
            return tail_list, 0
        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            points = {i: (lm.x, lm.y) for i, lm in enumerate(face_landmarks.landmark)}
            analysis = self.analyze_tail_face(points)
            analysis['face_id'] = idx + 1
            tail_list.append(analysis)
        return tail_list, len(tail_list)

    def print_tail_report(self, tail_list):
        """输出眉尾共线报告"""
        if not tail_list:
            print("无眉尾分析数据")
            return
        for face in tail_list:
            print(f"\n--- 人脸 {face['face_id']} 眉尾 ---")
            for side, angle_key, ok_key, label in [
                ('左', 'left_angle', 'left_ok', '左眉尾-左眼角-左鼻翼'),
                ('右', 'right_angle', 'right_ok', '右眉尾-右眼角-右鼻翼')
            ]:
                if face[angle_key] is not None:
                    status = "✅ 位置良好" if face[ok_key] else "⚠️  偏移，建议调整"
                    print(f"{label} 夹角: {face[angle_key]:.1f}° → {status}")
                else:
                    print(f"{label} 关键点缺失，无法分析")

    # ---------- 眉峰-瞳孔外侧-鼻翼分析 ----------
    def analyze_peak_face(self, landmarks_dict):
        """分析眉峰三点共线：眉峰、瞳孔外侧（虹膜外缘）、鼻翼"""
        left = self._check_collinear(
            landmarks_dict.get(self.left_peak_idx),
            landmarks_dict.get(LEFT_IRIS_OUTER),
            landmarks_dict.get(LEFT_NOSE_PEAK),
            self.angle_threshold
        )
        right = self._check_collinear(
            landmarks_dict.get(self.right_peak_idx),
            landmarks_dict.get(RIGHT_IRIS_OUTER),
            landmarks_dict.get(RIGHT_NOSE_PEAK),
            self.angle_threshold
        )
        return {
            'left_angle': left[0] if left else None, 'left_ok': left[1] if left else None,
            'right_angle': right[0] if right else None, 'right_ok': right[1] if right else None
        }

    def analyze_peak_from_results(self, results):
        """从 MediaPipe 结果中分析眉峰共线"""
        peak_list = []
        if not results or not results.multi_face_landmarks:
            return peak_list, 0
        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            if len(face_landmarks.landmark) <= 468:
                print("警告：未检测到虹膜点，眉峰分析需要 refine_landmarks=True，请启用该选项。")
                return [], 0
            points = {i: (lm.x, lm.y) for i, lm in enumerate(face_landmarks.landmark)}
            analysis = self.analyze_peak_face(points)
            analysis['face_id'] = idx + 1
            peak_list.append(analysis)
        return peak_list, len(peak_list)

    def print_peak_report(self, peak_list):
        """输出眉峰共线报告"""
        if not peak_list:
            print("无眉峰分析数据")
            return
        for face in peak_list:
            print(f"\n--- 人脸 {face['face_id']} 眉峰 ---")
            for side, angle_key, ok_key, label in [
                ('左', 'left_angle', 'left_ok', '左眉峰-左瞳孔外侧-左鼻翼'),
                ('右', 'right_angle', 'right_ok', '右眉峰-右瞳孔外侧-右鼻翼')
            ]:
                if face[angle_key] is not None:
                    status = "✅ 位置良好" if face[ok_key] else "⚠️  偏移，建议调整"
                    print(f"{label} 夹角: {face[angle_key]:.1f}° → {status}")
                else:
                    print(f"{label} 关键点缺失，无法分析")

    # ---------- 眉头-鼻梁垂直度分析（新增） ----------
    def analyze_vertical_face(self, landmarks_dict):
        """分析眉头内侧与鼻梁侧点连线的垂直度"""
        left_angle = self._calc_vertical_angle(
            landmarks_dict.get(self.left_brow_inner),
            landmarks_dict.get(self.left_nose_bridge_side)
        )
        right_angle = self._calc_vertical_angle(
            landmarks_dict.get(self.right_brow_inner),
            landmarks_dict.get(self.right_nose_bridge_side)
        )
        return {
            'left_angle': left_angle,
            'left_ok': left_angle is not None and left_angle < self.angle_threshold,
            'right_angle': right_angle,
            'right_ok': right_angle is not None and right_angle < self.angle_threshold,
        }

    def analyze_vertical_from_results(self, results):
        """从 MediaPipe 结果中分析眉头-鼻梁垂直度"""
        vertical_list = []
        if not results or not results.multi_face_landmarks:
            return vertical_list, 0
        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            points = {i: (lm.x, lm.y) for i, lm in enumerate(face_landmarks.landmark)}
            analysis = self.analyze_vertical_face(points)
            analysis['face_id'] = idx + 1
            vertical_list.append(analysis)
        return vertical_list, len(vertical_list)

    def print_vertical_report(self, vertical_list):
        """输出垂直度报告"""
        if not vertical_list:
            print("无眉头-鼻梁垂直度分析数据")
            return
        for face in vertical_list:
            print(f"\n--- 人脸 {face['face_id']} 眉头-鼻梁垂直度 ---")
            for side, angle_key, ok_key, label in [
                ('左', 'left_angle', 'left_ok', '左眉头-左鼻梁侧'),
                ('右', 'right_angle', 'right_ok', '右眉头-右鼻梁侧')
            ]:
                if face[angle_key] is not None:
                    status = "✅ 垂直良好" if face[ok_key] else "⚠️  偏移，建议调整"
                    print(f"{label} 夹角: {face[angle_key]:.1f}° → {status}")
                else:
                    print(f"{label} 关键点缺失，无法分析")
            print("（提示：鼻梁侧点默认使用索引 左6/右4，可根据实际效果调整）")

    # ---------- 绘图 ----------
    def draw_tail_lines(self, image, results, color=(0, 0, 255), thickness=2):
        """绘制眉尾-眼角-鼻翼连线（红色）"""
        if results is None or not results.multi_face_landmarks:
            return image
        h, w = image.shape[:2]
        for face_landmarks in results.multi_face_landmarks:
            points = {}
            for i, lm in enumerate(face_landmarks.landmark):
                points[i] = (int(lm.x * w), int(lm.y * h))
            if all(k in points for k in (self.left_tail_idx, LEFT_EYE_OUTER, LEFT_NOSE_ALAR)):
                pts = np.array([
                    points[self.left_tail_idx],
                    points[LEFT_EYE_OUTER],
                    points[LEFT_NOSE_ALAR]
                ], np.int32)
                cv2.polylines(image, [pts], isClosed=False, color=color, thickness=thickness)
            if all(k in points for k in (self.right_tail_idx, RIGHT_EYE_OUTER, RIGHT_NOSE_ALAR)):
                pts = np.array([
                    points[self.right_tail_idx],
                    points[RIGHT_EYE_OUTER],
                    points[RIGHT_NOSE_ALAR]
                ], np.int32)
                cv2.polylines(image, [pts], isClosed=False, color=color, thickness=thickness)
        return image

    def draw_peak_lines(self, image, results, color=(255, 0, 0), thickness=2):
        """绘制眉峰-瞳孔外侧-鼻翼连线（蓝色）"""
        if results is None or not results.multi_face_landmarks:
            return image
        h, w = image.shape[:2]
        for face_landmarks in results.multi_face_landmarks:
            points = {}
            for i, lm in enumerate(face_landmarks.landmark):
                points[i] = (int(lm.x * w), int(lm.y * h))
            if all(k in points for k in (self.left_peak_idx, LEFT_IRIS_OUTER, LEFT_NOSE_PEAK)):
                pts = np.array([
                    points[self.left_peak_idx],
                    points[LEFT_IRIS_OUTER],
                    points[LEFT_NOSE_PEAK]
                ], np.int32)
                cv2.polylines(image, [pts], isClosed=False, color=color, thickness=thickness)
            if all(k in points for k in (self.right_peak_idx, RIGHT_IRIS_OUTER, RIGHT_NOSE_PEAK)):
                pts = np.array([
                    points[self.right_peak_idx],
                    points[RIGHT_IRIS_OUTER],
                    points[RIGHT_NOSE_PEAK]
                ], np.int32)
                cv2.polylines(image, [pts], isClosed=False, color=color, thickness=thickness)
        return image

    def draw_vertical_lines(self, image, results, color=(0, 255, 0), thickness=2):
        """绘制眉头到鼻梁侧点的连线（默认绿色）"""
        if results is None or not results.multi_face_landmarks:
            return image
        h, w = image.shape[:2]
        for face_landmarks in results.multi_face_landmarks:
            points = {}
            for i, lm in enumerate(face_landmarks.landmark):
                points[i] = (int(lm.x * w), int(lm.y * h))
            # 左侧
            if self.left_brow_inner in points and self.left_nose_bridge_side in points:
                cv2.line(image, points[self.left_brow_inner], points[self.left_nose_bridge_side],
                         color, thickness)
            # 右侧
            if self.right_brow_inner in points and self.right_nose_bridge_side in points:
                cv2.line(image, points[self.right_brow_inner], points[self.right_nose_bridge_side],
                         color, thickness)
        return image


if __name__ == "__main__":
    print("EyebrowCollinearityAnalyzer 模块，请在 test.py 中调用。")