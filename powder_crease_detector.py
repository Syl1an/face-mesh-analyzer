#!/usr/bin/env python3
"""
卡粉检测 v2：修复纹理增强模块，增加抗噪和自适应调节，可调试中间图像。
原理：
  1. 从 MediaPipe Face Mesh 提取皮肤掩膜
  2. 使用正确的同态滤波 + DoG 突出细纹/粉底堆积
  3. 基于局部标准差和亮度异常生成异常热力图
  4. 自适应阈值 + 形态学处理 → 圈出卡粉斑块
  5. 根据总面积判断是否存在卡粉
"""

import os, sys, argparse
import numpy as np
import cv2

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
from mediapipe_base import MediapipeMesh


# ---------- 皮肤掩膜（优化：直接从连接边提取轮廓顺序）----------
class SkinMaskBuilder:
    def __init__(self):
        self.mp_face_mesh = MediapipeMesh().mp_face_mesh

    def _get_order_from_connections(self, connections):
        """从 MediaPipe 的连接边提取有序轮廓点。

        兼容多种 connections 类型（list/tuple/frozenset）。如果 connections
        是无序的边集，则通过邻接关系遍历得到近似有序轮廓；若失败则
        退回为连接中出现的唯一顶点列表。
        """
        # 兼容 frozenset 等不可下标类型
        try:
            edges = list(connections)
        except Exception:
            return []

        if not edges:
            return []

        # 构建邻接表
        adj = {}
        for e in edges:
            if len(e) < 2:
                continue
            a, b = int(e[0]), int(e[1])
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

        # 从任意顶点开始，沿邻居遍历，避免回到前一个顶点
        start = edges[0][0]
        start = int(start)
        order = [start]
        prev = None
        # 防止无限循环，最多遍历节点数
        max_steps = max(1, len(adj))
        for _ in range(max_steps * 2):
            cur = order[-1]
            neigh = adj.get(cur, [])
            next_v = None
            for n in neigh:
                if n != prev:
                    next_v = n
                    break
            if next_v is None:
                break
            if next_v == order[0]:
                break
            prev = cur
            order.append(next_v)
            if len(order) > len(adj) + 2:
                break

        # 如果遍历失败（太短），退回到出现的唯一顶点集合（排序以稳定输出）
        if len(order) < 3:
            order = sorted({int(v) for e in edges for v in e})
        return order

    def create_skin_mask(self, landmarks, image_shape):
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # 1. 脸部外轮廓 (ordered polygon)
        oval_conn = self.mp_face_mesh.FACEMESH_FACE_OVAL
        oval_pts = [landmarks[i] for i in self._get_order_from_connections(oval_conn)]
        if len(oval_pts) > 2:
            cv2.fillPoly(mask, [np.array(oval_pts, dtype=np.int32)], 255)

        # 2. 挖去眼睛
        for eye_conn in [self.mp_face_mesh.FACEMESH_LEFT_EYE,
                         self.mp_face_mesh.FACEMESH_RIGHT_EYE]:
            eye_pts = [landmarks[i] for i in self._get_order_from_connections(eye_conn)]
            if eye_pts:
                cv2.fillPoly(mask, [np.array(eye_pts, np.int32)], 0)

        # 3. 挖去眉毛
        for brow in [self.mp_face_mesh.FACEMESH_LEFT_EYEBROW,
                     self.mp_face_mesh.FACEMESH_RIGHT_EYEBROW]:
            pts = [landmarks[i] for i in self._get_order_from_connections(brow)]
            if pts:
                cv2.fillPoly(mask, [np.array(pts, np.int32)], 0)

        # 4. 挖去嘴唇
        lip_pts = [landmarks[i] for i in self._get_order_from_connections(self.mp_face_mesh.FACEMESH_LIPS)]
        if lip_pts:
            cv2.fillPoly(mask, [np.array(lip_pts, np.int32)], 0)

        # 略微腐蚀防止边界伪影
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        return mask


# ---------- 卡粉检测核心 ----------
class PowderCreaseDetector:
    def __init__(self, texture_threshold=0.4, min_area_ratio=0.002):
        self.texture_threshold = texture_threshold  # 二值化阈值比例
        self.min_area_ratio = min_area_ratio

    def enhance_texture(self, gray_img):
        """
        纹理增强：
        1. 正确同态滤波（对数变换 -> DFT -> 高通滤波 -> IDFT -> 指数变换）
        2. 高斯差分 (DoG) 进一步提取细节
        返回归一化细节图 (0~1)
        """
        # 保留兼容接口：在整图上做增强（不推荐用于生产）。新实现优先使用 enhance_texture_roi。
        # 使用 CLAHE 先做亮度归一化，提高对比度稳定性
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray_img)

        # 转为浮点，取对数
        gray_f = np.float32(gray_eq) + 1.0
        img_log = np.log(gray_f)

        # DFT
        dft = cv2.dft(img_log, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        rows, cols = gray_img.shape
        crow, ccol = rows // 2, cols // 2
        # 高通高斯滤波器
        sigma = max(10, min(rows, cols) // 8)
        x = np.arange(0, cols)
        y = np.arange(0, rows)
        xv, yv = np.meshgrid(x, y)
        dist = np.sqrt((xv - ccol) ** 2 + (yv - crow) ** 2)
        filter_mask = 1 - np.exp(-(dist ** 2) / (2 * (sigma ** 2)))
        filter_mask = 0.5 + 1.0 * filter_mask

        dft_shift[:, :, 0] *= filter_mask
        dft_shift[:, :, 1] *= filter_mask

        f_ishift = np.fft.ifftshift(dft_shift)
        img_back = cv2.idft(f_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        img_back = np.exp(img_back) - 1.0
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)

        # DoG
        blur1 = cv2.GaussianBlur(img_back, (0, 0), 0.8)
        blur2 = cv2.GaussianBlur(img_back, (0, 0), 2.5)
        dog = cv2.subtract(blur1, blur2)

        # 归一化到0-1
        dog = cv2.normalize(dog, None, 0, 1.0, cv2.NORM_MINMAX)
        return dog

    def enhance_texture_roi(self, gray_roi):
        """
        在人脸 ROI 上进行局部增强：先 CLAHE，再同态滤波 + DoG。
        返回 0~1 的细节图。
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray_roi)

        gray_f = np.float32(gray_eq) + 1.0
        img_log = np.log(gray_f)

        dft = cv2.dft(img_log, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        rows, cols = gray_roi.shape
        crow, ccol = rows // 2, cols // 2
        sigma = max(8, min(rows, cols) // 10)
        x = np.arange(0, cols)
        y = np.arange(0, rows)
        xv, yv = np.meshgrid(x, y)
        dist = np.sqrt((xv - ccol) ** 2 + (yv - crow) ** 2)
        filter_mask = 1 - np.exp(-(dist ** 2) / (2 * (sigma ** 2)))
        filter_mask = 0.5 + 1.0 * filter_mask

        dft_shift[:, :, 0] *= filter_mask
        dft_shift[:, :, 1] *= filter_mask

        f_ishift = np.fft.ifftshift(dft_shift)
        img_back = cv2.idft(f_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        img_back = np.exp(img_back) - 1.0
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)

        blur1 = cv2.GaussianBlur(img_back, (0, 0), 0.7)
        blur2 = cv2.GaussianBlur(img_back, (0, 0), 2.0)
        dog = cv2.subtract(blur1, blur2)
        dog = cv2.normalize(dog, None, 0, 1.0, cv2.NORM_MINMAX)
        return dog

    def compute_anomaly_map(self, detail_map, gray_img, skin_mask):
        """
        综合纹理复杂度和局部亮度异常生成异常图
        detail_map: 细节强度 (0~1)
        gray_img: 原始灰度图 (0~255)
        """
        # 局部标准差 (纹理杂乱)
        std_blur1 = cv2.GaussianBlur(detail_map, (7, 7), 0)
        std_blur2 = cv2.GaussianBlur(detail_map ** 2, (7, 7), 0)
        local_std = np.sqrt(np.maximum(std_blur2 - std_blur1 ** 2, 0))

        # 亮度偏离（卡粉常偏亮白）
        gray_f = np.float32(gray_img) * skin_mask.astype(np.float32)
        mean_bright = cv2.GaussianBlur(gray_f, (21, 21), 0) / 255.0
        bright_anomaly = np.abs(gray_f / 255.0 - mean_bright)
        bright_anomaly = cv2.GaussianBlur(bright_anomaly, (5, 5), 0)

        # 加权融合 (70% 纹理, 30% 亮度)
        anomaly = 0.7 * local_std + 0.3 * bright_anomaly
        anomaly *= (skin_mask > 0).astype(np.float32)
        max_val = np.max(anomaly)
        if max_val > 0:
            anomaly /= max_val
        return anomaly

    def detect_creases(self, image, results, debug=False):
        output_img = image.copy()
        h, w = image.shape[:2]
        has_crease = False
        all_contours = []

        if not results or not results.multi_face_landmarks:
            cv2.putText(output_img, "No face", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return output_img, False, []

        mask_builder = SkinMaskBuilder()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        for face_idx, face_lm in enumerate(results.multi_face_landmarks):
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_lm.landmark]
            skin_mask = mask_builder.create_skin_mask(landmarks, image.shape)

            # 计算人脸 bbox 并加一点 padding
            xs = [p[0] for p in landmarks]
            ys = [p[1] for p in landmarks]
            x_min, x_max = max(0, min(xs)), min(w - 1, max(xs))
            y_min, y_max = max(0, min(ys)), min(h - 1, max(ys))
            bw = x_max - x_min
            bh = y_max - y_min
            pad = int(max(0.06 * max(bw, bh), 8))
            x0 = max(0, x_min - pad)
            y0 = max(0, y_min - pad)
            x1 = min(w, x_max + pad)
            y1 = min(h, y_max + pad)

            roi_gray = gray[y0:y1, x0:x1]
            roi_color = image[y0:y1, x0:x1]
            skin_mask_roi = skin_mask[y0:y1, x0:x1]

            if roi_gray.size == 0 or np.sum(skin_mask_roi > 0) == 0:
                continue

            # 局部纹理增强 + 异常图（只在 ROI 内计算）
            detail_roi = self.enhance_texture_roi(roi_gray)
            anomaly_roi = self.compute_anomaly_map(detail_roi, roi_gray, skin_mask_roi)

            # HSV 高光抑制：高亮且低饱和通常为镜面反光，降低其异常权重
            hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(np.float32) / 255.0
            val = hsv[:, :, 2].astype(np.float32) / 255.0
            highlight_mask = (val > 0.95) & (sat < 0.2)
            anomaly_roi[highlight_mask] *= 0.15

            # 仅保留皮肤区域
            anomaly_roi *= (skin_mask_roi > 0).astype(np.float32)

            # 自适应阈值 (分位数)
            valid = anomaly_roi[skin_mask_roi > 0]
            if valid.size == 0:
                continue
            thr = max(np.percentile(valid, 85), self.texture_threshold)
            _, binary_roi = cv2.threshold((anomaly_roi * 255).astype(np.uint8), int(thr * 255), 255, cv2.THRESH_BINARY)

            # 形态学处理 (kernel 大小相对于 ROI 尺寸自适应)
            ksize = max(3, int(max(bw, bh) / 120))
            if ksize % 2 == 0:
                ksize += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            binary_roi = cv2.morphologyEx(binary_roi, cv2.MORPH_CLOSE, kernel, iterations=2)
            binary_roi = cv2.erode(binary_roi, kernel, iterations=1)

            # 查找轮廓并映射回原图坐标
            contours, _ = cv2.findContours(binary_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            skin_area_roi = np.sum(skin_mask_roi > 0)
            face_contours = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 15 and area < skin_area_roi * 0.6:
                    # 将轮廓偏移回原图
                    cnt_shifted = cnt + np.array([[[x0, y0]]], dtype=cnt.dtype)
                    face_contours.append(cnt_shifted)

            total_crease_area = sum(cv2.contourArea(c) for c in face_contours)
            face_has_crease = total_crease_area > skin_area_roi * self.min_area_ratio
            if face_has_crease:
                has_crease = True

            # 绘制
            color = (0, 0, 255) if face_has_crease else (0, 255, 0)
            if face_contours:
                cv2.drawContours(output_img, face_contours, -1, color, 2)
            cv2.putText(output_img, "CREASE!" if face_has_crease else "No crease",
                        (x0, max(10, y0 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            all_contours.append(face_contours)

            # 调试模式：显示中间图像（显示 ROI 级别结果以便调参）
            if debug:
                # 把 ROI 级别的图准备好并映射显示
                detail_vis = (detail_roi * 255).astype(np.uint8)
                anomaly_vis = (anomaly_roi * 255).astype(np.uint8)
                self._debug_show(roi_gray, skin_mask_roi, detail_vis, anomaly_vis, binary_roi, output_img, face_idx)

        return output_img, has_crease, all_contours

    def _debug_show(self, gray, skin_mask, detail, anomaly, binary, output, face_idx):
        """显示各阶段结果（按任意键继续）"""
        # 兼容 detail/anomaly 为浮点(0~1)或 uint8(0~255)
        if detail.dtype != np.uint8:
            detail_vis = (np.clip(detail, 0, 1.0) * 255).astype(np.uint8)
        else:
            detail_vis = detail
        if anomaly.dtype != np.uint8:
            anomaly_vis = (np.clip(anomaly, 0, 1.0) * 255).astype(np.uint8)
        else:
            anomaly_vis = anomaly

        windows = {
            "1.SkinMask": (skin_mask > 0).astype(np.uint8) * 255,
            "2.Detail(DoG)": detail_vis,
            "3.AnomalyHeatmap": anomaly_vis,
            "4.Binary": binary,
            "5.Output": output
        }
        for name, img in windows.items():
            cv2.imshow(f"{name}_face{face_idx}", img)
        print(f"显示中间结果（人脸 {face_idx}），按任意键继续...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------- 命令行 ----------
def main():
    parser = argparse.ArgumentParser(description="卡粉检测 v2")
    parser.add_argument("input", help="输入图片")
    parser.add_argument("output", nargs="?", help="输出图片")
    parser.add_argument("--show", action="store_true", help="显示结果窗口")
    parser.add_argument("--debug", action="store_true", help="显示中间处理图像")
    parser.add_argument("--conf", type=float, default=0.8, help="人脸检测置信度")
    parser.add_argument("--thr", type=float, default=0.4, help="异常阈值 (0~1), 越小越容易检出")
    parser.add_argument("--min-area", type=float, default=0.002, help="最小卡粉面积比例")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"输入文件不存在: {args.input}")
        sys.exit(1)

    output_path = args.output or os.path.splitext(args.input)[0] + "_crease.jpg"

    detector_mesh = MediapipeMesh(static_image_mode=True, max_num_faces=2,
                                  min_detection_confidence=args.conf,
                                  draw_landmarks=True, show_fps=False,
                                  refine_landmarks=True)
    img = cv2.imread(args.input)
    if img is None:
        print("图像读取失败")
        return
    _, results = detector_mesh.process_frame(img)  # 获取原始 results

    crease_det = PowderCreaseDetector(texture_threshold=args.thr,
                                      min_area_ratio=args.min_area)
    out_img, has_crease, _ = crease_det.detect_creases(img, results, debug=args.debug)

    cv2.imwrite(output_path, out_img)
    print(f"保存至: {output_path}")
    print(f"卡粉判定: {'有卡粉' if has_crease else '无卡粉'}")

    if args.show:
        cv2.imshow("Result", out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()