#!/usr/bin/env python3
"""
人脸网格生成工具（默认同时分析眉尾、眉峰三点共线以及眉头-鼻梁垂直度）
依赖：mediapipe_base.py、opencv_compat.py 与 eyebrow_analyzer.py 位于同一目录。

用法：
    python test.py input_image.jpg [output_image.jpg]
若未指定输出路径，则自动在原文件名后添加 "_mesh" 后缀保存。
"""

import os
import sys
import argparse

# 确保能导入同目录下的模块
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from mediapipe_base import MediapipeMesh
from eyebrow_analyzer import EyebrowCollinearityAnalyzer
import cv2


def main():
    parser = argparse.ArgumentParser(
        description="从图片生成人脸网格图，并分析眉尾、眉峰与眼角/瞳孔外侧、鼻侧的共线关系，以及眉头-鼻梁垂直度"
    )
    parser.add_argument("input", help="输入图片路径")
    parser.add_argument("output", nargs="?", help="输出图片路径（可选）")
    parser.add_argument("--no-landmarks", action="store_false", dest="draw_landmarks",
                        help="不绘制人脸网格顶点")
    parser.add_argument("--contours", action="store_true", default=False,
                        help="绘制人脸轮廓")
    parser.add_argument("--irises", action="store_true", default=False,
                        help="绘制虹膜区域（需要 refine_landmarks=True）")
    parser.add_argument("--refine", action="store_true", default=True,
                        help="启用精细关键点（478点，包含虹膜）。眉峰分析需要此选项，若未指定将自动启用。")
    parser.add_argument("--max-faces", type=int, default=2,
                        help="最多检测人脸数量")
    parser.add_argument("--conf", type=float, default=0.8,
                        help="检测置信度阈值")
    parser.add_argument("--line-threshold", type=float, default=5.0,
                        help="三点共线夹角阈值（度），同时用于眉尾、眉峰分析和垂直度阈值，默认5°")
    args = parser.parse_args()

    input_path = args.input
    if not os.path.isfile(input_path):
        print(f"错误：输入文件不存在 - {input_path}")
        sys.exit(1)

    # 自动生成输出路径
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_mesh{ext}"

    # 眉峰分析需要虹膜点，若未显式启用 refine，则自动强制启用
    if not args.refine:
        print("眉峰分析需要虹膜关键点，已自动启用 refine_landmarks=True。")
        args.refine = True

    # 创建人脸网格检测器
    detector = MediapipeMesh(
        static_image_mode=True,
        max_num_faces=args.max_faces,
        min_detection_confidence=args.conf,
        min_tracking_confidence=args.conf,
        draw_landmarks=args.draw_landmarks,
        draw_contours=args.contours,
        draw_irises=args.irises,
        show_fps=False,
        refine_landmarks=args.refine,
    )

    print(f"正在处理图片: {input_path}")
    processed_img, results = detector.process_image(input_path)

    if processed_img is None:
        print("处理失败")
        sys.exit(1)

    # ---------- 眉毛分析器 ----------
    analyzer = EyebrowCollinearityAnalyzer(
        angle_threshold=args.line_threshold,
        # 以下索引均可按需调整，此处使用默认值
    )

    # 1. 眉尾-眼角-鼻翼分析（红线）
    processed_img = analyzer.draw_tail_lines(processed_img, results, color=(0, 0, 255), thickness=1)
    tail_list, n_tail = analyzer.analyze_tail_from_results(results)
    if n_tail > 0:
        print(f"\n===== 眉尾位置分析（阈值 {args.line_threshold}°）=====")
        analyzer.print_tail_report(tail_list)
    else:
        print("\n无法进行眉尾分析：未检测到人脸关键点。")

    # 2. 眉峰-瞳孔外侧-鼻翼分析（蓝线）
    processed_img = analyzer.draw_peak_lines(processed_img, results, color=(255, 0, 0), thickness=1)
    peak_list, n_peak = analyzer.analyze_peak_from_results(results)
    if n_peak > 0:
        print(f"\n===== 眉峰位置分析（阈值 {args.line_threshold}°）=====")
        analyzer.print_peak_report(peak_list)
    else:
        print("\n无法进行眉峰分析：可能虹膜点缺失或 refine_landmarks 未正确启用。")

    # 3. 眉头-鼻梁垂直度分析（绿线）【新增】
    processed_img = analyzer.draw_vertical_lines(processed_img, results, color=(0, 255, 0), thickness=1)
    vertical_list, n_vertical = analyzer.analyze_vertical_from_results(results)
    if n_vertical > 0:
        print(f"\n===== 眉头-鼻梁垂直度分析（阈值 {args.line_threshold}°）=====")
        analyzer.print_vertical_report(vertical_list)
    else:
        print("\n无法进行垂直度分析：未检测到人脸关键点。")

    # 保存结果图像
    cv2.imwrite(output_path, processed_img)
    print(f"\n已保存结果至: {output_path}")

    # 显示图像窗口
    try:
        cv2.imshow("Face Mesh Result", processed_img)
        print("按任意键关闭图片窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        pass


if __name__ == "__main__":
    main()