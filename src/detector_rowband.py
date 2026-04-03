import cv2
import numpy as np


class RowBandDetector:
    """
    在 ROI 图像中检测上下两条 row band

    核心思想：
    1. top_y / bottom_y 仍然通过全局水平结构估计
    2. mid_y 单独在中心区域搜索，避免被顶部/底部强边框干扰
    3. mid_y 重点增强“横向亮分隔线”
    4. 若 mid_y 低置信度，可选用 fallback_mid_ratio 回退

    输入:
        roi_img (H, W, 3)
        fallback_mid_ratio: 可选，例如 0.50
            表示当 mid_y 低置信度时，使用 mid_y = fallback_mid_ratio * H

    输出:
        row_bands, debug
    """

    def __init__(self, debug=False):
        self.debug = debug

    # =========================
    # 基础工具
    # =========================
    def _preprocess_gray(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray

    def _smooth_1d(self, arr, ksize=31):
        if ksize % 2 == 0:
            ksize += 1
        arr = arr.astype(np.float32).reshape(-1, 1)
        sm = cv2.GaussianBlur(arr, (1, ksize), 0)
        return sm.flatten()

    def _local_maxima(self, signal, min_distance=30, threshold_ratio=0.15):
        if len(signal) < 3:
            return []

        threshold = signal.max() * threshold_ratio
        candidates = []

        for i in range(1, len(signal) - 1):
            if signal[i] >= signal[i - 1] and signal[i] >= signal[i + 1] and signal[i] > threshold:
                candidates.append((i, signal[i]))

        candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

        selected = []
        for idx, score in candidates:
            if all(abs(idx - s) >= min_distance for s in selected):
                selected.append(idx)

        return sorted(selected)

    # =========================
    # 全局水平梯度特征（用于 top/bottom）
    # =========================
    def _compute_global_horizontal_feature(self, roi_img):
        gray = self._preprocess_gray(roi_img)

        # y方向梯度，增强水平边界
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        feat = np.abs(sobel_y)
        feat = cv2.GaussianBlur(feat, (5, 5), 0)

        return feat, gray

    # =========================
    # 中心区域横向亮线增强（专门用于 mid_y）
    # =========================
    def _compute_midline_feature(self, roi_img):
        """
        强调 row1 和 row2 之间那条横向亮分隔线
        """
        gray = self._preprocess_gray(roi_img)
        h, w = gray.shape[:2]

        # 用横向结构元素做 top-hat，突出细长亮横线
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(31, w // 8), 5)
        )
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

        # 再叠加 y方向梯度，增强横线边缘
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_y = np.abs(sobel_y)

        # 加权融合
        feat = 0.7 * tophat.astype(np.float32) + 0.3 * sobel_y
        feat = cv2.GaussianBlur(feat, (5, 5), 0)

        return feat, gray

    # =========================
    # 检测 top / bottom（保守）
    # =========================
    def _detect_top_bottom(self, roi_img):
        h, w = roi_img.shape[:2]

        feat, gray = self._compute_global_horizontal_feature(roi_img)

        proj_y = np.sum(feat, axis=1).astype(np.float32)
        proj_y = self._smooth_1d(proj_y, ksize=41)

        peaks = self._local_maxima(
            proj_y,
            min_distance=max(20, h // 8),
            threshold_ratio=0.18
        )

        top_zone = []
        bottom_zone = []

        for p in peaks:
            if p < h * 0.30:
                top_zone.append(p)
            elif p > h * 0.70:
                bottom_zone.append(p)

        if top_zone:
            top_y = int(top_zone[0])
        else:
            top_y = int(h * 0.05)

        if bottom_zone:
            bottom_y = int(bottom_zone[-1])
        else:
            bottom_y = int(h * 0.95)

        # 留少量边
        top_y = max(0, top_y - 5)
        bottom_y = min(h - 1, bottom_y + 5)

        # 基础合法性
        if bottom_y <= top_y + 40:
            top_y = int(h * 0.05)
            bottom_y = int(h * 0.95)

        return top_y, bottom_y, proj_y, peaks

    # =========================
    # 检测 mid_y（关键）
    # =========================
    def _detect_mid_y(self, roi_img, top_y, bottom_y, fallback_mid_ratio=None):
        """
        只在中间区域搜索 mid_y，避免顶部/底部边框影响
        """
        h, w = roi_img.shape[:2]

        feat, gray = self._compute_midline_feature(roi_img)

        # 只在中心窗口内搜索
        search_y1 = max(top_y + 20, int(h * 0.35))
        search_y2 = min(bottom_y - 20, int(h * 0.65))

        if search_y2 <= search_y1 + 10:
            # 中心窗口太小，退回几何中心
            mid_y = int((top_y + bottom_y) / 2)
            return mid_y, None, {"used_fallback": True, "reason": "search_window_too_small"}

        center_feat = feat[search_y1:search_y2, :]
        proj_mid = np.sum(center_feat, axis=1).astype(np.float32)
        proj_mid = self._smooth_1d(proj_mid, ksize=31)

        local_peaks = self._local_maxima(
            proj_mid,
            min_distance=max(15, (search_y2 - search_y1) // 6),
            threshold_ratio=0.15
        )

        # 置信度指标
        confidence_info = {
            "used_fallback": False,
            "reason": None,
            "search_window": [search_y1, search_y2],
            "num_local_peaks": len(local_peaks),
            "peak_strength": 0.0
        }

        if local_peaks:
            # 取最接近中心窗口几何中心的峰
            center_local = (search_y2 - search_y1) / 2.0
            best_peak = min(local_peaks, key=lambda x: abs(x - center_local))
            mid_y = int(search_y1 + best_peak)

            peak_val = float(proj_mid[best_peak]) if 0 <= best_peak < len(proj_mid) else 0.0
            mean_val = float(np.mean(proj_mid)) if len(proj_mid) > 0 else 1.0
            confidence_info["peak_strength"] = peak_val / max(mean_val, 1e-6)

            # 低置信度判定
            upper_h = mid_y - top_y
            lower_h = bottom_y - mid_y

            bad_ratio = abs(upper_h - lower_h) > 0.28 * max(upper_h, lower_h)
            weak_peak = confidence_info["peak_strength"] < 1.20

            if bad_ratio or weak_peak:
                if fallback_mid_ratio is not None:
                    mid_y_fb = int(fallback_mid_ratio * h)
                    mid_y_fb = max(top_y + 20, min(bottom_y - 20, mid_y_fb))
                    confidence_info["used_fallback"] = True
                    confidence_info["reason"] = "bad_ratio_or_weak_peak"
                    return mid_y_fb, proj_mid, confidence_info
                else:
                    # 无模板时，保守退回几何中心
                    mid_y_fb = int((top_y + bottom_y) / 2)
                    mid_y_fb = max(top_y + 20, min(bottom_y - 20, mid_y_fb))
                    confidence_info["used_fallback"] = True
                    confidence_info["reason"] = "bad_ratio_or_weak_peak_no_template"
                    return mid_y_fb, proj_mid, confidence_info

            return mid_y, proj_mid, confidence_info

        # 没找到峰
        if fallback_mid_ratio is not None:
            mid_y = int(fallback_mid_ratio * h)
            mid_y = max(top_y + 20, min(bottom_y - 20, mid_y))
            confidence_info["used_fallback"] = True
            confidence_info["reason"] = "no_peak_template"
            return mid_y, proj_mid, confidence_info

        mid_y = int((top_y + bottom_y) / 2)
        mid_y = max(top_y + 20, min(bottom_y - 20, mid_y))
        confidence_info["used_fallback"] = True
        confidence_info["reason"] = "no_peak_center"
        return mid_y, proj_mid, confidence_info

    # =========================
    # 构建 row bands
    # =========================
    def _build_row_bands(self, roi_img, top_y, mid_y, bottom_y):
        h, w = roi_img.shape[:2]

        upper_bbox = {
            "x1": 0,
            "y1": int(top_y),
            "x2": int(w),
            "y2": int(mid_y)
        }

        lower_bbox = {
            "x1": 0,
            "y1": int(mid_y),
            "x2": int(w),
            "y2": int(bottom_y)
        }

        # 防止异常窄 band
        if upper_bbox["y2"] <= upper_bbox["y1"] + 10:
            upper_bbox["y2"] = min(h, upper_bbox["y1"] + h // 2)

        if lower_bbox["y2"] <= lower_bbox["y1"] + 10:
            lower_bbox["y2"] = min(h, lower_bbox["y1"] + h // 2)

        upper_img = roi_img[upper_bbox["y1"]:upper_bbox["y2"], upper_bbox["x1"]:upper_bbox["x2"]]
        lower_img = roi_img[lower_bbox["y1"]:lower_bbox["y2"], lower_bbox["x1"]:lower_bbox["x2"]]

        row_bands = [
            {
                "row_index_in_image": 0,
                "bbox": upper_bbox,
                "image": upper_img
            },
            {
                "row_index_in_image": 1,
                "bbox": lower_bbox,
                "image": lower_img
            }
        ]

        return row_bands

    # =========================
    # 主接口
    # =========================
    def detect(self, roi_img, fallback_mid_ratio=None):
        """
        参数:
            fallback_mid_ratio:
                可选，例如 0.50
                仅在 mid_y 低置信度时使用

        返回:
            row_bands, debug
        """
        h, w = roi_img.shape[:2]

        # 1. top / bottom
        top_y, bottom_y, proj_global, global_peaks = self._detect_top_bottom(roi_img)

        # 2. mid_y（只在中心区域搜索）
        mid_y, proj_mid, mid_info = self._detect_mid_y(
            roi_img, top_y, bottom_y, fallback_mid_ratio=fallback_mid_ratio
        )

        upper_h = mid_y - top_y
        lower_h = bottom_y - mid_y

        # 3. 构建上下 band
        row_bands = self._build_row_bands(roi_img, top_y, mid_y, bottom_y)

        # 4. debug
        debug = None
        if self.debug:
            vis = roi_img.copy()

            # 全局 peaks（蓝线）
            for p in global_peaks:
                cv2.line(vis, (0, p), (w - 1, p), (255, 0, 0), 1)

            # 最终边界
            cv2.line(vis, (0, top_y), (w - 1, top_y), (0, 255, 255), 2)     # yellow
            cv2.line(vis, (0, mid_y), (w - 1, mid_y), (0, 0, 255), 2)       # red
            cv2.line(vis, (0, bottom_y), (w - 1, bottom_y), (0, 255, 255), 2)

            # 中心搜索窗口（绿色）
            if "search_window" in mid_info and mid_info["search_window"] is not None:
                sy1, sy2 = mid_info["search_window"]
                cv2.line(vis, (0, sy1), (w - 1, sy1), (0, 255, 0), 1)
                cv2.line(vis, (0, sy2), (w - 1, sy2), (0, 255, 0), 1)

            txt1 = f"top={top_y}, mid={mid_y}, bottom={bottom_y}"
            txt2 = f"upper_h={upper_h}, lower_h={lower_h}"
            txt3 = f"fallback={mid_info.get('used_fallback', False)}, reason={mid_info.get('reason', None)}"
            txt4 = f"peak_strength={mid_info.get('peak_strength', 0):.2f}"

            cv2.putText(vis, txt1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(vis, txt2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(vis, txt3, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(vis, txt4, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            debug = {
                "debug_vis": vis,
                "debug_proj_global": proj_global,
                "debug_proj_mid": proj_mid,
                "debug_global_peaks": global_peaks,
                "debug_boundaries": [top_y, mid_y, bottom_y],
                "debug_heights": [upper_h, lower_h],
                "debug_mid_info": mid_info
            }

        return row_bands, debug