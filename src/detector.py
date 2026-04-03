import cv2
import numpy as np


class AutoDetector:
    def __init__(self):
        pass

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
        arr = arr.astype(np.float32).reshape(1, -1)
        sm = cv2.GaussianBlur(arr, (ksize, 1), 0)
        return sm.flatten()

    # =========================
    # 垂直 ROI（y方向）
    # =========================
    def _detect_vertical_roi(self, img):
        gray = self._preprocess_gray(img)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        proj_y = np.sum(np.abs(sobel_y), axis=1)
        proj_y = self._smooth_1d(proj_y, ksize=41)

        idx = np.where(proj_y > proj_y.max() * 0.28)[0]
        h = img.shape[0]

        if len(idx) < 2:
            return [int(h * 0.08), int(h * 0.92)]

        y1 = max(0, int(idx[0] - 20))
        y2 = min(h - 1, int(idx[-1] + 20))
        return [y1, y2]

    # =========================
    # 左右边界检测
    # =========================
    def _detect_left_border(self, img):
        gray = self._preprocess_gray(img)
        h, w = gray.shape[:2]
        roi = gray[:, :max(20, int(w * 0.15))]
        sobel = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        proj = np.sum(np.abs(sobel), axis=0)
        proj = self._smooth_1d(proj, ksize=21)
        return int(np.argmax(proj))

    def _detect_right_border(self, img):
        gray = self._preprocess_gray(img)
        h, w = gray.shape[:2]
        start = int(w * 0.85)
        roi = gray[:, start:]
        sobel = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        proj = np.sum(np.abs(sobel), axis=0)
        proj = self._smooth_1d(proj, ksize=21)
        return int(start + np.argmax(proj))

    # =========================
    # 水平 ROI（x方向）
    # =========================
    def _detect_x_roi(self, img, cam_id):
        h, w = img.shape[:2]

        # 默认范围
        x1 = int(w * 0.02)
        x2 = int(w * 0.98)

        if cam_id == 1:
            left = self._detect_left_border(img)
            x1 = max(0, left - 20)
            x2 = min(w - 1, x1 + int(w * 0.80))

        elif cam_id == 4:
            right = self._detect_right_border(img)
            x2 = min(w - 1, right + 20)
            x1 = max(0, x2 - int(w * 0.80))

        elif cam_id in [2, 3]:
            x1 = int(w * 0.05)
            x2 = int(w * 0.95)

        return [x1, x2]

    # =========================
    # 主接口
    # =========================
    def detect_image(self, img, cam_id):
        y1, y2 = self._detect_vertical_roi(img)
        x1, x2 = self._detect_x_roi(img, cam_id)

        return {
            "roi": [int(x1), int(y1), int(x2), int(y2)],
            "lines": [],
            "busbar": None
        }