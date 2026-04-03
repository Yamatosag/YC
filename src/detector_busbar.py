import cv2
import numpy as np


class BusbarDetector:
    def __init__(self, debug=False):
        self.debug = debug

    # =========================
    # 预处理
    # =========================
    def _preprocess(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray

    # =========================
    # 从标注构建 busbar
    # =========================
    def _from_annotation(self, row_img, busbar_anno):
        """
        busbar_anno: [x1, x2]
        """
        if busbar_anno is None:
            return None

        if len(busbar_anno) != 2:
            return None

        x1, x2 = int(busbar_anno[0]), int(busbar_anno[1])

        h, w = row_img.shape[:2]

        # 安全裁剪
        x1 = max(0, min(w - 2, x1))
        x2 = max(x1 + 1, min(w - 1, x2))

        bbox = {
            "x1": x1,
            "y1": 0,
            "x2": x2,
            "y2": h
        }

        return {
            "bbox": bbox,
            "confidence": 1.0,  # 标注最高可信
            "image": row_img[:, x1:x2],
            "center": [(x1 + x2) // 2, h // 2],
            "width": x2 - x1,
            "height": h,
            "side": None  # 后面补
        }

    # =========================
    # 获取搜索区域（自动模式）
    # =========================
    def _get_search_region(self, row_img, camera_id):
        h, w = row_img.shape[:2]

        if camera_id == 2:
            return int(w * 0.65), w
        elif camera_id == 3:
            return 0, int(w * 0.35)
        else:
            return 0, w

    # =========================
    # 生成候选
    # =========================
    def _generate_candidates(self, row_img, camera_id):
        gray = self._preprocess(row_img)
        h, w = gray.shape[:2]

        x_start, x_end = self._get_search_region(row_img, camera_id)

        roi = gray[:, x_start:x_end]

        # 高亮提取
        _, binary = cv2.threshold(roi, 200, 255, cv2.THRESH_BINARY)

        # 连接结构
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, max(31, h // 2)))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        candidates = []

        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]

            x_global = x + x_start

            if bh < int(h * 0.6):
                continue

            if bw < 5:
                continue

            # ❗ 防止整行误识别
            if bw > int(w * 0.20):
                continue

            bbox = {
                "x1": int(x_global),
                "y1": int(y),
                "x2": int(x_global + bw),
                "y2": int(y + bh)
            }

            candidates.append(bbox)

        return candidates, binary

    # =========================
    # 评分
    # =========================
    def _score(self, gray, bbox, camera_id):
        h, w = gray.shape[:2]

        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]

        roi = gray[y1:y2, x1:x2]

        if roi.size == 0:
            return 0.0

        mean_intensity = np.mean(roi)

        bw = x2 - x1
        bh = y2 - y1

        width_ratio = bw / w
        height_ratio = bh / h

        # 位置分
        cx = (x1 + x2) / 2
        if camera_id == 2:
            pos_score = cx / w
        else:
            pos_score = 1 - cx / w

        # 宽度合理性
        if 0.02 < width_ratio < 0.12:
            width_score = 1.0
        else:
            width_score = max(0, 1 - abs(width_ratio - 0.07))

        score = (
            0.30 * (mean_intensity / 255.0) +
            0.25 * height_ratio +
            0.25 * width_score +
            0.20 * pos_score
        )

        return float(score)

    # =========================
    # 主接口
    # =========================
    def detect(self, row_img, camera_id, annotation=None):
        """
        annotation:
        {
            "busbar": [x1, x2]
        }
        """

        if camera_id not in [2, 3]:
            return None

        # =========================
        # 1️⃣ 优先使用标注
        # =========================
        if annotation is not None:
            busbar_anno = annotation.get("busbar", None)

            if busbar_anno is not None:
                result = self._from_annotation(row_img, busbar_anno)

                if result is not None:
                    result["side"] = "right" if camera_id == 2 else "left"

                    if self.debug:
                        vis = row_img.copy()
                        bb = result["bbox"]
                        cv2.rectangle(vis, (bb["x1"], bb["y1"]),
                                      (bb["x2"], bb["y2"]), (0, 255, 0), 2)
                        cv2.putText(vis, "ANNOTATION", (bb["x1"], bb["y1"] - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        result["debug_vis"] = vis

                    return result

        # =========================
        # 2️⃣ 自动检测
        # =========================
        gray = self._preprocess(row_img)

        candidates, binary = self._generate_candidates(row_img, camera_id)

        if not candidates:
            return None

        best = None
        best_score = -1

        for bbox in candidates:
            s = self._score(gray, bbox, camera_id)

            if s > best_score:
                best_score = s
                best = bbox

        if best is None:
            return None

        x1, y1, x2, y2 = best["x1"], best["y1"], best["x2"], best["y2"]

        result = {
            "bbox": best,
            "confidence": float(best_score),
            "image": row_img[y1:y2, x1:x2],
            "center": [(x1 + x2) // 2, (y1 + y2) // 2],
            "width": x2 - x1,
            "height": y2 - y1,
            "side": "right" if camera_id == 2 else "left"
        }

        if self.debug:
            vis = row_img.copy()

            for bbox in candidates:
                cv2.rectangle(vis, (bbox["x1"], bbox["y1"]),
                              (bbox["x2"], bbox["y2"]), (255, 0, 0), 1)

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(vis, f"{best_score:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            result["debug_vis"] = vis
            result["debug_mask"] = binary

        return result