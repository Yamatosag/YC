import os
import json
import cv2

from src.detector import AutoDetector
from src.detector_rowband import RowBandDetector
from src.detector_busbar import BusbarDetector
from src.detector_cell import CellDetector


class DetectorFusion:
    """
    单图融合检测器

    输入:
        - 原始图像
        - set_id
        - file_name
        - camera_id
        - image_index

    输出:
        ImageDetectionResult:
        {
            "file_name": ...,
            "set_id": ...,
            "camera_id": ...,
            "image_index": ...,
            "image_size": [W, H],
            "roi": {"x1":..., "y1":..., "x2":..., "y2":...},
            "row_bands": [
                {
                    "row_index_in_image": 0,
                    "bbox": {...},              # ROI 内坐标
                    "bbox_global": {...},       # 原图坐标
                    "cells": [...],
                    "busbar": {...} or None,
                    "expected_layout": {...},
                    "quality": {...}
                },
                {
                    "row_index_in_image": 1,
                    ...
                }
            ],
            "meta": {
                "source": "annotation+auto" / "auto",
                "annotation_used": True/False
            }
        }
    """

    def __init__(
        self,
        annotation_path="./output/annotations/annotations.json",
        debug=False,
        debug_dir=None
    ):
        self.annotation_path = annotation_path
        self.debug = debug
        self.debug_dir = debug_dir

        self.annotations = self._load_annotations()

        self.roi_detector = AutoDetector()
        self.row_detector = RowBandDetector(debug=debug)
        self.busbar_detector = BusbarDetector(debug=debug)
        self.cell_detector = CellDetector(debug=debug)

    # =========================
    # 标注读取
    # =========================
    def _load_annotations(self):
        if self.annotation_path is None:
            return {}
        if not os.path.exists(self.annotation_path):
            return {}
        with open(self.annotation_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _get_annotation(self, set_id, file_name):
        return self.annotations.get(set_id, {}).get(file_name, None)

    # =========================
    # debug 保存
    # =========================
    def _ensure_dir(self, path):
        if path and not os.path.exists(path):
            os.makedirs(path)

    def _save_debug(self, path, img):
        if path is None or img is None:
            return
        self._ensure_dir(os.path.dirname(path))
        cv2.imwrite(path, img)

    # =========================
    # ROI
    # =========================
    def _get_roi(self, img, camera_id, annotation):
        """
        优先用 annotation 的 ROI
        否则走 AutoDetector
        返回:
            roi_dict, source_str
        """
        h, w = img.shape[:2]

        if annotation is not None and "roi" in annotation:
            roi = annotation["roi"]
            if isinstance(roi, list) and len(roi) == 4:
                x1, y1, x2, y2 = roi
                x1 = max(0, min(w - 2, int(x1)))
                x2 = max(x1 + 1, min(w - 1, int(x2)))
                y1 = max(0, min(h - 2, int(y1)))
                y2 = max(y1 + 1, min(h - 1, int(y2)))

                return {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }, "annotation"

        # fallback: 自动 ROI
        auto_result = self.roi_detector.detect_image(img, camera_id)
        roi = auto_result["roi"]

        if len(roi) == 4:
            x1, y1, x2, y2 = roi
        elif len(roi) == 2:
            x1, y1, x2, y2 = 0, roi[0], w - 1, roi[1]
        else:
            x1, y1, x2, y2 = 0, 0, w - 1, h - 1

        x1 = max(0, min(w - 2, int(x1)))
        x2 = max(x1 + 1, min(w - 1, int(x2)))
        y1 = max(0, min(h - 2, int(y1)))
        y2 = max(y1 + 1, min(h - 1, int(y2)))

        return {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        }, "auto"

    # =========================
    # row band 结果后处理
    # =========================
    def _build_expected_layout(self, camera_id):
        if camera_id == 1:
            return {
                "camera_id": 1,
                "rows_per_image": 2,
                "num_cells": 6,
                "has_busbar": False,
                "busbar_side": None
            }
        elif camera_id == 2:
            return {
                "camera_id": 2,
                "rows_per_image": 2,
                "num_cells": 5,
                "has_busbar": True,
                "busbar_side": "right"
            }
        elif camera_id == 3:
            return {
                "camera_id": 3,
                "rows_per_image": 2,
                "num_cells": 5,
                "has_busbar": True,
                "busbar_side": "left"
            }
        elif camera_id == 4:
            return {
                "camera_id": 4,
                "rows_per_image": 2,
                "num_cells": 6,
                "has_busbar": False,
                "busbar_side": None
            }
        else:
            return {
                "camera_id": camera_id,
                "rows_per_image": 2,
                "num_cells": 0,
                "has_busbar": False,
                "busbar_side": None
            }

    def _build_quality(self, cells, busbar, expected_layout):
        num_expected = expected_layout["num_cells"]
        has_busbar = expected_layout["has_busbar"]

        num_detected = len(cells)
        busbar_ok = (busbar is not None) if has_busbar else True

        is_complete = (num_detected >= num_expected) and busbar_ok

        return {
            "num_detected_cells": int(num_detected),
            "num_expected_cells": int(num_expected),
            "busbar_detected": bool(busbar is not None),
            "is_complete": bool(is_complete)
        }

    def _convert_bbox_to_global(self, bbox_local, roi_bbox, row_bbox):
        """
        bbox_local: 在 row_img 内坐标
        roi_bbox: 原图中的 ROI bbox
        row_bbox: ROI 内的 row band bbox
        """
        return {
            "x1": int(roi_bbox["x1"] + row_bbox["x1"] + bbox_local["x1"]),
            "y1": int(roi_bbox["y1"] + row_bbox["y1"] + bbox_local["y1"]),
            "x2": int(roi_bbox["x1"] + row_bbox["x1"] + bbox_local["x2"]),
            "y2": int(roi_bbox["y1"] + row_bbox["y1"] + bbox_local["y2"]),
        }

    # =========================
    # 单张图主接口
    # =========================
    def detect_image(self, img, set_id, file_name, camera_id, image_index):
        h, w = img.shape[:2]

        annotation = self._get_annotation(set_id, file_name)

        # 1. ROI
        roi_bbox, roi_source = self._get_roi(img, camera_id, annotation)
        x1, y1, x2, y2 = roi_bbox["x1"], roi_bbox["y1"], roi_bbox["x2"], roi_bbox["y2"]

        roi_img = img[y1:y2, x1:x2]

        # 2. Row bands
        row_bands_raw, row_debug = self.row_detector.detect(roi_img)

        # 保存 ROI / row debug
        if self.debug and self.debug_dir is not None:
            out_dir = os.path.join(self.debug_dir, set_id, file_name.replace(".jpg", ""))
            self._save_debug(os.path.join(out_dir, "01_roi.jpg"), roi_img)
            if row_debug is not None and "debug_vis" in row_debug:
                self._save_debug(os.path.join(out_dir, "02_rowband_debug.jpg"), row_debug["debug_vis"])

        row_bands_final = []
        expected_layout = self._build_expected_layout(camera_id)

        for band in row_bands_raw:
            row_idx = band["row_index_in_image"]
            row_bbox_local = band["bbox"]   # ROI 内坐标
            row_img = band["image"]

            # 3. busbar
            busbar = self.busbar_detector.detect(
                row_img,
                camera_id,
                annotation=annotation
            )

            # 4. cells
            cells, cell_debug = self.cell_detector.detect(
                row_img,
                camera_id,
                busbar=busbar,
                annotation=annotation
            )

            # 5. 质量信息
            quality = self._build_quality(cells, busbar, expected_layout)

            # 6. 增加全局 bbox
            row_bbox_global = {
                "x1": roi_bbox["x1"] + row_bbox_local["x1"],
                "y1": roi_bbox["y1"] + row_bbox_local["y1"],
                "x2": roi_bbox["x1"] + row_bbox_local["x2"],
                "y2": roi_bbox["y1"] + row_bbox_local["y2"]
            }

            # cells 的全局 bbox
            cells_with_global = []
            for c in cells:
                c_new = dict(c)
                c_new["bbox_global"] = self._convert_bbox_to_global(
                    c["bbox"], roi_bbox, row_bbox_local
                )
                cells_with_global.append(c_new)

            # busbar 的全局 bbox
            busbar_with_global = None
            if busbar is not None:
                busbar_with_global = dict(busbar)
                busbar_with_global["bbox_global"] = self._convert_bbox_to_global(
                    busbar["bbox"], roi_bbox, row_bbox_local
                )

            row_band_result = {
                "row_index_in_image": row_idx,
                "bbox": row_bbox_local,          # ROI 内坐标
                "bbox_global": row_bbox_global,  # 原图坐标
                "cells": cells_with_global,
                "busbar": busbar_with_global,
                "expected_layout": expected_layout,
                "quality": quality
            }

            row_bands_final.append(row_band_result)

            # 保存 row / busbar / cell debug
            if self.debug and self.debug_dir is not None:
                out_dir = os.path.join(self.debug_dir, set_id, file_name.replace(".jpg", ""))
                self._save_debug(os.path.join(out_dir, f"03_row{row_idx}.jpg"), row_img)

                if busbar_with_global is not None:
                    if "debug_vis" in busbar_with_global:
                        self._save_debug(
                            os.path.join(out_dir, f"04_row{row_idx}_busbar_debug.jpg"),
                            busbar_with_global["debug_vis"]
                        )
                    self._save_debug(
                        os.path.join(out_dir, f"04_row{row_idx}_busbar_crop.jpg"),
                        busbar_with_global["image"]
                    )

                if cell_debug is not None:
                    if "debug_vis" in cell_debug:
                        self._save_debug(
                            os.path.join(out_dir, f"05_row{row_idx}_cell_debug.jpg"),
                            cell_debug["debug_vis"]
                        )

                for i, c in enumerate(cells_with_global):
                    self._save_debug(
                        os.path.join(out_dir, f"06_row{row_idx}_cell_{i}.jpg"),
                        c["image"]
                    )

        result = {
            "file_name": file_name,
            "set_id": set_id,
            "camera_id": int(camera_id),
            "image_index": int(image_index),
            "image_size": [int(w), int(h)],
            "roi": roi_bbox,
            "row_bands": row_bands_final,
            "meta": {
                "source": "annotation+auto" if annotation is not None else "auto",
                "annotation_used": bool(annotation is not None),
                "roi_source": roi_source
            }
        }

        return result