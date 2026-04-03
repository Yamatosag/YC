import os
import cv2
import numpy as np
from src.detector import AutoDetector


class SolarModuleStitcher:
    def __init__(self, annotations=None, camera_templates=None, debug_dir=None):
        self.annotations = annotations or {}
        self.camera_templates = camera_templates or {}
        self.debug_dir = debug_dir
        self.detector = AutoDetector(debug_dir=debug_dir)

    def _ensure_dir(self, path):
        if path and not os.path.exists(path):
            os.makedirs(path)

    def _save_debug(self, path, img):
        if self.debug_dir is None:
            return
        self._ensure_dir(os.path.dirname(path))
        cv2.imwrite(path, img)

    def _pad_to_height(self, img, target_h):
        h, w = img.shape[:2]
        if h == target_h:
            return img
        pad = target_h - h
        top = pad // 2
        bottom = pad - top
        return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_REPLICATE)

    def _pad_to_width(self, img, target_w):
        h, w = img.shape[:2]
        if w == target_w:
            return img
        pad = target_w - w
        left = pad // 2
        right = pad - left
        return cv2.copyMakeBorder(img, 0, 0, left, right, cv2.BORDER_REPLICATE)

    def _get_annotation_or_auto(self, set_id, file_name, img, cam_id):
        # 1. 优先使用人工标注
        if set_id in self.annotations and file_name in self.annotations[set_id]:
            ann = self.annotations[set_id][file_name]
            return {
                "roi": ann["roi"],
                "lines": ann["lines"],
                "busbar": ann["busbar"]
            }

        # 2. 自动检测
        result = self.detector.detect_image(img, cam_id)

        # 3. 若有模板，使用模板统一 ROI 与 lines
        tpl = self.camera_templates.get(str(cam_id))
        if tpl is not None:
            h, w = img.shape[:2]

            roi_mean = tpl.get("roi_mean")
            if roi_mean and all(v is not None for v in roi_mean):
                result["roi"] = [int(v) for v in roi_mean]

            # 统一 lines 到 ROI 内比例
            line_ratios = tpl.get("line_ratios_mean")
            if line_ratios is not None and len(result["roi"]) == 4:
                x1, y1, x2, y2 = result["roi"]
                roi_w = max(1, x2 - x1)
                result["lines"] = [int(r * roi_w) for r in line_ratios]

            busbar_ratios = tpl.get("busbar_ratios_mean")
            if cam_id in [2, 3] and busbar_ratios is not None and len(result["roi"]) == 4:
                x1, y1, x2, y2 = result["roi"]
                roi_w = max(1, x2 - x1)
                bx1 = int(busbar_ratios[0] * roi_w)
                bx2 = int(busbar_ratios[1] * roi_w)
                result["busbar"] = [bx1, bx2]

        return result

    def _crop_with_roi(self, img, roi):
        if len(roi) == 2:
            y1, y2 = roi
            return img[y1:y2, :], [0, y1, img.shape[1] - 1, y2]

        x1, y1, x2, y2 = roi
        return img[y1:y2, x1:x2], [x1, y1, x2, y2]

    def _split_by_lines(self, crop, lines):
        lines = sorted(list(set([int(v) for v in lines])))
        strips = []

        for i in range(len(lines) - 1):
            x1 = lines[i]
            x2 = lines[i + 1]
            if x2 - x1 < 5:
                continue
            part = crop[:, x1:x2]
            if part.size > 0:
                strips.append(part)

        return strips

    def _assemble_camera(self, crop, lines, busbar, cam_id):
        strips = self._split_by_lines(crop, lines)

        if cam_id == 1:
            return strips[:6], None

        if cam_id == 4:
            return strips[:6], None

        if cam_id == 2:
            busbar_img = crop[:, busbar[0]:busbar[1]] if busbar is not None else None
            return strips[:5], busbar_img

        if cam_id == 3:
            busbar_img = crop[:, busbar[0]:busbar[1]] if busbar is not None else None
            return strips[-5:], busbar_img

        return strips, None

    def stitch_row(self, parts):
        valid = [p for p in parts if p is not None and p.size > 0]
        if not valid:
            return None

        target_h = max(p.shape[0] for p in valid)
        aligned = [self._pad_to_height(p, target_h) for p in valid]
        return np.hstack(aligned)

    def process_set(self, base_path, set_info):
        set_id = set_info["id"]
        set_name = set_info["name"]

        final_rows = []

        for pos in range(3):
            row_parts = []
            busbar_choice = None
            cam3_cells = []
            cam4_cells = []

            for cam in range(1, 5):
                img_idx = pos * 4 + (cam - 1)
                file_name = f"{set_name}_0_{img_idx}.jpg"
                img_path = os.path.join(base_path, set_id, file_name)
                img = cv2.imread(img_path)

                if img is None:
                    print(f"[WARN] 读取失败: {img_path}")
                    continue

                ann = self._get_annotation_or_auto(set_id, file_name, img, cam)
                crop, roi_used = self._crop_with_roi(img, ann["roi"])
                lines = ann["lines"]
                busbar = ann["busbar"]

                cells, bb = self._assemble_camera(crop, lines, busbar, cam)

                if cam == 1:
                    row_parts.extend(cells[:6])

                elif cam == 2:
                    row_parts.extend(cells[:5])
                    if bb is not None:
                        busbar_choice = bb

                elif cam == 3:
                    if busbar_choice is None and bb is not None:
                        busbar_choice = bb
                    cam3_cells = cells[:5]

                elif cam == 4:
                    cam4_cells = cells[:6]

                # debug
                if self.debug_dir is not None:
                    vis = crop.copy()
                    h, w = vis.shape[:2]

                    for x in lines:
                        if 0 <= x < w:
                            cv2.line(vis, (x, 0), (x, h - 1), (0, 0, 255), 2)

                    if busbar is not None:
                        bx1, bx2 = busbar
                        bx1 = max(0, min(w - 1, bx1))
                        bx2 = max(0, min(w - 1, bx2))
                        cv2.rectangle(vis, (bx1, 0), (bx2, h - 1), (0, 255, 0), 2)

                    debug_path = os.path.join(self.debug_dir, set_id, f"row{pos+1}_cam{cam}_split.jpg")
                    self._save_debug(debug_path, vis)

            if busbar_choice is not None:
                row_parts.append(busbar_choice)

            row_parts.extend(cam3_cells[:5])
            row_parts.extend(cam4_cells[:6])

            row_img = self.stitch_row(row_parts)
            if row_img is not None:
                final_rows.append(row_img)

        if not final_rows:
            return None

        max_w = max(r.shape[1] for r in final_rows)
        final_rows = [self._pad_to_width(r, max_w) for r in final_rows]
        final_img = np.vstack(final_rows)
        return final_img