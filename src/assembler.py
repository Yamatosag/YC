import cv2
import numpy as np


class Assembler:
    def __init__(self, debug=False):
        self.debug = debug

    # =========================
    # 基础工具：padding
    # =========================
    def pad_to_height(self, img, target_h):
        """
        不拉伸，只在上下做复制边缘 padding
        """
        h, w = img.shape[:2]
        if h == target_h:
            return img

        if h > target_h:
            # 理论上不应出现；保险起见做中心裁剪
            start = (h - target_h) // 2
            return img[start:start + target_h, :]

        pad_top = (target_h - h) // 2
        pad_bottom = target_h - h - pad_top

        return cv2.copyMakeBorder(
            img,
            pad_top,
            pad_bottom,
            0,
            0,
            borderType=cv2.BORDER_REPLICATE
        )

    def pad_to_width(self, img, target_w):
        """
        不拉伸，只在左右做复制边缘 padding
        """
        h, w = img.shape[:2]
        if w == target_w:
            return img

        if w > target_w:
            # 理论上不应出现；保险起见做中心裁剪
            start = (w - target_w) // 2
            return img[:, start:start + target_w]

        pad_left = (target_w - w) // 2
        pad_right = target_w - w - pad_left

        return cv2.copyMakeBorder(
            img,
            0,
            0,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE
        )

    # =========================
    # 映射：图内 row -> 物理行
    # =========================
    def map_image_band_to_physical_row(self, image_index, row_index):
        """
        image_index: 0~11
        row_index: 0(上) / 1(下)

        映射:
        0上->0, 0下->1
        4上->2, 4下->3
        8上->4, 8下->5
        """
        position = image_index // 4
        return position * 2 + row_index

    # =========================
    # Step1: 12张图 -> 6个物理行
    # =========================
    def group_into_physical_rows(self, image_results):
        rows = [
            {
                "row_index": i,
                "cam1": None,
                "cam2": None,
                "cam3": None,
                "cam4": None
            }
            for i in range(6)
        ]

        for res in image_results:
            img_idx = res["image_index"]
            cam_id = res["camera_id"]

            for band in res["row_bands"]:
                r = self.map_image_band_to_physical_row(
                    img_idx,
                    band["row_index_in_image"]
                )
                rows[r][f"cam{cam_id}"] = band

        return rows

    # =========================
    # Step2: 选择 busbar
    # =========================
    def select_best_busbar(self, cam2_band, cam3_band):
        candidates = []

        if cam2_band is not None and cam2_band.get("busbar") is not None:
            candidates.append(("cam2", cam2_band["busbar"]))

        if cam3_band is not None and cam3_band.get("busbar") is not None:
            candidates.append(("cam3", cam3_band["busbar"]))

        if not candidates:
            return None

        best = None
        best_score = -1e9

        for source, bb in candidates:
            score = 0.0

            # detector 提供的 confidence
            score += float(bb.get("confidence", 0.0)) * 10.0

            bbox = bb["bbox"]
            h = bbox["y2"] - bbox["y1"]
            w = bbox["x2"] - bbox["x1"]

            # 高度越完整越好
            score += h * 0.02

            # 宽度适中更好
            score += w * 0.01

            if score > best_score:
                best_score = score
                best = bb

        return best

    # =========================
    # Step3: 组装一行中的对象
    # =========================
    def assemble_row_objects(self, bundle):
        cam1 = bundle["cam1"]
        cam2 = bundle["cam2"]
        cam3 = bundle["cam3"]
        cam4 = bundle["cam4"]

        notes = []
        is_complete = True

        # cam1: 6 cells
        cells_1 = cam1["cells"] if cam1 else []
        if len(cells_1) < 6:
            is_complete = False
            notes.append("cam1 cells < 6")
        cells_1 = cells_1[:6]

        # cam2: 5 cells
        cells_2 = cam2["cells"] if cam2 else []
        if len(cells_2) < 5:
            is_complete = False
            notes.append("cam2 cells < 5")
        cells_2 = cells_2[:5]

        # cam3: 5 cells
        cells_3 = cam3["cells"] if cam3 else []
        if len(cells_3) < 5:
            is_complete = False
            notes.append("cam3 cells < 5")
        cells_3 = cells_3[:5]

        # cam4: 6 cells
        cells_4 = cam4["cells"] if cam4 else []
        if len(cells_4) < 6:
            is_complete = False
            notes.append("cam4 cells < 6")
        cells_4 = cells_4[:6]

        # 只保留一个 busbar
        busbar = self.select_best_busbar(cam2, cam3)
        if busbar is None:
            is_complete = False
            notes.append("busbar missing")

        return {
            "cells_left": cells_1 + cells_2,
            "busbar": busbar,
            "cells_right": cells_3 + cells_4,
            "is_complete": is_complete,
            "notes": notes
        }

    # =========================
    # Step4: 渲染单个物理行
    # =========================
    def render_row(self, assembled):
        parts = []

        for c in assembled["cells_left"]:
            if c is not None and c.get("image") is not None and c["image"].size > 0:
                parts.append(c["image"])

        if assembled["busbar"] is not None:
            bb_img = assembled["busbar"].get("image", None)
            if bb_img is not None and bb_img.size > 0:
                parts.append(bb_img)

        for c in assembled["cells_right"]:
            if c is not None and c.get("image") is not None and c["image"].size > 0:
                parts.append(c["image"])

        if not parts:
            return None

        target_h = max(p.shape[0] for p in parts)
        parts = [self.pad_to_height(p, target_h) for p in parts]

        return np.hstack(parts)

    # =========================
    # Step5: 主入口
    # =========================
    def assemble_set(self, image_results):
        """
        输入:
            image_results: 12张图的 fusion 结果

        输出:
            final_img, debug_info
        """
        physical_rows = self.group_into_physical_rows(image_results)

        stitched_rows = []
        debug_info = []

        for row_bundle in physical_rows:
            assembled = self.assemble_row_objects(row_bundle)
            row_img = self.render_row(assembled)

            if row_img is not None:
                stitched_rows.append(row_img)

            debug_info.append({
                "row_index": row_bundle["row_index"],
                "is_complete": assembled["is_complete"],
                "notes": assembled["notes"]
            })

        if not stitched_rows:
            return None, debug_info

        # 不再 resize，改为左右 padding 到同宽
        max_w = max(r.shape[1] for r in stitched_rows)
        aligned_rows = [self.pad_to_width(r, max_w) for r in stitched_rows]

        final_img = np.vstack(aligned_rows)
        return final_img, debug_info