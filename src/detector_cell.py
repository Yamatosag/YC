import cv2
import numpy as np


class CellDetector:
    """
    在单个 row band 内检测 cell

    输入:
        row_img: 单个 row band 图像
        camera_id: 1/2/3/4
        busbar: busbar detector 的输出结果 or None
        annotation: 来自 annotations.json 的当前图片标注 or None

    输出:
        cells, debug
    """

    def __init__(self, debug=False):
        self.debug = debug

    # =========================
    # 基础工具
    # =========================
    def _preprocess(self, img):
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

    def _crop_bbox_image(self, img, bbox):
        return img[bbox["y1"]:bbox["y2"], bbox["x1"]:bbox["x2"]]

    # =========================
    # 暗缝增强
    # =========================
    def _enhance_seam(self, img):
        gray = self._preprocess(img)
        h, w = gray.shape[:2]

        # 竖向结构核，突出暗竖缝
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (9, max(31, h // 2))
        )

        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        blackhat = cv2.GaussianBlur(blackhat, (5, 5), 0)

        return blackhat

    # =========================
    # seam 局部精修
    # =========================
    def _refine_seam(self, seam_map, x, win=25):
        h, w = seam_map.shape[:2]

        x1 = max(0, x - win)
        x2 = min(w, x + win)

        roi = seam_map[:, x1:x2]
        if roi.size == 0:
            return int(x)

        proj = np.sum(roi, axis=0).astype(np.float32)
        proj = self._smooth_1d(proj, ksize=15)

        offset = int(np.argmax(proj))
        return int(x1 + offset)

    # =========================
    # 自动 seam 检测（fallback）
    # =========================
    def _detect_seams_auto(self, row_img, n_cells):
        """
        在没有 annotation lines 时自动估计内部 seams
        返回的是内部 seams，不含左右边界
        """
        seam_map = self._enhance_seam(row_img)
        h, w = seam_map.shape[:2]

        proj = np.sum(seam_map, axis=0).astype(np.float32)
        proj = self._smooth_1d(proj, ksize=31)

        threshold = proj.max() * 0.20
        peaks = []

        for i in range(1, len(proj) - 1):
            if proj[i] > threshold and proj[i] >= proj[i - 1] and proj[i] >= proj[i + 1]:
                peaks.append((i, proj[i]))

        # 非极大值抑制
        peaks = sorted(peaks, key=lambda x: x[1], reverse=True)
        selected = []
        min_dist = max(35, int(w / (n_cells * 2)))

        for idx, score in peaks:
            if all(abs(idx - s) >= min_dist for s in selected):
                selected.append(idx)

        selected = sorted(selected)

        # 理论内部 seam 数量 = n_cells - 1
        need = n_cells - 1

        if len(selected) >= need:
            return selected[:need]

        # 不够 → 用均匀分布补
        fallback = [int(i * w / n_cells) for i in range(1, n_cells)]
        return fallback

    # =========================
    # 获取期望 cell 数量
    # =========================
    def _get_expected_cells_per_row(self, camera_id):
        if camera_id in [1, 4]:
            return 6
        elif camera_id in [2, 3]:
            return 5
        return 0

    # =========================
    # 取 annotation lines
    # =========================
    def _get_annotation_lines(self, annotation):
        """
        annotation["lines"] 来自整张图 ROI 内坐标。
        当前 row_img 已经是 ROI 内的单行 band，所以 x 坐标仍可直接用。
        """
        if annotation is None:
            return None

        lines = annotation.get("lines", None)
        if lines is None:
            return None

        if not isinstance(lines, list) or len(lines) == 0:
            return None

        return [int(x) for x in lines]

    # =========================
    # 构建初始 seam
    # =========================
    def _build_initial_seams(self, row_img, camera_id, annotation):
        """
        返回内部 seams（不含左右边界）
        """
        n_cells = self._get_expected_cells_per_row(camera_id)

        manual_lines = self._get_annotation_lines(annotation)
        if manual_lines is not None:
            # annotation 里的 lines 是全 ROI 内的竖线位置
            # 这里默认把它们作为内部 seam 先验
            seams = sorted(manual_lines)
        else:
            seams = self._detect_seams_auto(row_img, n_cells)

        return seams

    # =========================
    # 用 busbar 修正边界范围
    # =========================
    def _get_valid_cell_region(self, row_img, camera_id, busbar):
        """
        返回 cell 允许存在的 x 范围 [valid_x1, valid_x2]
        """
        h, w = row_img.shape[:2]
        valid_x1 = 0
        valid_x2 = w

        if busbar is not None:
            bb = busbar["bbox"]
            bx1 = int(bb["x1"])
            bx2 = int(bb["x2"])

            if camera_id == 2:
                # cell 只能在 busbar 左侧
                valid_x2 = min(valid_x2, bx1)

            elif camera_id == 3:
                # cell 只能在 busbar 右侧
                valid_x1 = max(valid_x1, bx2)

        return valid_x1, valid_x2

    # =========================
    # seam 精修 + busbar 约束
    # =========================
    def _refine_and_clip_seams(self, row_img, camera_id, seams, busbar):
        seam_map = self._enhance_seam(row_img)
        h, w = seam_map.shape[:2]

        refined = []
        for x in seams:
            x_ref = self._refine_seam(seam_map, int(x))
            refined.append(x_ref)

        refined = sorted(list(set(refined)))

        valid_x1, valid_x2 = self._get_valid_cell_region(row_img, camera_id, busbar)

        # 只保留有效 cell 区间内的内部 seams
        refined = [x for x in refined if valid_x1 < x < valid_x2]

        return refined, seam_map, valid_x1, valid_x2

    # =========================
    # 构建边界
    # =========================
    def _build_boundaries(self, valid_x1, valid_x2, seams):
        boundaries = [int(valid_x1)] + sorted([int(x) for x in seams]) + [int(valid_x2)]
        boundaries = sorted(list(dict.fromkeys(boundaries)))  # 去重且有序
        return boundaries

    # =========================
    # 由边界生成候选 cells
    # =========================
    def _build_candidate_cells(self, row_img, boundaries):
        h, w = row_img.shape[:2]
        cells = []

        for i in range(len(boundaries) - 1):
            x1 = int(boundaries[i])
            x2 = int(boundaries[i + 1])

            if x2 - x1 < 8:
                continue

            bbox = {
                "x1": x1,
                "y1": 0,
                "x2": x2,
                "y2": h
            }

            cell_img = self._crop_bbox_image(row_img, bbox)

            cells.append({
                "cell_index_in_row": len(cells),
                "bbox": bbox,
                "width": int(x2 - x1),
                "height": int(h),
                "center": [int((x1 + x2) / 2), int(h / 2)],
                "confidence": 1.0,
                "image": cell_img
            })

        return cells

    # =========================
    # 宽度统计
    # =========================
    def _compute_reference_width(self, cells):
        if not cells:
            return None

        widths = [c["width"] for c in cells if c["width"] > 0]
        if not widths:
            return None

        # 优先用前3个的中位数；不够则用全部中位数
        if len(widths) >= 3:
            ref = float(np.median(widths[:3]))
        else:
            ref = float(np.median(widths))

        return ref

    # =========================
    # 剔除残片
    # =========================
    def _filter_incomplete_cells(self, cells, ref_width, min_ratio=0.60):
        if ref_width is None or len(cells) == 0:
            return cells, []

        kept = []
        removed = []

        for c in cells:
            if c["width"] < ref_width * min_ratio:
                c["confidence"] *= 0.2
                removed.append(("too_narrow", c))
            else:
                kept.append(c)

        return kept, removed

    # =========================
    # 标记/修正粘连块
    # =========================
    def _handle_oversized_cells(self, cells, ref_width, busbar, camera_id, max_ratio=1.60):
        """
        若某个 cell 过宽，可能是粘连块
        初版策略：
        - 先尝试用 busbar 边界截断
        - 若仍过宽，仅降低 confidence，不立即拆分
        """
        if ref_width is None:
            return cells, []

        notes = []

        for c in cells:
            bw = c["width"]
            if bw <= ref_width * max_ratio:
                continue

            bbox = c["bbox"]

            # 若有 busbar，优先按 busbar 边界修正
            if busbar is not None:
                bb = busbar["bbox"]
                bx1, bx2 = bb["x1"], bb["x2"]

                if camera_id == 2:
                    # busbar 在右边，cell 不得跨入 bx1
                    if bbox["x2"] > bx1:
                        bbox["x2"] = max(bbox["x1"] + 1, bx1)
                        c["width"] = bbox["x2"] - bbox["x1"]
                        c["center"] = [int((bbox["x1"] + bbox["x2"]) / 2), c["center"][1]]
                        c["image"] = c["image"][:, :c["width"]]
                        notes.append(("trimmed_by_busbar", c["cell_index_in_row"]))

                elif camera_id == 3:
                    # busbar 在左边，cell 不得跨入 bx2
                    if bbox["x1"] < bx2:
                        shift = bx2 - bbox["x1"]
                        bbox["x1"] = min(bbox["x2"] - 1, bx2)
                        c["width"] = bbox["x2"] - bbox["x1"]
                        c["center"] = [int((bbox["x1"] + bbox["x2"]) / 2), c["center"][1]]
                        c["image"] = c["image"][:, shift:]
                        notes.append(("trimmed_by_busbar", c["cell_index_in_row"]))

            # 修正后仍过宽，则仅降置信度并记录
            if c["width"] > ref_width * max_ratio:
                c["confidence"] *= 0.4
                notes.append(("oversized", c["cell_index_in_row"]))

        return cells, notes

    # =========================
    # 重新编号
    # =========================
    def _reindex_cells(self, cells):
        for i, c in enumerate(cells):
            c["cell_index_in_row"] = i
        return cells

    # =========================
    # 主接口
    # =========================
    def detect(self, row_img, camera_id, busbar=None, annotation=None):
        """
        返回:
            cells, debug
        """
        h, w = row_img.shape[:2]
        n_cells = self._get_expected_cells_per_row(camera_id)

        # 1. 初始 seam（优先 annotation）
        seams = self._build_initial_seams(row_img, camera_id, annotation)

        # 2. 局部精修 + busbar 约束
        seams, seam_map, valid_x1, valid_x2 = self._refine_and_clip_seams(
            row_img, camera_id, seams, busbar
        )

        # 3. 构建边界
        boundaries = self._build_boundaries(valid_x1, valid_x2, seams)

        # 4. 生成候选 cells
        cells = self._build_candidate_cells(row_img, boundaries)

        # 5. 用前三个/全部中位数估计参考宽度
        ref_width = self._compute_reference_width(cells)

        # 6. 剔除残片（半块、小碎块）
        cells, removed_notes = self._filter_incomplete_cells(cells, ref_width, min_ratio=0.60)

        # 7. 处理过宽粘连块
        cells, oversized_notes = self._handle_oversized_cells(
            cells, ref_width, busbar, camera_id, max_ratio=1.60
        )

        # 8. 二次残片过滤（有些被 busbar 截断后可能变成残片）
        cells, removed_notes_2 = self._filter_incomplete_cells(cells, ref_width, min_ratio=0.60)

        # 9. 重新编号
        cells = self._reindex_cells(cells)

        # 10. 若数量仍过多，优先保留宽度更接近 ref_width 的前 n_cells 个
        if ref_width is not None and len(cells) > n_cells:
            scored = []
            for c in cells:
                err = abs(c["width"] - ref_width)
                scored.append((err, c))
            scored = sorted(scored, key=lambda x: x[0])
            cells = [c for _, c in scored[:n_cells]]
            cells = sorted(cells, key=lambda c: c["bbox"]["x1"])
            cells = self._reindex_cells(cells)

        # 11. debug
        debug = None
        if self.debug:
            vis = row_img.copy()

            # seam 候选/最终线
            for x in seams:
                cv2.line(vis, (int(x), 0), (int(x), h - 1), (255, 0, 0), 1)

            # 有效区域边界
            cv2.line(vis, (int(valid_x1), 0), (int(valid_x1), h - 1), (0, 255, 255), 2)
            cv2.line(vis, (int(valid_x2), 0), (int(valid_x2), h - 1), (0, 255, 255), 2)

            # busbar
            if busbar is not None:
                bb = busbar["bbox"]
                cv2.rectangle(vis, (bb["x1"], bb["y1"]), (bb["x2"], bb["y2"]), (0, 255, 0), 2)

            # cells
            for c in cells:
                x1 = c["bbox"]["x1"]
                x2 = c["bbox"]["x2"]
                cv2.rectangle(vis, (x1, 0), (x2, h - 1), (0, 0, 255), 2)
                cv2.putText(
                    vis,
                    f"{c['cell_index_in_row']}|{c['width']}",
                    (x1 + 5, min(30, h - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

            notes = {
                "removed": removed_notes + removed_notes_2,
                "oversized": oversized_notes,
                "ref_width": ref_width,
                "num_cells": len(cells),
                "expected": n_cells
            }

            debug = {
                "debug_vis": vis,
                "seams": seams,
                "boundaries": boundaries,
                "valid_region": [valid_x1, valid_x2],
                "notes": notes
            }

        return cells, debug