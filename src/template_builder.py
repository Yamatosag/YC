import numpy as np


def _safe_mean(vals):
    if not vals:
        return None
    return float(np.mean(vals))


def build_camera_templates(annotations):
    grouped = {
        1: {"roi_x1": [], "roi_y1": [], "roi_x2": [], "roi_y2": [], "line_ratios": []},
        2: {"roi_x1": [], "roi_y1": [], "roi_x2": [], "roi_y2": [], "line_ratios": [], "busbar_ratios": []},
        3: {"roi_x1": [], "roi_y1": [], "roi_x2": [], "roi_y2": [], "line_ratios": [], "busbar_ratios": []},
        4: {"roi_x1": [], "roi_y1": [], "roi_x2": [], "roi_y2": [], "line_ratios": []},
    }

    for set_id, items in annotations.items():
        for filename, ann in items.items():
            cam = ann["camera_id"]
            roi = ann["roi"]
            lines = ann["lines"]
            busbar = ann["busbar"]

            if len(roi) == 4:
                x1, y1, x2, y2 = roi
            else:
                # 兼容旧版
                x1, y1, x2, y2 = 0, roi[0], 1, roi[1]

            grouped[cam]["roi_x1"].append(x1)
            grouped[cam]["roi_y1"].append(y1)
            grouped[cam]["roi_x2"].append(x2)
            grouped[cam]["roi_y2"].append(y2)

            roi_w = max(1, x2 - x1)

            if len(lines) >= 2:
                left = min(lines)
                right = max(lines)
                span = max(1, right - left)
                ratios = [(v - left) / span for v in lines]
                grouped[cam]["line_ratios"].append(ratios)

            if cam in [2, 3] and busbar is not None and len(busbar) == 2:
                bx1, bx2 = busbar
                grouped[cam]["busbar_ratios"].append([bx1 / roi_w, bx2 / roi_w])

    templates = {}

    for cam, data in grouped.items():
        tpl = {}

        tpl["roi_mean"] = [
            int(_safe_mean(data["roi_x1"])) if data["roi_x1"] else None,
            int(_safe_mean(data["roi_y1"])) if data["roi_y1"] else None,
            int(_safe_mean(data["roi_x2"])) if data["roi_x2"] else None,
            int(_safe_mean(data["roi_y2"])) if data["roi_y2"] else None,
        ]

        if data["roi_x1"] and data["roi_x2"]:
            widths = [x2 - x1 for x1, x2 in zip(data["roi_x1"], data["roi_x2"])]
            tpl["crop_width_mean"] = int(_safe_mean(widths))

        if data["roi_y1"] and data["roi_y2"]:
            heights = [y2 - y1 for y1, y2 in zip(data["roi_y1"], data["roi_y2"])]
            tpl["crop_height_mean"] = int(_safe_mean(heights))

        if data["line_ratios"]:
            max_len = max(len(r) for r in data["line_ratios"])
            aligned = []
            for r in data["line_ratios"]:
                rr = r[:]
                while len(rr) < max_len:
                    rr.append(rr[-1])
                aligned.append(rr)
            tpl["line_ratios_mean"] = np.mean(np.array(aligned), axis=0).tolist()

        if "busbar_ratios" in data and data["busbar_ratios"]:
            tpl["busbar_ratios_mean"] = np.mean(np.array(data["busbar_ratios"]), axis=0).tolist()

        templates[str(cam)] = tpl

    return templates