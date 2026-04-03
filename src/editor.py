import cv2
import copy


class AnnotationEditor:
    def __init__(self):
        self.image = None
        self.display = None
        self.window_name = "editor"

        self.lines = []          # ROI 内坐标
        self.roi = [0, 0, 0, 0]  # [x1, y1, x2, y2]
        self.busbar = None       # ROI 内坐标 [bx1, bx2]

        self.drag_idx = None
        self.selected_idx = None
        self.auto_result = None

    def _nearest_line_idx(self, x_roi, thresh=12):
        if not self.lines:
            return None
        dists = [abs(x_roi - lx) for lx in self.lines]
        idx = int(min(range(len(dists)), key=lambda i: dists[i]))
        return idx if dists[idx] <= thresh else None

    def _clamp_roi(self):
        h, w = self.image.shape[:2]
        x1, y1, x2, y2 = self.roi

        x1 = max(0, min(w - 2, x1))
        x2 = max(x1 + 1, min(w - 1, x2))
        y1 = max(0, min(h - 2, y1))
        y2 = max(y1 + 1, min(h - 1, y2))

        self.roi = [x1, y1, x2, y2]

    def _clamp_lines_and_busbar(self):
        x1, y1, x2, y2 = self.roi
        roi_w = max(1, x2 - x1)

        self.lines = [max(0, min(roi_w - 1, int(v))) for v in self.lines]
        self.lines = sorted(list(set(self.lines)))

        if self.busbar is not None:
            bx1, bx2 = self.busbar
            bx1 = max(0, min(roi_w - 1, int(bx1)))
            bx2 = max(0, min(roi_w - 1, int(bx2)))
            if bx1 > bx2:
                bx1, bx2 = bx2, bx1
            self.busbar = [bx1, bx2]

    def _draw(self):
        canvas = self.image.copy()
        x1, y1, x2, y2 = self.roi
        self._clamp_roi()
        self._clamp_lines_and_busbar()

        # ROI框
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 2)

        # busbar 绿色框
        if self.busbar is not None:
            bx1, bx2 = self.busbar
            cv2.rectangle(canvas, (x1 + bx1, y1), (x1 + bx2, y2), (0, 255, 0), 2)

        # 红线
        for i, lx in enumerate(self.lines):
            gx = x1 + lx
            color = (0, 0, 255)
            thickness = 2
            if i == self.selected_idx:
                color = (0, 255, 255)
                thickness = 3
            cv2.line(canvas, (gx, y1), (gx, y2), color, thickness)

        text1 = "drag line | dblclick add | right click delete | s save | r reset | q quit"
        text2 = "[ ] top/bottom expand | - = top/bottom shrink | j/l left ROI | u/o right ROI"
        text3 = "select line + b: busbar left | select line + n: busbar right"

        cv2.putText(canvas, text1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(canvas, text2, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(canvas, text3, (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        self.display = canvas

    def _mouse_cb(self, event, x, y, flags, param):
        x1, y1, x2, y2 = self.roi

        if not (x1 <= x <= x2 and y1 <= y <= y2):
            if event == cv2.EVENT_LBUTTONUP:
                self.drag_idx = None
            return

        x_roi = x - x1

        if event == cv2.EVENT_LBUTTONDOWN:
            idx = self._nearest_line_idx(x_roi)
            self.selected_idx = idx
            self.drag_idx = idx

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag_idx is not None:
                self.lines[self.drag_idx] = int(x_roi)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drag_idx = None

        elif event == cv2.EVENT_LBUTTONDBLCLK:
            self.lines.append(int(x_roi))
            self.lines = sorted(list(set(self.lines)))

        elif event == cv2.EVENT_RBUTTONDOWN:
            idx = self._nearest_line_idx(x_roi)
            if idx is not None:
                self.lines.pop(idx)
                self.selected_idx = None

    def edit_image(self, image, auto_result, window_name="editor"):
        self.window_name = window_name
        self.image = image
        self.auto_result = copy.deepcopy(auto_result)

        h, w = image.shape[:2]

        if len(auto_result["roi"]) == 2:
            self.roi = [0, auto_result["roi"][0], w - 1, auto_result["roi"][1]]
        else:
            self.roi = copy.deepcopy(auto_result["roi"])

        self.lines = copy.deepcopy(auto_result["lines"])
        self.busbar = copy.deepcopy(auto_result["busbar"])

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_cb)

        while True:
            self._draw()
            cv2.imshow(self.window_name, self.display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("q"):
                cv2.destroyWindow(self.window_name)
                return auto_result

            elif key == ord("s"):
                cv2.destroyWindow(self.window_name)
                return {
                    "roi": [int(v) for v in self.roi],
                    "lines": sorted([int(v) for v in self.lines]),
                    "busbar": self.busbar
                }

            elif key == ord("r"):
                if len(self.auto_result["roi"]) == 2:
                    self.roi = [0, self.auto_result["roi"][0], w - 1, self.auto_result["roi"][1]]
                else:
                    self.roi = copy.deepcopy(self.auto_result["roi"])
                self.lines = copy.deepcopy(self.auto_result["lines"])
                self.busbar = copy.deepcopy(self.auto_result["busbar"])
                self.selected_idx = None
                self.drag_idx = None

            # ROI上下调整
            elif key == ord("["):
                self.roi[1] = max(0, self.roi[1] - 2)
                self.roi[3] = min(h - 1, self.roi[3] + 2)

            elif key == ord("]"):
                self.roi[1] = min(self.roi[3] - 5, self.roi[1] + 2)
                self.roi[3] = max(self.roi[1] + 5, self.roi[3] - 2)

            elif key == ord("-"):
                self.roi[1] = min(self.roi[3] - 5, self.roi[1] + 2)

            elif key == ord("="):
                self.roi[3] = max(self.roi[1] + 5, self.roi[3] - 2)

            # ROI左右调整
            elif key == ord("j"):
                self.roi[0] = max(0, self.roi[0] - 2)

            elif key == ord("l"):
                self.roi[0] = min(self.roi[2] - 5, self.roi[0] + 2)

            elif key == ord("u"):
                self.roi[2] = max(self.roi[0] + 5, self.roi[2] - 2)

            elif key == ord("o"):
                self.roi[2] = min(w - 1, self.roi[2] + 2)

            # busbar设置
            elif key == ord("b"):
                if self.selected_idx is not None:
                    x = self.lines[self.selected_idx]
                    if self.busbar is None:
                        self.busbar = [x, x + 10]
                    else:
                        self.busbar[0] = x

            elif key == ord("n"):
                if self.selected_idx is not None:
                    x = self.lines[self.selected_idx]
                    if self.busbar is None:
                        self.busbar = [x - 10, x]
                    else:
                        self.busbar[1] = x
                        if self.busbar[0] > self.busbar[1]:
                            self.busbar = [self.busbar[1], self.busbar[0]]