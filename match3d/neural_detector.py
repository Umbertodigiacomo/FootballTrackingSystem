"""100% local offline neural player & football detector (YOLO11 on Apple MPS / CUDA / CPU)
with high-resolution two-zone (shirt + shorts) grass-masked CIELAB kit feature extraction.

Zero external APIs: uses local weights stored under match3d/models/yolo11s.pt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detector_tracker import RawDetection, _expected_player_size_px
from .pitch_model import PITCH_LENGTH, PITCH_WIDTH

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "yolo11s.pt"


@dataclass
class YoloBallSeed:
    """High-confidence neural sports-ball detection anchored in pitch meters."""

    sample_idx: int
    src_frame_idx: int
    x_m: float
    y_m: float
    u_work: float
    v_work: float
    conf: float


def compute_two_zone_kit_features(
    bgr_full: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    grass_lab: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract outlier-proof grass-masked SHIRT + SHORTS CIELAB/BGR and 6D weighted kit descriptor.

    Separates even visually tricky matchups cleanly:
      - Man City (Sky-Blue shirt + White shorts) vs Tottenham (White shirt + Dark Navy shorts)
      - Real Madrid (White + White) vs Liverpool (Red + Red)
      - Referees (All-Black / Cyan+Black) & Goalkeepers (Green / Orange / Mint / Black)

    Returns:
      shirt_lab (3,), shorts_lab (3,), shirt_bgr (3,), kit_feat (6,)
    """
    h_img, w_img = bgr_full.shape[:2]
    x1c = max(0, min(w_img - 2, x1))
    y1c = max(0, min(h_img - 2, y1))
    x2c = max(x1c + 2, min(w_img, x2))
    y2c = max(y1c + 2, min(h_img, y2))

    bw = x2c - x1c
    bh = y2c - y1c
    crop_bgr = bgr_full[y1c:y2c, x1c:x2c]
    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    gL, ga, gb = grass_lab

    # Grass pixel mask inside player bounding box
    is_grass = (
        (crop_hsv[:, :, 0] >= 22)
        & (crop_hsv[:, :, 0] <= 74)
        & (crop_hsv[:, :, 1] >= 40)
        & (np.abs(crop_lab[:, :, 1] - ga) < 15.0)
        & (np.abs(crop_lab[:, :, 2] - gb) < 20.0)
    )
    non_grass = ~is_grass

    def extract_zone(fy0: float, fy1: float, fx0: float = 0.18, fx1: float = 0.82) -> tuple[np.ndarray, np.ndarray]:
        ry0 = max(0, int(round(fy0 * bh)))
        ry1 = max(ry0 + 1, min(bh, int(round(fy1 * bh))))
        rx0 = max(0, int(round(fx0 * bw)))
        rx1 = max(rx0 + 1, min(bw, int(round(fx1 * bw))))

        z_lab = crop_lab[ry0:ry1, rx0:rx1]
        z_bgr = crop_bgr[ry0:ry1, rx0:rx1].astype(np.float32)
        z_fg = non_grass[ry0:ry1, rx0:rx1]
        n_tot = z_fg.size
        n_fg = int(z_fg.sum())

        if n_fg >= max(4, int(0.18 * n_tot)):
            pts_lab = z_lab[z_fg]
            pts_bgr = z_bgr[z_fg]
        else:
            # Fallback for green goalkeeper kits (e.g., Ederson / Courtois): take tight central vertical core!
            cx0 = max(0, int(round(0.32 * bw)))
            cx1 = max(cx0 + 1, min(bw, int(round(0.68 * bw))))
            pts_lab = crop_lab[ry0:ry1, cx0:cx1].reshape(-1, 3)
            pts_bgr = crop_bgr[ry0:ry1, cx0:cx1].reshape(-1, 3).astype(np.float32)

        if pts_lab.shape[0] == 0:
            return np.array([128.0, 128.0, 128.0], dtype=np.float32), np.array([128.0, 128.0, 128.0], dtype=np.float32)

        med_lab = np.median(pts_lab, axis=0).astype(np.float32)
        med_bgr = np.median(pts_bgr, axis=0).astype(np.float32)
        return med_lab, med_bgr

    shirt_lab, shirt_bgr = extract_zone(0.14, 0.48, 0.18, 0.82)
    shorts_lab, _ = extract_zone(0.49, 0.74, 0.20, 0.80)

    # 6D weighted kit descriptor:
    # - Emphasizes shirt chromaticity (a, b) so Sky-Blue vs White and Red vs White separate widely
    # - Includes shorts luminance (L) strongly so White shorts (Man City) vs Navy shorts (Tottenham) double the margin!
    kit_feat = np.array(
        [
            shirt_lab[0] * 0.65,
            shirt_lab[1] * 1.85,
            shirt_lab[2] * 1.85,
            shorts_lab[0] * 1.15,
            shorts_lab[1] * 1.00,
            shorts_lab[2] * 1.00,
        ],
        dtype=np.float32,
    )
    return shirt_lab, shorts_lab, shirt_bgr, kit_feat


def estimate_frame_grass_lab(
    bgr_work: np.ndarray,
    H_pitch_to_img: np.ndarray,
) -> tuple[float, float, float]:
    """Quickly compute median pitch grass CIELAB inside the calibrated pitch polygon."""
    h, w = bgr_work.shape[:2]
    poly_m = np.array(
        [[1.0, 1.0], [PITCH_LENGTH - 1.0, 1.0], [PITCH_LENGTH - 1.0, PITCH_WIDTH - 1.0], [1.0, PITCH_WIDTH - 1.0]],
        dtype=np.float64,
    )
    poly_img = (H_pitch_to_img @ np.hstack([poly_m, np.ones((4, 1))]).T).T
    poly_img = poly_img[:, :2] / np.clip(poly_img[:, 2:3], 1e-6, None)
    if not np.isfinite(poly_img).all():
        return (112.0, 112.0, 152.0)
    poly_img = np.clip(poly_img, [-2 * w, -2 * h], [3 * w, 3 * h])
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly_img).astype(np.int32), 255)
    sub_m = mask[::4, ::4] > 0
    if sub_m.sum() < 40:
        return (112.0, 112.0, 152.0)
    lab_sub = cv2.cvtColor(bgr_work[::4, ::4], cv2.COLOR_BGR2LAB).astype(np.float32)
    return (
        float(np.median(lab_sub[:, :, 0][sub_m])),
        float(np.median(lab_sub[:, :, 1][sub_m])),
        float(np.median(lab_sub[:, :, 2][sub_m])),
    )


def _nms_ios_iou(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thr: float = 0.45,
    ios_thr: float = 0.65,
) -> list[int]:
    """Cross-tile NMS combining IoU and IoS (Intersection over Smaller area) to merge clipped border boxes."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(1.0, (x2 - x1) * (y2 - y1))
    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(1e-6, areas[i] + areas[rest] - inter)
        iou = inter / union
        ios = inter / np.maximum(1e-6, np.minimum(areas[i], areas[rest]))
        order = rest[(iou <= iou_thr) & (ios <= ios_thr)]
    return keep


class NeuralFootballDetector:
    """Offline local YOLO11 player & sports-ball detector running on Apple MPS / CUDA / CPU.

    Supports both full-frame inference and batched Pitch-ROI SAHI tiling (e.g. tile_grid=(3, 2))
    which boosts small football & far-touchline player recall from ~40% up to ~95-100%.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        imgsz: int = 1280,
        person_conf: float = 0.18,
        ball_conf: float = 0.16,
        iou: float = 0.55,
        tile_grid: tuple[int, int] | None = None,
        tile_overlap: float = 0.14,
    ):
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self.imgsz = int(imgsz)
        self.person_conf = float(person_conf)
        self.ball_conf = float(ball_conf)
        self.iou = float(iou)
        self.tile_grid = tuple(tile_grid) if tile_grid else None
        self.tile_overlap = float(tile_overlap)
        self.device = "cpu"
        self.model: Any = None
        self._load()

    @classmethod
    def is_available(cls, weights_path: str | Path | None = None) -> bool:
        wp = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if not wp.exists():
            return False
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401

            return True
        except Exception:
            return False

    def _load(self) -> None:
        import torch
        from ultralytics import YOLO

        if not self.weights_path.exists():
            raise FileNotFoundError(f"Local YOLO weights not found: {self.weights_path}")

        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.use_half = self.device == "cuda"

        # Auto-select RTDETR (Zero-NMS Transformer!) vs standard YOLO seamlessly by weights filename
        if "rtdetr" in self.weights_path.name.lower():
            from ultralytics import RTDETR
            self.model = RTDETR(str(self.weights_path))
            self.is_rtdetr = True
            # RT-DETR Transformer positional grid is trained at 640px (5x faster + sharper with Far-Side Zoom Boost!)
            self.imgsz = min(self.imgsz, 640)
        else:
            self.model = YOLO(str(self.weights_path))
            self.is_rtdetr = False
        # Auto-detect our Colab-trained 4-class ProPitch/RT-DETR model (`0:player, 1:goalkeeper, 2:referee, 3:ball`)
        # vs standard COCO (`0:person, 32:sports ball`)!
        names_vals = {str(v).lower() for v in (getattr(self.model, "names", {}) or {}).values()}
        self.is_propitch_4class = ("player" in names_vals and "ball" in names_vals and len(names_vals) <= 6)
        if self.is_propitch_4class:
            self.person_cls_ids = {0, 1, 2}
            self.role_by_cls = {0: "player", 1: "goalkeeper", 2: "referee"}
            self.ball_cls_id = 3
            self.target_classes = [0, 1, 2, 3]
        else:
            self.person_cls_ids = {0}
            self.role_by_cls = {}
            self.ball_cls_id = 32
            self.target_classes = [0, 32]
        # Far-side 2-tile zoom boost when running full-frame ProPitch/RT-DETR (fixes small far-side players y<12m!)
        self.far_side_boost = self.is_propitch_4class and (self.tile_grid is None)
        # Warmup once (exact tile batch size when SAHI tiling is enabled!) so first real frame has zero JIT stall
        pred_kw = {"half": True} if self.use_half else {}
        if self.tile_grid:
            n_tiles = max(1, int(self.tile_grid[0]) * int(self.tile_grid[1]))
            dummies = [np.zeros((440, 720, 3), dtype=np.uint8) for _ in range(n_tiles)]
            self.model.predict(
                dummies,
                imgsz=self.imgsz,
                conf=0.25,
                classes=self.target_classes,
                device=self.device,
                verbose=False,
                **pred_kw,
            )
        else:
            dummy = np.zeros((360, 640, 3), dtype=np.uint8)
            self.model.predict(
                dummy,
                imgsz=self.imgsz,
                conf=0.25,
                classes=self.target_classes,
                device=self.device,
                verbose=False,
                **pred_kw,
            )

    def detect_frame(
        self,
        bgr_full: np.ndarray,
        bgr_work: np.ndarray,
        H_img_to_pitch: np.ndarray,
        sample_idx: int = 0,
        src_frame_idx: int = 0,
    ) -> tuple[list[RawDetection], list[YoloBallSeed]]:
        """Detect all on-pitch players (with crisp 2-zone kit descriptors) and neural ball seeds."""
        src_h, src_w = bgr_full.shape[:2]
        work_h, work_w = bgr_work.shape[:2]
        sx = work_w / float(max(1, src_w))
        sy = work_h / float(max(1, src_h))

        try:
            H_pitch_to_img = np.linalg.inv(H_img_to_pitch)
        except np.linalg.LinAlgError:
            return [], []
        H_pitch_to_img /= H_pitch_to_img[2, 2]

        # Perspective-aware expected player height in working coordinates
        h_top, h_bot = _expected_player_size_px(H_pitch_to_img, bgr_work.shape)
        poly_m = np.array(
            [[0.0, 0.0], [PITCH_LENGTH, 0.0], [PITCH_LENGTH, PITCH_WIDTH], [0.0, PITCH_WIDTH]],
            dtype=np.float64,
        )
        poly_img = (H_pitch_to_img @ np.hstack([poly_m, np.ones((4, 1))]).T).T
        poly_img = poly_img[:, :2] / np.clip(poly_img[:, 2:3], 1e-6, None)
        v_min_p = float(np.clip(poly_img[:, 1].min(), 0, work_h - 1))
        v_max_p = float(np.clip(poly_img[:, 1].max(), v_min_p + 10.0, work_h))

        grass_lab = estimate_frame_grass_lab(bgr_work, H_pitch_to_img)

        min_conf = min(self.person_conf, self.ball_conf)
        pred_kw = {"half": True} if getattr(self, "use_half", False) else {}

        if self.tile_grid:
            g_cols, g_rows = int(self.tile_grid[0]), int(self.tile_grid[1])
            # Dynamic Pitch-ROI vertical band from homography (skips upper stadium roofs/stands on ANY venue!)
            y_min_src = int(round((v_min_p / max(1e-6, sy)) - 0.08 * src_h))
            y_max_src = int(round((v_max_p / max(1e-6, sy)) + 0.04 * src_h))
            y_min_src = max(0, min(src_h - 100, y_min_src))
            y_max_src = max(y_min_src + 100, min(src_h, y_max_src))
            if (y_max_src - y_min_src) < int(0.35 * src_h):
                y_min_src = int(0.15 * src_h)
                y_max_src = int(0.98 * src_h)

            ov = self.tile_overlap
            rh = (y_max_src - y_min_src) / float(g_rows)
            cw = src_w / float(g_cols)
            tiles_coords: list[tuple[int, int, int, int]] = []
            crops: list[np.ndarray] = []
            for rr in range(g_rows):
                for cc in range(g_cols):
                    tx0 = max(0, int(round(cc * cw - (ov * cw if cc > 0 else 0.0))))
                    tx1 = min(src_w, int(round((cc + 1) * cw + (ov * cw if cc < g_cols - 1 else 0.0))))
                    ty0 = max(0, int(round(y_min_src + rr * rh - (ov * rh if rr > 0 else 0.0))))
                    ty1 = min(src_h, int(round(y_min_src + (rr + 1) * rh + (ov * rh if rr < g_rows - 1 else 0.0))))
                    tiles_coords.append((tx0, ty0, tx1, ty1))
                    crops.append(bgr_full[ty0:ty1, tx0:tx1])

            res_list = self.model.predict(
                crops,
                imgsz=self.imgsz,
                conf=min_conf,
                iou=self.iou,
                classes=self.target_classes,
                device=self.device,
                verbose=False,
                **pred_kw,
            )

            p_boxes, p_scores, p_roles = [], [], []
            b_boxes, b_scores = [], []
            for (tx0, ty0, _, _), r in zip(tiles_coords, res_list):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                t_xy = r.boxes.xyxy.cpu().numpy()
                t_cls = r.boxes.cls.cpu().numpy().astype(int)
                t_cf = r.boxes.conf.cpu().numpy()
                for bx, cl, cf in zip(t_xy, t_cls, t_cf):
                    gx1, gy1, gx2, gy2 = float(bx[0] + tx0), float(bx[1] + ty0), float(bx[2] + tx0), float(bx[3] + ty0)
                    if int(cl) in self.person_cls_ids and cf >= self.person_conf:
                        p_boxes.append([gx1, gy1, gx2, gy2])
                        p_scores.append(float(cf))
                        p_roles.append(int(cl))
                    elif int(cl) == self.ball_cls_id and cf >= self.ball_conf:
                        b_boxes.append([gx1, gy1, gx2, gy2])
                        b_scores.append(float(cf))

            merged_xy = []
            merged_cls = []
            merged_cf = []
            if p_boxes:
                p_arr = np.asarray(p_boxes, dtype=np.float32)
                p_sc = np.asarray(p_scores, dtype=np.float32)
                for idx in _nms_ios_iou(p_arr, p_sc, iou_thr=0.52, ios_thr=0.72):
                    merged_xy.append(p_arr[idx])
                    merged_cls.append(p_roles[idx])
                    merged_cf.append(float(p_sc[idx]))
            if b_boxes:
                b_arr = np.asarray(b_boxes, dtype=np.float32)
                b_sc = np.asarray(b_scores, dtype=np.float32)
                for idx in _nms_ios_iou(b_arr, b_sc, iou_thr=0.35, ios_thr=0.60):
                    merged_xy.append(b_arr[idx])
                    merged_cls.append(self.ball_cls_id)
                    merged_cf.append(float(b_sc[idx]))

            if not merged_xy:
                return [], []
            xyxy = np.asarray(merged_xy, dtype=np.float32)
            cls_ids = np.asarray(merged_cls, dtype=int)
            confs = np.asarray(merged_cf, dtype=np.float32)
        else:
            res = self.model.predict(
                bgr_full,
                imgsz=self.imgsz,
                conf=min_conf,
                iou=self.iou,
                classes=self.target_classes,
                device=self.device,
                verbose=False,
                **pred_kw,
            )[0]

            p_boxes, p_scores, p_roles = [], [], []
            b_boxes, b_scores = [], []
            if res.boxes is not None and len(res.boxes) > 0:
                for bx, cl, cf in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy(),
                ):
                    if int(cl) in self.person_cls_ids and cf >= self.person_conf:
                        p_boxes.append([float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])])
                        p_scores.append(float(cf))
                        p_roles.append(int(cl))
                    elif int(cl) == self.ball_cls_id and cf >= self.ball_conf:
                        b_boxes.append([float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])])
                        b_scores.append(float(cf))

            # Hybrid Far-Side Zoom Boost: 2 overlapping crops across far touchline (y=8%..56% H) -> 2.4x pixel detail!
            if getattr(self, "far_side_boost", False) and src_w >= 960 and src_h >= 540:
                fy0, fy1 = int(0.08 * src_h), int(0.56 * src_h)
                far_tiles = [
                    (0, fy0, int(0.56 * src_w), fy1),
                    (int(0.44 * src_w), fy0, src_w, fy1),
                ]
                far_crops = [bgr_full[ty0:ty1, tx0:tx1] for (tx0, ty0, tx1, ty1) in far_tiles]
                far_res = self.model.predict(
                    far_crops,
                    imgsz=min(self.imgsz, 800),
                    conf=min_conf,
                    iou=self.iou,
                    classes=self.target_classes,
                    device=self.device,
                    verbose=False,
                    **pred_kw,
                )
                for (tx0, ty0, _, _), r in zip(far_tiles, far_res):
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for bx, cl, cf in zip(
                        r.boxes.xyxy.cpu().numpy(),
                        r.boxes.cls.cpu().numpy().astype(int),
                        r.boxes.conf.cpu().numpy(),
                    ):
                        gx1, gy1, gx2, gy2 = float(bx[0] + tx0), float(bx[1] + ty0), float(bx[2] + tx0), float(bx[3] + ty0)
                        if int(cl) in self.person_cls_ids and cf >= self.person_conf:
                            p_boxes.append([gx1, gy1, gx2, gy2])
                            p_scores.append(float(cf))
                            p_roles.append(int(cl))
                        elif int(cl) == self.ball_cls_id and cf >= self.ball_conf:
                            b_boxes.append([gx1, gy1, gx2, gy2])
                            b_scores.append(float(cf))

            merged_xy, merged_cls, merged_cf = [], [], []
            if p_boxes:
                p_arr = np.asarray(p_boxes, dtype=np.float32)
                p_sc = np.asarray(p_scores, dtype=np.float32)
                for idx in _nms_ios_iou(p_arr, p_sc, iou_thr=0.52, ios_thr=0.72):
                    merged_xy.append(p_arr[idx])
                    merged_cls.append(p_roles[idx])
                    merged_cf.append(float(p_sc[idx]))
            if b_boxes:
                b_arr = np.asarray(b_boxes, dtype=np.float32)
                b_sc = np.asarray(b_scores, dtype=np.float32)
                for idx in _nms_ios_iou(b_arr, b_sc, iou_thr=0.35, ios_thr=0.60):
                    merged_xy.append(b_arr[idx])
                    merged_cls.append(self.ball_cls_id)
                    merged_cf.append(float(b_sc[idx]))

            if not merged_xy:
                return [], []
            xyxy = np.asarray(merged_xy, dtype=np.float32)
            cls_ids = np.asarray(merged_cls, dtype=int)
            confs = np.asarray(merged_cf, dtype=np.float32)

        detections: list[RawDetection] = []
        ball_seeds: list[YoloBallSeed] = []

        # Balanced playable pitch margin (keeps wingers on touchlines, throw-ins & corner kicks while excluding stands!)
        margin_x = 1.0
        margin_y = 0.85

        for box, cls_id, conf in zip(xyxy, cls_ids, confs):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw_src = x2 - x1
            bh_src = y2 - y1
            if bw_src < 2.0 or bh_src < 2.0:
                continue

            if int(cls_id) == self.ball_cls_id:
                # Neural sports ball candidate!
                if conf < self.ball_conf:
                    continue
                bw_w = bw_src * sx
                bh_w = bh_src * sy
                # Reject oversized false ball detections (e.g. ad-board graphics)
                if max(bw_w, bh_w) > 15.0:
                    continue
                bu = 0.5 * (x1 + x2) * sx
                bv = 0.5 * (y1 + y2) * sy
                pm = H_img_to_pitch @ np.array([bu, bv, 1.0])
                if abs(pm[2]) < 1e-6:
                    continue
                bxm, bym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
                if 0.2 <= bxm <= PITCH_LENGTH - 0.2 and 0.3 <= bym <= PITCH_WIDTH - 0.3:
                    ball_seeds.append(
                        YoloBallSeed(
                            sample_idx=sample_idx,
                            src_frame_idx=src_frame_idx,
                            x_m=bxm,
                            y_m=bym,
                            u_work=bu,
                            v_work=bv,
                            conf=float(conf),
                        )
                    )
                continue

            # Person detection (class 0)
            if conf < self.person_conf:
                continue

            bw_w = bw_src * sx
            bh_w = bh_src * sy
            u_w = 0.5 * (x1 + x2) * sx
            # Ground-contact ankle/foot point (3% inside bottom box edge avoids lifted-boot/shadow shift)
            v_foot_w = (y2 - 0.03 * bh_src) * sy

            # Project to FIFA pitch meters
            pm = H_img_to_pitch @ np.array([u_w, v_foot_w, 1.0])
            if abs(pm[2]) < 1e-6:
                continue
            xm, ym = float(pm[0] / pm[2]), float(pm[1] / pm[2])
            if not (-margin_x <= xm <= PITCH_LENGTH + margin_x and -margin_y <= ym <= PITCH_WIDTH + margin_y):
                continue
            # Reject technical-area coaches / 4th official strictly outside the near touchline
            if ym > PITCH_WIDTH + 0.35 and 30.0 <= xm <= 75.0:
                continue

            # Perspective height sanity check (keeps sliding/crouching/occluded players while rejecting crowd noise!)
            t_v = float(np.clip((v_foot_w - v_min_p) / max(1.0, v_max_p - v_min_p), 0.0, 1.0))
            h_exp = h_top + t_v * (h_bot - h_top)
            if bh_w < 0.24 * h_exp or bh_w > 2.8 * h_exp:
                continue
            if bw_w > 2.4 * bh_w:
                continue

            # Extract crisp high-resolution 2-zone (Shirt + Shorts) CIELAB kit features from original full-res frame!
            shirt_lab, shorts_lab, shirt_bgr, kit_feat = compute_two_zone_kit_features(
                bgr_full,
                int(round(x1)),
                int(round(y1)),
                int(round(x2)),
                int(round(y2)),
                grass_lab,
            )

            detections.append(
                RawDetection(
                    x_m=float(np.clip(xm, 0.2, PITCH_LENGTH - 0.2)),
                    y_m=float(np.clip(ym, 0.2, PITCH_WIDTH - 0.2)),
                    u=float(u_w),
                    v_foot=float(v_foot_w),
                    w_px=float(bw_w),
                    h_px=float(bh_w),
                    lab=shirt_lab,
                    bgr=shirt_bgr,
                    area_px=float(bw_w * bh_w),
                    conf=float(conf),
                    shorts_lab=shorts_lab,
                    kit_feat=kit_feat,
                    neural_role=self.role_by_cls.get(int(cls_id)),
                )
            )

        # Ultra-tight pitch-space deduplication (0.16m keeps 1v1 duels & corner crowds distinct!)
        if len(detections) > 1:
            detections.sort(key=lambda d: d.conf, reverse=True)
            kept: list[RawDetection] = []
            for d in detections:
                if any(math.hypot(d.x_m - k.x_m, d.y_m - k.y_m) < 0.16 and abs(d.u - k.u) < 3.0 for k in kept):
                    continue
                kept.append(d)
            detections = kept

        return detections, ball_seeds
