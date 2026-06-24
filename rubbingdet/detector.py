from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from ultralytics import YOLO


Detection = Dict[str, object]


class RubbingDet:
    """Two-stage detector for character boxes and sentence membership."""

    def __init__(
        self,
        stage1_weights: str | None = None,
        stage2_weights: str | None = None,
        device: str = "cuda:0",
        sentence_class_name: str = "Sentence",
        stage1_conf: float = 0.2,
        stage2_conf: float = 0.05,
        sentence_margin: int = 10,
        nms_iou: float = 0.2,
        assign_iou_thr: float = 0.1,
    ) -> None:
        self.sentence_class_name = sentence_class_name
        self.stage1_conf = stage1_conf
        self.stage2_conf = stage2_conf
        self.sentence_margin = sentence_margin
        self.nms_iou = nms_iou
        self.assign_iou_thr = assign_iou_thr

        pkg_dir = Path(__file__).resolve().parent
        default_stage1 = pkg_dir / "weights" / "stage1_best.pt"
        default_stage2 = pkg_dir / "weights" / "stage2_tapian.pt"

        self.stage1_weights = str(stage1_weights or default_stage1)
        self.stage2_weights = str(stage2_weights or default_stage2)

        self.stage1_model = YOLO(self.stage1_weights).to(device)
        self.stage2_model = YOLO(self.stage2_weights).to(device)

    def predict(self, image: Image.Image) -> Dict[str, List[Detection]]:
        """Run two-stage detection.

        Args:
            image: PIL image.

        Returns:
            Dict with keys:
            - sentences: sentence boxes
            - characters: char boxes with sentence_id
            - groups: sentence-wise grouped chars
        """
        image_rgb = image.convert("RGB")
        arr = np.array(image_rgb)
        h_img, w_img = arr.shape[:2]

        stage1_res = self.stage1_model(arr, conf=self.stage1_conf, verbose=False)[0]
        stage1_dets = self._yolo_result_to_dict(stage1_res)

        sentences = [d for d in stage1_dets if d["class_name"] == self.sentence_class_name]
        global_chars = [d for d in stage1_dets if d["class_name"] != self.sentence_class_name]

        refined_chars: List[Detection] = []
        for sen in sentences:
            x1, y1, x2, y2 = self._expand_box(
                sen["bbox"], self.sentence_margin, w_img, h_img
            )
            x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
            if x2i <= x1i or y2i <= y1i:
                continue

            crop = arr[y1i:y2i, x1i:x2i]
            if crop.size == 0:
                continue

            local_res = self.stage2_model(crop, conf=self.stage2_conf, verbose=False)[0]
            local_dets = self._yolo_result_to_dict(local_res)
            for d in local_dets:
                bx1, by1, bx2, by2 = d["bbox"]
                d["bbox"] = [bx1 + x1i, by1 + y1i, bx2 + x1i, by2 + y1i]
                if d["class_name"] != self.sentence_class_name:
                    refined_chars.append(d)

        all_chars = global_chars + refined_chars
        final_chars = self._nms_numpy(all_chars, self.nms_iou)

        grouped = self._group_chars_by_sentence(final_chars, sentences, w_img, h_img)

        chars_out: List[Detection] = []
        groups_out: List[Detection] = []
        sentences_out: List[Detection] = []

        for sid, group in enumerate(grouped):
            sentence = group[0]
            sentence["sentence_id"] = sid
            sentence["is_virtual"] = bool(sentence.get("is_virtual", False))
            sentences_out.append(sentence)

            char_items = []
            for ch in group[1:]:
                item = dict(ch)
                item["sentence_id"] = sid
                chars_out.append(item)
                char_items.append(item)

            groups_out.append(
                {
                    "sentence_id": sid,
                    "sentence": sentence,
                    "characters": char_items,
                }
            )

        return {
            "sentences": sentences_out,
            "characters": chars_out,
            "groups": groups_out,
        }

    @staticmethod
    def _yolo_result_to_dict(result) -> List[Detection]:
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        out: List[Detection] = []
        for b, c, cls in zip(boxes, confs, clss):
            out.append(
                {
                    "bbox": [float(v) for v in b.tolist()],
                    "confidence": float(c),
                    "class": int(cls),
                    "class_name": result.names[int(cls)],
                }
            )
        return out

    @staticmethod
    def _expand_box(box: List[float], margin: int, img_w: int, img_h: int) -> List[float]:
        x1, y1, x2, y2 = box
        return [
            max(0.0, x1 - margin),
            max(0.0, y1 - margin),
            min(float(img_w), x2 + margin),
            min(float(img_h), y2 + margin),
        ]

    @staticmethod
    def _box_iou(b1: List[float], b2: List[float]) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])

        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _center_distance(b1: List[float], b2: List[float]) -> float:
        c1x = (b1[0] + b1[2]) / 2.0
        c1y = (b1[1] + b1[3]) / 2.0
        c2x = (b2[0] + b2[2]) / 2.0
        c2y = (b2[1] + b2[3]) / 2.0
        return float(np.hypot(c1x - c2x, c1y - c2y))

    def _group_chars_by_sentence(
        self,
        chars: List[Detection],
        sentences: List[Detection],
        image_w: int,
        image_h: int,
    ) -> List[List[Detection]]:
        sentence_list = [dict(s) for s in sentences]

        if not sentence_list:
            sentence_list = [
                {
                    "bbox": [0.0, 0.0, float(image_w), float(image_h)],
                    "confidence": 1.0,
                    "class": -1,
                    "class_name": self.sentence_class_name,
                    "is_virtual": True,
                }
            ]

        groups: List[List[Detection]] = [[s] for s in sentence_list]

        for ch in chars:
            ious = [self._box_iou(ch["bbox"], s["bbox"]) for s in sentence_list]
            max_iou = max(ious)
            if max_iou > self.assign_iou_thr:
                candidate_ids = [i for i, v in enumerate(ious) if v == max_iou]
            else:
                dists = [self._center_distance(ch["bbox"], s["bbox"]) for s in sentence_list]
                candidate_ids = [int(np.argmin(dists))]

            if len(candidate_ids) > 1:
                dists = [
                    self._center_distance(ch["bbox"], sentence_list[i]["bbox"])
                    for i in candidate_ids
                ]
                chosen = candidate_ids[int(np.argmin(dists))]
            else:
                chosen = candidate_ids[0]

            groups[chosen].append(dict(ch))

        return groups

    @staticmethod
    def _nms_numpy(dets: List[Detection], iou_thresh: float) -> List[Detection]:
        if not dets:
            return []

        boxes = np.array([d["bbox"] for d in dets], dtype=np.float32)
        scores = np.array([float(d.get("confidence", 1.0)) for d in dets], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        order = scores.argsort()[::-1]
        keep: List[int] = []

        while order.size > 0:
            i = int(order[0])
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[order[1:]] - inter
            iou = np.where(union > 0, inter / union, 0.0)

            remain = np.where(iou <= iou_thresh)[0]
            order = order[remain + 1]

        return [dets[i] for i in keep]
