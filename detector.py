"""감지 래퍼.

- 사람: YOLOv8s (COCO 전용 모델 — person 감지 정확도 우선)
- 짐:   YOLO-World (텍스트 어휘로 카페 아이템 감지)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Box:
    xyxy:       np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    cls_name:   str = ""


@dataclass
class DetectionResult:
    person_boxes:  list[Box]
    luggage_boxes: list[Box]


# ── YOLO-World 짐 어휘 ────────────────────────────────────────────────────────
LUGGAGE_CLASSES: list[str] = [
    "cup", "coffee cup", "tumbler", "bottle",
    "laptop", "laptop computer", "smartphone",
    "backpack", "bag",              # "handbag" 제거 — 의자 등받이 오탐 원인
    "book", "notebook", "textbook",
    "earphones", "headphones", "umbrella",
]

# 프론트 표시용
_BELONGING_MAP: dict[str, dict] = {
    "cup":             {"type": "CUP",      "label": "컵"},
    "coffee cup":      {"type": "CUP",      "label": "커피컵"},
    "tumbler":         {"type": "CUP",      "label": "텀블러"},
    "bottle":          {"type": "CUP",      "label": "음료"},
    "laptop":          {"type": "LAPTOP",   "label": "노트북"},
    "laptop computer": {"type": "LAPTOP",   "label": "노트북"},
    "smartphone":      {"type": "UNKNOWN",  "label": "스마트폰"},
    "backpack":        {"type": "BACKPACK", "label": "백팩"},
    "bag":             {"type": "BACKPACK", "label": "가방"},
    "book":            {"type": "UNKNOWN",  "label": "책"},
    "notebook":        {"type": "UNKNOWN",  "label": "노트"},
    "textbook":        {"type": "UNKNOWN",  "label": "교재"},
    "earphones":       {"type": "UNKNOWN",  "label": "이어폰"},
    "headphones":      {"type": "UNKNOWN",  "label": "헤드폰"},
    "umbrella":        {"type": "UNKNOWN",  "label": "우산"},
}


def belonging_meta(cls_name: str) -> dict:
    return _BELONGING_MAP.get(cls_name, {"type": "UNKNOWN", "label": cls_name})


class Detector:
    def __init__(
        self,
        person_model:  str   = "yolo26s.pt",        # YOLO26s — 2026-01-14 공식 릴리스
        luggage_model: str   = "yolov8l-worldv2.pt", # YOLO-World large — 소형 물체 감지 향상
        person_conf:   float = 0.25,
        luggage_conf:  float = 0.2,               # 0.15 → 0.175: 의자 등받이 오탐 방지
        imgsz:         int   = 640,                 # 480 → 640: 소형 물체 감지 개선
    ) -> None:
        from ultralytics import YOLO, YOLOWorld

        self._person_model  = YOLO(person_model)
        self._person_conf   = person_conf
        self._luggage_model = YOLOWorld(luggage_model)
        self._luggage_model.set_classes(LUGGAGE_CLASSES)
        self._luggage_conf  = luggage_conf
        self._imgsz         = imgsz

    def detect_person_only(self, frame: np.ndarray) -> DetectionResult:
        """사람만 감지 (매 프레임 호출용)."""
        results = self._person_model.predict(
            frame, conf=self._person_conf, classes=[0],
            imgsz=self._imgsz, verbose=False,
        )
        persons: list[Box] = []
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) >= self._person_conf:
                    persons.append(Box(
                        xyxy=box.xyxy[0].cpu().numpy(),
                        confidence=float(box.conf[0]),
                        cls_name="person",
                    ))
        return DetectionResult(person_boxes=persons, luggage_boxes=[])

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """사람 + 짐 동시 감지 (N프레임마다 호출용, roi_polygons 없을 때 fallback)."""
        result = self.detect_person_only(frame)

        l_results = self._luggage_model.predict(
            frame, conf=self._luggage_conf,
            imgsz=self._imgsz, verbose=False,
        )
        for r in l_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                name   = (LUGGAGE_CLASSES[cls_id]
                          if cls_id < len(LUGGAGE_CLASSES) else "unknown")
                if conf >= self._luggage_conf:
                    result.luggage_boxes.append(Box(
                        xyxy=box.xyxy[0].cpu().numpy(),
                        confidence=conf,
                        cls_name=name,
                    ))
        return result

    def detect_luggage_in_rois(
        self, frame: np.ndarray, roi_polygons: dict
    ) -> list[Box]:
        """좌석 ROI 영역만 크롭해서 짐 감지.

        전체 프레임 대신 좌석별 크롭 이미지에서 추론함으로써:
        - ROI 밖 의자·배경 오탐 원천 차단
        - 크롭 내 소형 물체(컵·가방)의 상대 크기가 커져 감지율 향상
        좌표는 원본 프레임 기준으로 역변환해서 반환.
        """
        h, w = frame.shape[:2]
        all_boxes: list[Box] = []

        for polygon in roi_polygons.values():
            pts = polygon.reshape(-1, 2)
            rx1 = max(0, int(pts[:, 0].min()))
            ry1 = max(0, int(pts[:, 1].min()))
            rx2 = min(w, int(pts[:, 0].max()))
            ry2 = min(h, int(pts[:, 1].max()))
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            crop = frame[ry1:ry2, rx1:rx2]
            l_results = self._luggage_model.predict(
                crop, conf=self._luggage_conf,
                imgsz=self._imgsz, verbose=False,
            )
            for r in l_results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    name   = (LUGGAGE_CLASSES[cls_id]
                              if cls_id < len(LUGGAGE_CLASSES) else "unknown")
                    if conf >= self._luggage_conf:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        all_boxes.append(Box(
                            xyxy=np.array(
                                [bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1],
                                dtype=np.float32,
                            ),
                            confidence=conf,
                            cls_name=name,
                        ))
        return all_boxes
