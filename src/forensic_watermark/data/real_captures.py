"""Real screen-camera capture dataset loader and device-disjoint split validator (H3)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..coding.payload import encode_session_payload
from ..pipeline.perspective import rectify_document


@dataclass
class RealCaptureRecord:
    image_path: Path
    session_id: int
    device_id: str
    screen_id: str
    distance_cm: float
    angle_deg: float
    messaging_app: str
    split: str
    corners: list[list[float]] | None = None


def load_real_capture_manifest(manifest_csv: str | Path) -> list[RealCaptureRecord]:
    """Load real screen-camera captures from CSV manifest."""
    csv_path = Path(manifest_csv)
    base_dir = csv_path.parent
    records: list[RealCaptureRecord] = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_img = Path(row["image_path"].strip())
            img_path = raw_img if raw_img.is_absolute() else (base_dir / raw_img)
            corners_raw = (row.get("corners_json") or "").strip()
            corners = json.loads(corners_raw) if corners_raw else None
            records.append(
                RealCaptureRecord(
                    image_path=img_path,
                    session_id=int(row["session_id"]),
                    device_id=str(row["device_id"]).strip(),
                    screen_id=str(row.get("screen_id", "default")).strip(),
                    distance_cm=float(row.get("distance_cm", 50.0)),
                    angle_deg=float(row.get("angle_deg", 0.0)),
                    messaging_app=str(row.get("messaging_app", "none")).strip(),
                    split=str(row["split"]).strip().lower(),
                    corners=corners,
                )
            )
    return records


def validate_device_splits(records: Iterable[RealCaptureRecord]) -> None:
    """Enforce H3 device-disjoint evaluation: no device_id may appear in both train and test."""
    train_devices: set[str] = set()
    test_devices: set[str] = set()
    for r in records:
        if r.split == "train":
            train_devices.add(r.device_id)
        elif r.split == "test":
            test_devices.add(r.device_id)
    overlap = train_devices.intersection(test_devices)
    if overlap:
        raise ValueError(
            f"Device leakage detected between train and test splits for devices: {sorted(overlap)}. "
            "At least one phone must be held out exclusively in test."
        )


def load_rectified_capture_rgb(
    img_path: str | Path,
    corners: list[list[float]] | None = None,
    rectified_size: tuple[int, int] = (1024, 1536),
) -> np.ndarray:
    """Load a captured photo as uint8 RGB and rectify/resize it to canonical page size."""
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    if corners is not None:
        return rectify_document(rgb, corners, output_size=rectified_size)
    if rgb.shape[1] != rectified_size[0] or rgb.shape[0] != rectified_size[1]:
        return np.asarray(
            Image.fromarray(rgb).resize(rectified_size, Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    return rgb


class RealCaptureTileDataset(Dataset):
    """Tiles rectified real screen-camera photos into 256x256 blocks with in-memory page caching."""

    def __init__(
        self,
        records: list[RealCaptureRecord],
        split: str = "train",
        tile_size: int = 256,
        rectified_size: tuple[int, int] = (1024, 1536),
    ) -> None:
        validate_device_splits(records)
        self.tile_size = tile_size
        self.rectified_size = rectified_size
        self._page_cache: dict[tuple[str, tuple[tuple[float, float], ...] | None], np.ndarray] = {}
        self.samples: list[tuple[Path, int, list[list[float]] | None, int, int]] = []

        filtered = [r for r in records if r.split == split]
        if not filtered:
            raise ValueError(f"No real capture records found for split='{split}'")

        cols = rectified_size[0] // tile_size
        rows = rectified_size[1] // tile_size
        for rec in filtered:
            for r_idx in range(rows):
                for c_idx in range(cols):
                    self.samples.append((rec.image_path, rec.session_id, rec.corners, r_idx, c_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_page(self, img_path: Path, corners: list[list[float]] | None) -> np.ndarray:
        corners_key = (
            tuple((float(pt[0]), float(pt[1])) for pt in corners)
            if corners is not None
            else None
        )
        key = (str(img_path), corners_key)
        cached = self._page_cache.get(key)
        if cached is None:
            cached = load_rectified_capture_rgb(img_path, corners=corners, rectified_size=self.rectified_size)
            self._page_cache[key] = cached
        return cached

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        img_path, session_id, corners, r_idx, c_idx = self.samples[idx]
        rgb = self._get_page(img_path, corners)

        y0 = r_idx * self.tile_size
        x0 = c_idx * self.tile_size
        tile = rgb[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size].astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(tile).permute(2, 0, 1).contiguous()
        codeword = encode_session_payload(session_id).astype(np.float32)
        return img_tensor, torch.from_numpy(codeword), session_id
