"""Classical 2-level Haar DWT + 8x8 DCT mid-frequency pair modulation baseline."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.fft import dctn, idctn


class DWTDCTWatermark:
    """Deterministic DWT-DCT block watermarker for 256x256 tiles carrying 96 bits.

    2-level Haar DWT on the 256x256 Y channel produces LH2 and HL2 subbands of size 64x64
    each (8x8 = 64 DCT blocks per subband = 128 blocks total). The 96-bit codeword is
    embedded across the first 96 blocks (64 in LH2 + 32 in HL2) by modulating the
    mid-frequency DCT coefficient pair ((3, 4) vs (4, 3)).
    """

    def __init__(self, tile_size: int = 256, message_bits: int = 96, strength: float = 16.0) -> None:
        self.tile_size = tile_size
        self.message_bits = message_bits
        self.strength = strength

    @staticmethod
    def _rgb_to_ycbcr_float(rgb: np.ndarray) -> np.ndarray:
        arr = rgb.astype(np.float32)
        y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        cb = -0.168736 * arr[..., 0] - 0.331264 * arr[..., 1] + 0.5 * arr[..., 2] + 128.0
        cr = 0.5 * arr[..., 0] - 0.418688 * arr[..., 1] - 0.081312 * arr[..., 2] + 128.0
        return np.stack([y, cb, cr], axis=-1)

    @staticmethod
    def _ycbcr_to_rgb_uint8(ycbcr: np.ndarray) -> np.ndarray:
        y = ycbcr[..., 0]
        cb = ycbcr[..., 1] - 128.0
        cr = ycbcr[..., 2] - 128.0
        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb
        rgb = np.stack([r, g, b], axis=-1)
        return np.clip(np.round(rgb), 0, 255).astype(np.uint8)

    @staticmethod
    def _iter_subband_blocks(subband: np.ndarray) -> list[tuple[int, int]]:
        h, w = subband.shape
        coords: list[tuple[int, int]] = []
        for r in range(0, h - 7, 8):
            for c in range(0, w - 7, 8):
                coords.append((r, c))
        return coords

    def encode_tile(self, tile_rgb: np.ndarray, bits96: np.ndarray) -> np.ndarray:
        """Embed 96 bits into a uint8 [H, W, 3] tile (H=W=256)."""
        bits = np.asarray(bits96, dtype=np.uint8).ravel()
        if bits.size != self.message_bits:
            raise ValueError(f"Expected {self.message_bits} bits, got {bits.size}")

        ycbcr = self._rgb_to_ycbcr_float(tile_rgb)
        y = ycbcr[..., 0]

        cA2, (cH2, cV2, cD2), (cH1, cV1, cD1) = pywt.wavedec2(y, "haar", level=2)
        cH2 = cH2.copy()
        cV2 = cV2.copy()

        lh_coords = self._iter_subband_blocks(cH2)
        hl_coords = self._iter_subband_blocks(cV2)
        targets = [("lh", rc) for rc in lh_coords] + [("hl", rc) for rc in hl_coords]
        if len(targets) < self.message_bits:
            raise ValueError(f"Tile too small for {self.message_bits} bits")

        for bit_idx in range(self.message_bits):
            band_name, (r, c) = targets[bit_idx]
            band = cH2 if band_name == "lh" else cV2
            blk = band[r : r + 8, c : c + 8]
            coeff = dctn(blk, type=2, norm="ortho")

            c1 = coeff[3, 4]
            c2 = coeff[4, 3]
            mid = 0.5 * (c1 + c2)
            gap = abs(c1 - c2)
            target_gap = max(self.strength, gap + 0.5 * self.strength)

            if bits[bit_idx] == 1:
                coeff[3, 4] = mid + 0.5 * target_gap
                coeff[4, 3] = mid - 0.5 * target_gap
            else:
                coeff[3, 4] = mid - 0.5 * target_gap
                coeff[4, 3] = mid + 0.5 * target_gap

            band[r : r + 8, c : c + 8] = idctn(coeff, type=2, norm="ortho")

        y_wm = pywt.waverec2([cA2, (cH2, cV2, cD2), (cH1, cV1, cD1)], "haar")
        y_wm = y_wm[: y.shape[0], : y.shape[1]]
        ycbcr[..., 0] = y_wm
        return self._ycbcr_to_rgb_uint8(ycbcr)

    def decode_tile_logits(self, tile_rgb: np.ndarray) -> np.ndarray:
        """Extract 96 soft logits (positive => bit 1, negative => bit 0) from uint8 tile."""
        ycbcr = self._rgb_to_ycbcr_float(tile_rgb)
        y = ycbcr[..., 0]
        _, (cH2, cV2, _), _ = pywt.wavedec2(y, "haar", level=2)

        lh_coords = self._iter_subband_blocks(cH2)
        hl_coords = self._iter_subband_blocks(cV2)
        targets = [("lh", rc) for rc in lh_coords] + [("hl", rc) for rc in hl_coords]

        logits = np.zeros(self.message_bits, dtype=np.float32)
        scale = max(1.0, self.strength * 0.25)
        for bit_idx in range(self.message_bits):
            band_name, (r, c) = targets[bit_idx]
            band = cH2 if band_name == "lh" else cV2
            blk = band[r : r + 8, c : c + 8]
            coeff = dctn(blk, type=2, norm="ortho")
            logits[bit_idx] = float((coeff[3, 4] - coeff[4, 3]) / scale)
        return logits

    def encode_batch(self, tiles_rgb: np.ndarray, bits96: np.ndarray) -> np.ndarray:
        """Encode a batch of [N, H, W, 3] uint8 tiles."""
        out = np.empty_like(tiles_rgb)
        for i in range(tiles_rgb.shape[0]):
            out[i] = self.encode_tile(tiles_rgb[i], bits96)
        return out

    def decode_batch_logits(self, tiles_rgb: np.ndarray) -> np.ndarray:
        """Decode a batch of [N, H, W, 3] uint8 tiles into [N, 96] float32 logits."""
        n = tiles_rgb.shape[0]
        out = np.empty((n, self.message_bits), dtype=np.float32)
        for i in range(n):
            out[i] = self.decode_tile_logits(tiles_rgb[i])
        return out
