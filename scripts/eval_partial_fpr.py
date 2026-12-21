"""Evaluate empirical False Positive Rate (FPR) under partial_page_scale_offset_search with cropped corners."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator
from forensic_watermark.pipeline.perspective import rectify_partial_document
from forensic_watermark.pipeline.scanner import partial_page_scale_offset_search


_WORKER_DEC = None


def _init_worker(decoder_path: str, intra_threads: int) -> None:
    global _WORKER_DEC
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(decoder_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def _decode(tiles: np.ndarray) -> np.ndarray:
        x = tiles.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        return sess.run([out_name], {in_name: x})[0]

    _WORKER_DEC = _decode


def _cropped_corners(h: int, w: int, rng: np.random.Generator) -> list[list[float]]:
    """Force a cropped aspect-ratio quad (visible height ~55-72% of full 1:1.5 page)."""
    vis_frac = float(rng.uniform(0.55, 0.72))
    y0 = int(round(h * float(rng.uniform(0.0, 1.0 - vis_frac))))
    y1 = min(h - 1, y0 + int(round(h * vis_frac)))
    x0 = int(round(w * float(rng.uniform(0.0, 0.04))))
    x1 = min(w - 1, w - 1 - int(round(w * float(rng.uniform(0.0, 0.04)))))
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]


def _eval_synth_chunk(args_tuple: tuple[list[int], int]) -> tuple[int, int, int]:
    indices, seed = args_tuple
    gen = SyntheticDocumentGenerator()
    # Generate 25 distinct base pages deterministically in worker, then apply unique per-index perturbations
    base_cache: dict[int, np.ndarray] = {}
    fp = 0
    calls = 0
    tiles_total = 0

    def _counting_dec(tiles: np.ndarray) -> np.ndarray:
        nonlocal calls, tiles_total
        calls += 1
        tiles_total += int(tiles.shape[0])
        return _WORKER_DEC(tiles)

    for idx in indices:
        rng = np.random.default_rng(seed + idx * 9973)
        b_id = idx % 25
        if b_id not in base_cache:
            base_cache[b_id] = np.asarray(gen.generate_page(seed=10000 + b_id), dtype=np.uint8)
        base = base_cache[b_id]
        gain = float(rng.uniform(0.92, 1.05))
        bias = float(rng.uniform(-8.0, 8.0))
        img = np.clip(base.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        if idx % 3 == 1:
            noise = rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        corners = _cropped_corners(img.shape[0], img.shape[1], rng)
        partial_rgb, _ = rectify_partial_document(img, corners, target_width=1024)
        res, _, _ = partial_page_scale_offset_search(
            partial_rgb=partial_rgb,
            block_decoder_fn=_counting_dec,
            scales=(1.0, 0.95, 1.05, 0.90, 1.10),
            top_clipped=(idx % 2 == 0),
            bottom_clipped=(idx % 2 == 1),
        )
        if res is not None:
            fp += 1
    return fp, calls, tiles_total


def _eval_funsd_chunk(args_tuple: tuple[list[tuple[int, str]], int]) -> tuple[int, int, int]:
    items, seed = args_tuple
    fp = 0
    calls = 0
    tiles_total = 0

    def _counting_dec(tiles: np.ndarray) -> np.ndarray:
        nonlocal calls, tiles_total
        calls += 1
        tiles_total += int(tiles.shape[0])
        return _WORKER_DEC(tiles)

    for idx, p_str in items:
        rng = np.random.default_rng(seed + 500000 + idx * 7919)
        img = np.asarray(Image.open(p_str).convert("RGB"), dtype=np.uint8)
        std = cv2.resize(img, (1024, 1536), interpolation=cv2.INTER_AREA)
        corners = _cropped_corners(std.shape[0], std.shape[1], rng)
        partial_rgb, _ = rectify_partial_document(std, corners, target_width=1024)
        res, _, _ = partial_page_scale_offset_search(
            partial_rgb=partial_rgb,
            block_decoder_fn=_counting_dec,
            scales=(1.0, 0.95, 1.05, 0.90, 1.10),
            top_clipped=(idx % 2 == 0),
            bottom_clipped=(idx % 2 == 1),
        )
        if res is not None:
            fp += 1
    return fp, calls, tiles_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure FPR under partial_page_scale_offset_search")
    parser.add_argument("--onnx-dir", type=str, default="models/onnx")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--num-synth", type=int, default=1000)
    parser.add_argument("--num-funsd", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--intra-threads", type=int, default=6)
    parser.add_argument("--output", type=str, default="runs/partial_fpr_audit/partial_fpr_results.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    dec_path = str((Path(args.onnx_dir) / "decoder.onnx").resolve())
    t0 = time.perf_counter()

    # Split synth indices into chunks for parallel execution & progress reporting
    chunk_size = max(1, min(25, args.num_synth // max(1, args.workers * 2) or 1))
    end_idx = args.start_idx + args.num_synth
    synth_chunks = [list(range(i, min(end_idx, i + chunk_size))) for i in range(args.start_idx, end_idx, chunk_size)]

    funsd_dir = Path("data/external_funsd/dataset/testing_data/images")
    funsd_paths = [(i, str(p)) for i, p in enumerate(sorted(funsd_dir.glob("*.png"))[: args.num_funsd])] if funsd_dir.is_dir() else []
    funsd_chunks = [funsd_paths[i : i + 10] for i in range(0, len(funsd_paths), 10)]

    synth_fp = synth_calls = synth_tiles = 0
    funsd_fp = funsd_calls = funsd_tiles = 0

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(dec_path, args.intra_threads)) as ex:
        done_synth = 0
        for fp, calls, tiles in ex.map(_eval_synth_chunk, [(ch, args.seed) for ch in synth_chunks]):
            synth_fp += fp
            synth_calls += calls
            synth_tiles += tiles
            done_synth += chunk_size
            if done_synth % 100 < chunk_size or done_synth >= args.num_synth:
                print(
                    f"[synth {min(done_synth, args.num_synth)}/{args.num_synth}] "
                    f"fp={synth_fp} calls={synth_calls} tiles={synth_tiles} elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        if funsd_chunks:
            for fp, calls, tiles in ex.map(_eval_funsd_chunk, [(ch, args.seed) for ch in funsd_chunks]):
                funsd_fp += fp
                funsd_calls += calls
                funsd_tiles += tiles
            print(
                f"[funsd {len(funsd_paths)}/{len(funsd_paths)}] "
                f"fp={funsd_fp} calls={funsd_calls} tiles={funsd_tiles} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    summary = {
        "acceptance_rule": "crc_valid AND bch_valid AND tiles_valid_consensus >= 2",
        "scales_tested": [1.0, 0.95, 1.05, 0.90, 1.10],
        "synthetic_unwatermarked_partial": {
            "images": args.num_synth,
            "false_positives": synth_fp,
            "fpr": round(synth_fp / max(1, args.num_synth), 6),
            "decoder_batch_calls": synth_calls,
            "total_tile_decodes": synth_tiles,
        },
        "funsd_real_scanned_unwatermarked_partial": {
            "images": len(funsd_paths),
            "false_positives": funsd_fp,
            "fpr": round(funsd_fp / max(1, len(funsd_paths)), 6) if funsd_paths else None,
            "decoder_batch_calls": funsd_calls,
            "total_tile_decodes": funsd_tiles,
        },
        "total_images": args.num_synth + len(funsd_paths),
        "total_false_positives": synth_fp + funsd_fp,
        "total_decoder_batch_calls": synth_calls + funsd_calls,
        "total_tile_decodes": synth_tiles + funsd_tiles,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
