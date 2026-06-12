#!/usr/bin/env python3
"""
Convert compact FEN datasets into balanced NPZ tensor datasets.

This script accepts feature-builder CSV files or simple FEN/label text files,
converts FEN board placement into signed 8x8 integer tensors, applies optional
class balancing, and saves one final compressed NPZ file for CNN training.

Supported CSV columns:
    side, fen, category, count, synthetic

Supported text formats:
    board_FEN label
    full_FEN_fields label
    FEN,label

Saved NPZ arrays:
    tensors : int8 array with shape (N, 8, 8)
    labels  : int16 array with shape (N,)

Piece encoding:
    0 = empty
    White pieces: P=1, N=2, B=3, R=4, Q=5, K=6
    Black pieces: p=-1, n=-2, b=-3, r=-4, q=-5, k=-6

Raw tensors are kept in memory only for statistics; no separate raw NPZ is
written.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
# Repository-relative default paths.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
INPUT_DIR = PROJECT_ROOT / "data" / "csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "npz"

# Common string. Change this once, and input/output names follow automatically.
# Examples from a feature builder:
#   DATASET_NAME = "bad_bishops_white"
#   DATASET_NAME = "bad_bishops_black"
DATASET_NAME = "rook_open_file_black"
INPUT_EXTENSION = ".csv"          # use ".csv" for builder output, or ".txt" for FEN/label text
OUTPUT_SUFFIX = "_balanced"

# Leave these blank to auto-derive paths from INPUT_DIR, OUTPUT_DIR, and DATASET_NAME.
INPUT_FILE = ""                   # auto: INPUT_DIR / f"{DATASET_NAME}{INPUT_EXTENSION}"
OUTPUT_NPZ_FILE = ""              # auto: OUTPUT_DIR / f"<input_stem>{OUTPUT_SUFFIX}.npz"

# If reading a combined CSV with both sides, choose "white", "black", or None/"all".
# For separate files like bad_bishops_white.csv, leave as None.
SIDE_FILTER = None

# If False: each CSV row = one training sample; count is saved as metadata only.
# If True : repeat each row by its count value before balancing. This can get large.
EXPAND_COUNT_ROWS = False

STRATEGY = "custom"               # options: full, equal, custom, shuffle
RANDOM_SEED = 42
ALLOW_UNDERSAMPLE = True
SHOW_SAMPLES = 3

# For CUSTOM_TARGETS:
#   value <= 1.0 means ratio of largest raw class
#   value >  1.0 means absolute sample count
#   missing class keeps its original raw count
CUSTOM_TARGETS = {0: 1.0, 1: 1.0, 2: 0.6}  # use {} for smart defaults

# Scalar piece encoding: output tensor shape is (N, 8, 8)
# Standard chess piece order: pawn=1, knight=2, bishop=3, rook=4, queen=5, king=6.
PIECES = dict(zip("PNBRQKpnbrqk", [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6]))
SYMBOLS = {0: ".", **{v: k for k, v in PIECES.items()}}


# =============================================================================
# PATHS
# =============================================================================
def auto_input_path() -> Path:
    return Path(INPUT_FILE) if INPUT_FILE else INPUT_DIR / f"{DATASET_NAME}{INPUT_EXTENSION}"


def auto_output_path(input_path: Path, output_override: str | None = None) -> Path:
    if output_override:
        return Path(output_override)
    if OUTPUT_NPZ_FILE:
        return Path(OUTPUT_NPZ_FILE)
    return OUTPUT_DIR / f"{input_path.stem}{OUTPUT_SUFFIX}.npz"


# =============================================================================
# FEN -> TENSOR
# =============================================================================
def board_part(fen: str) -> str:
    """Return only the board-placement part of board-only or full FEN."""
    fen = fen.strip()
    if not fen:
        raise ValueError("empty FEN")
    return fen.split()[0]


def fen_to_tensor(fen: str) -> np.ndarray:
    """Convert FEN board placement to one 8x8 int8 tensor."""
    board = np.zeros((8, 8), dtype=np.int8)
    ranks = board_part(fen).split("/")
    if len(ranks) != 8:
        raise ValueError(f"expected 8 ranks, got {len(ranks)}")

    for r, rank in enumerate(ranks):
        file_i = 0
        for ch in rank:
            if ch.isdigit():
                file_i += int(ch)
            elif ch in PIECES:
                if file_i >= 8:
                    raise ValueError(f"too many files in rank {r + 1}: {rank}")
                board[r, file_i] = PIECES[ch]
                file_i += 1
            else:
                raise ValueError(f"invalid FEN char {ch!r} in rank {r + 1}: {rank}")
            if file_i > 8:
                raise ValueError(f"too many files in rank {r + 1}: {rank}")
        if file_i != 8:
            raise ValueError(f"rank {r + 1} has {file_i} files, expected 8: {rank}")
    return board


# =============================================================================
# LOAD INPUT
# =============================================================================
def parse_text_row(line: str):
    """Return (fen, label) or None for blank/comment rows."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    fen, label = line.rsplit(",", 1) if "," in line else line.rsplit(maxsplit=1)
    return fen.strip(), int(label.strip())


def normalize_side_filter(side_filter: str | None):
    if side_filter is None:
        return None
    side = side_filter.strip().lower()
    return None if side in {"", "all", "none"} else side


def load_csv_input(input_file: Path, side_filter: str | None, expand_count_rows: bool):
    """Load PGN-builder CSV output: side, fen, category, count, synthetic."""
    X, y, reps, skipped = [], [], [], 0
    side_filter = normalize_side_filter(side_filter)

    with input_file.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise RuntimeError(f"CSV has no header: {input_file}")

        cols = {c.strip().lower(): c for c in reader.fieldnames}
        fen_col = cols.get("fen")
        label_col = cols.get("category") or cols.get("label") or cols.get("labels")
        side_col = cols.get("side")
        count_col = cols.get("count")

        if not fen_col or not label_col:
            raise RuntimeError(
                f"CSV must contain 'fen' and 'category'/'label' columns. Found: {reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, 2):
            try:
                if side_filter and side_col:
                    row_side = str(row.get(side_col, "")).strip().lower()
                    if row_side != side_filter:
                        continue

                fen = str(row[fen_col]).strip()
                label = int(float(str(row[label_col]).strip()))
                count = int(float(str(row.get(count_col, 1)).strip())) if count_col else 1
                count = max(count, 1)

                X.append(fen_to_tensor(fen))
                y.append(label)
                reps.append(count)
            except Exception as exc:
                skipped += 1
                print(f"Warning: skipped CSV row {row_num}: {exc}")

    if not X:
        raise RuntimeError(f"No valid rows found in {input_file}")

    X = np.stack(X).astype(np.int8, copy=False)
    y = np.array(y, dtype=np.int16)
    reps = np.array(reps, dtype=np.int64)
    unique_rows = len(y)
    occurrence_rows = int(reps.sum())

    if expand_count_rows:
        print(f"Expanding rows by CSV count column: {unique_rows:,} unique rows -> {occurrence_rows:,} rows")
        X = np.repeat(X, reps, axis=0)
        y = np.repeat(y, reps, axis=0)

    return X, y, skipped, unique_rows, occurrence_rows


def load_text_input(input_file: Path):
    """Load FEN/label text input into raw tensors and labels in memory only."""
    X, y, skipped = [], [], 0

    with input_file.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, 1):
            try:
                parsed = parse_text_row(line)
                if parsed is None:
                    continue
                fen, label = parsed
                X.append(fen_to_tensor(fen))
                y.append(label)
            except Exception as exc:
                skipped += 1
                print(f"Warning: skipped text line {line_num}: {exc}")

            if line_num % 10000 == 0:
                print(f"  read {line_num:,}; kept {len(y):,}; skipped {skipped:,}")

    if not X:
        raise RuntimeError(f"No valid rows found in {input_file}")

    X = np.stack(X).astype(np.int8, copy=False)
    y = np.array(y, dtype=np.int16)
    return X, y, skipped, len(y), len(y)


def load_input(input_file: Path, side_filter: str | None, expand_count_rows: bool):
    """Auto-detect CSV vs FEN/label text by extension, then load."""
    print("=" * 70)
    print("STEP 1: LOAD INPUT INTO MEMORY")
    print("=" * 70)
    print(f"Input file: {input_file}")
    print("Raw .npz will NOT be saved. Raw data is used only for statistics.")

    if input_file.suffix.lower() == ".csv":
        print("Input type: CSV from PGN builder")
        print(f"Side filter: {normalize_side_filter(side_filter) or 'none/all'}")
        print(f"Expand count rows: {expand_count_rows}")
        return load_csv_input(input_file, side_filter, expand_count_rows)

    print("Input type: FEN+label text")
    return load_text_input(input_file)


# =============================================================================
# STATISTICS
# =============================================================================
def class_counts(y: np.ndarray) -> dict[int, int]:
    classes, counts = np.unique(y, return_counts=True)
    return {int(cls): int(cnt) for cls, cnt in zip(classes, counts)}


def print_distribution(title: str, y: np.ndarray) -> dict[int, int]:
    d = class_counts(y)
    total = len(y)
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    for cls in sorted(d):
        print(f"  Class {cls}: {d[cls]:,} ({100 * d[cls] / total:.2f}%)")
    print(f"  Total: {total:,}")
    if d:
        print(f"  Imbalance ratio: {max(d.values()) / min(d.values()):.2f}:1")
    return d


def print_comparison(raw_counts: dict[int, int], final_counts: dict[int, int]):
    classes = sorted(set(raw_counts) | set(final_counts))
    raw_total = sum(raw_counts.values())
    final_total = sum(final_counts.values())

    print("\n" + "=" * 70)
    print("RAW vs FINAL COMPARISON")
    print("=" * 70)
    print(f"{'Class':>7} {'Raw':>12} {'Raw %':>9} {'Final':>12} {'Final %':>9} {'x':>8}")
    print("-" * 70)

    for cls in classes:
        raw = raw_counts.get(cls, 0)
        final = final_counts.get(cls, 0)
        raw_pct = 100 * raw / raw_total if raw_total else 0
        final_pct = 100 * final / final_total if final_total else 0
        mult = final / raw if raw else float("inf")
        mult_text = f"{mult:.2f}" if np.isfinite(mult) else "inf"
        print(f"{cls:>7} {raw:>12,} {raw_pct:>8.2f}% {final:>12,} {final_pct:>8.2f}% {mult_text:>8}")

    print("-" * 70)
    print(f"{'Total':>7} {raw_total:>12,} {'100.00%':>9} {final_total:>12,} {'100.00%':>9}")


# =============================================================================
# BALANCING
# =============================================================================
def get_target_counts(y: np.ndarray, strategy: str, custom_targets: dict[int, float] | None):
    d = class_counts(y)
    max_count = max(d.values())
    strategy = strategy.lower()

    if strategy == "shuffle":
        targets = dict(d)
    elif strategy == "full":
        targets = {cls: max_count for cls in d}
    elif strategy == "equal":
        avg = int(round(np.mean(list(d.values()))))
        targets = {cls: avg for cls in d}
    elif strategy == "custom":
        custom_targets = custom_targets or {}
        if custom_targets:
            targets = {}
            for cls, count in d.items():
                val = custom_targets.get(cls, count)
                targets[cls] = int(round(max_count * val)) if val <= 1.0 else int(round(val))
        else:
            targets = {
                cls: count if count >= 0.8 * max_count
                else int(round(max_count * (0.6 if count >= 0.3 * max_count else 0.3)))
                for cls, count in d.items()
            }
    else:
        raise ValueError("STRATEGY must be one of: shuffle, full, equal, custom")

    if any(target <= 0 for target in targets.values()):
        raise ValueError(f"All target counts must be positive. Got: {targets}")
    return targets


def balance_arrays(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "custom",
    custom_targets: dict[int, float] | None = None,
    seed: int = 42,
    allow_undersample: bool = True,
):
    rng = np.random.default_rng(seed)
    raw_counts = class_counts(y)
    targets = get_target_counts(y, strategy, custom_targets)

    if not allow_undersample:
        targets = {cls: max(target, raw_counts[cls]) for cls, target in targets.items()}

    print("\n" + "=" * 70)
    print(f"STEP 2: APPLY BALANCING STRATEGY = {strategy}")
    print("=" * 70)

    X_parts, y_parts = [], []
    for cls in sorted(raw_counts):
        idx = np.flatnonzero(y == cls)
        original_n = len(idx)
        new_n = targets[cls]

        if new_n > original_n:
            idx = np.r_[idx, rng.choice(idx, new_n - original_n, replace=True)]
        elif new_n < original_n:
            idx = rng.choice(idx, new_n, replace=False)

        print(f"  Class {cls}: {original_n:,} -> {new_n:,}")
        X_parts.append(X[idx])
        y_parts.append(y[idx])

    X_final = np.concatenate(X_parts)
    y_final = np.concatenate(y_parts)
    order = rng.permutation(len(y_final))
    return X_final[order].astype(np.int8), y_final[order].astype(np.int16), targets


# =============================================================================
# SAVE + DISPLAY
# =============================================================================
def save_final_npz(
    output_npz_file: Path,
    X_final: np.ndarray,
    y_final: np.ndarray,
    *,
    input_file: Path,
    input_format: str,
    skipped_rows: int,
    unique_input_rows: int,
    occurrence_input_rows: int,
    side_filter: str | None,
    expand_count_rows: bool,
    strategy: str,
    seed: int,
    raw_counts: dict[int, int],
    final_counts: dict[int, int],
    targets: dict[int, int],
):
    output_npz_file.parent.mkdir(parents=True, exist_ok=True)
    classes = np.array(sorted(final_counts), dtype=np.int16)

    np.savez_compressed(
        output_npz_file,
        tensors=X_final.astype(np.int8, copy=False),
        labels=y_final.astype(np.int16, copy=False),
        classes=classes,
        class_counts=np.array([final_counts[int(cls)] for cls in classes], dtype=np.int64),
        tensor_shape=np.array([8, 8], dtype=np.int16),
        total_samples=np.array(len(y_final), dtype=np.int64),
        source_file=np.array(str(input_file)),
        source_format=np.array(input_format),
        side_filter=np.array(normalize_side_filter(side_filter) or "all"),
        expand_count_rows=np.array(bool(expand_count_rows)),
        unique_input_rows=np.array(unique_input_rows, dtype=np.int64),
        occurrence_input_rows=np.array(occurrence_input_rows, dtype=np.int64),
        skipped_rows=np.array(skipped_rows, dtype=np.int64),
        balancing_strategy=np.array(strategy),
        random_seed=np.array(seed, dtype=np.int64),
        raw_class_counts_json=np.array(json.dumps(raw_counts, sort_keys=True)),
        final_class_counts_json=np.array(json.dumps(final_counts, sort_keys=True)),
        target_counts_json=np.array(json.dumps({str(k): int(v) for k, v in targets.items()}, sort_keys=True)),
        encoding=np.array("scalar 8x8 standard: P=1,N=2,B=3,R=4,Q=5,K=6; black pieces negative"),
    )

    print("\n" + "=" * 70)
    print("STEP 3: SAVE FINAL NPZ ONLY")
    print("=" * 70)
    print(f"Saved final file: {output_npz_file}")
    print(f"File size: {output_npz_file.stat().st_size / 1024 / 1024:.2f} MB")
    print("Saved arrays: tensors, labels")
    print("Raw-vs-final statistics are printed above and stored as JSON metadata.")


def show_samples(X: np.ndarray, y: np.ndarray, n: int = 3):
    if n <= 0:
        return

    print("\n" + "=" * 70)
    print("SAMPLE FINAL POSITIONS")
    print("=" * 70)

    for i in range(min(n, len(y))):
        print(f"\nCategory: {int(y[i])}")
        print("  a b c d e f g h")
        for r, row in enumerate(X[i]):
            print(f"{8 - r} " + " ".join(SYMBOLS.get(int(v), "?") for v in row) + f" {8 - r}")
        print("  a b c d e f g h")


def parse_custom_targets(text: str | None):
    if text is None:
        return None
    text = text.strip()
    if not text:
        return {}
    if text.startswith("{"):
        return {int(k): float(v) for k, v in json.loads(text).items()}
    return {int(k): float(v) for k, v in (item.split(":") for item in text.split(",") if item.strip())}


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="PGN-builder CSV or FEN+label text -> final balanced NPZ only, with raw-vs-final statistics."
    )
    parser.add_argument("--input-file", default=None, help="CSV or text input. If omitted, derived from INPUT_DIR/DATASET_NAME.")
    parser.add_argument("--output-npz", default=None, help="If omitted, saved to OUTPUT_DIR/<input_stem>_balanced.npz")
    parser.add_argument("--side", default=SIDE_FILTER, help="For combined CSVs: white, black, or all. Default uses config.")
    parser.add_argument("--expand-count", action="store_true", help="Repeat CSV rows by the count column before balancing.")
    parser.add_argument("--strategy", default=STRATEGY, choices=["shuffle", "full", "equal", "custom"])
    parser.add_argument("--custom-targets", default=None, help='Example: "0:1.0,1:1.0,2:0.6" or JSON')
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-undersample", action="store_true", help="Prevent class counts from going below raw counts.")
    parser.add_argument("--samples", type=int, default=SHOW_SAMPLES)
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input_file) if args.input_file else auto_input_path()
    output_path = auto_output_path(input_path, args.output_npz)
    input_format = "csv" if input_path.suffix.lower() == ".csv" else "text"

    cli_targets = parse_custom_targets(args.custom_targets)
    custom_targets = CUSTOM_TARGETS if cli_targets is None else cli_targets
    allow_undersample = ALLOW_UNDERSAMPLE and not args.no_undersample
    expand_count_rows = bool(args.expand_count or EXPAND_COUNT_ROWS)

    X_raw, y_raw, skipped, unique_rows, occurrence_rows = load_input(
        input_path,
        side_filter=args.side,
        expand_count_rows=expand_count_rows,
    )
    print(f"Loaded rows used for balancing: {len(y_raw):,}")
    print(f"Unique input rows read: {unique_rows:,}")
    if input_format == "csv":
        print(f"Occurrence rows from count column: {occurrence_rows:,}")
    print(f"Skipped rows: {skipped:,}; tensor shape: {X_raw.shape}")

    raw_counts = print_distribution("RAW DISTRIBUTION BEFORE BALANCING", y_raw)
    X_final, y_final, targets = balance_arrays(
        X_raw,
        y_raw,
        strategy=args.strategy,
        custom_targets=custom_targets,
        seed=args.seed,
        allow_undersample=allow_undersample,
    )
    final_counts = print_distribution("FINAL DISTRIBUTION AFTER BALANCING", y_final)
    print_comparison(raw_counts, final_counts)

    save_final_npz(
        output_path,
        X_final,
        y_final,
        input_file=input_path,
        input_format=input_format,
        skipped_rows=skipped,
        unique_input_rows=unique_rows,
        occurrence_input_rows=occurrence_rows,
        side_filter=args.side,
        expand_count_rows=expand_count_rows,
        strategy=args.strategy,
        seed=args.seed,
        raw_counts=raw_counts,
        final_counts=final_counts,
        targets=targets,
    )
    show_samples(X_final, y_final, args.samples)
    print("\nDone.")


if __name__ == "__main__":
    main()
