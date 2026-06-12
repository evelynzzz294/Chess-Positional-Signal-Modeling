"""
Build a compact doubled-pawns dataset from PGN files.

Labels:
    0 = no doubled-pawn files
    1 = exactly one file with exactly two same-side pawns
    2 = two or more doubled-pawn files, or any file with three or more pawns

The script replays mainline PGN positions, extracts selected-side pawn-only
board FENs, resolves duplicate/conflicting labels, optionally downsizes
overrepresented classes, optionally adds conservative synthetic examples,
validates the output, and saves separate CSV files for white and/or black.

Compact FENs are board-only piece-placement strings. They keep only
selected-side pawns because the label depends only on selected-side pawn
file occupancy.

Outputs:
    double_pawns_white.csv
    double_pawns_black.csv

Required packages:
    python-chess
    pandas
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import math
import random
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import chess
import chess.pgn
import pandas as pd


# =============================================================================
# User settings
# =============================================================================

# Choose: "white", "black", or "both"
SIDE_TO_ANALYZE = "both"

PGN_FILES = [
    Path("data/pgn/games.pgn"),
]

OUTPUT_DIR = Path("data/datasets")
OUTPUT_PREFIX = "double_pawns"

MAX_GAMES_PER_FILE: Optional[int] = None
INCLUDE_INITIAL_POSITION = True
RUN_FEATURE_LOGIC_SELF_TEST = True

# If the same side+compact FEN somehow receives more than one category, choose
# one of: "majority", "drop", or "keep". For doubled pawns, conflicts should be
# rare/zero because the compact FEN contains all label-relevant information.
CONFLICT_POLICY = "majority"
DEDUPLICATE_FINAL_FENS = True
ADD_SYNTHETIC_FLAG_COLUMN = True


# =============================================================================
# Synthetic augmentation settings
# =============================================================================

ENABLE_SYNTHETIC_AUGMENTATION = True
SYNTHETIC_MIN_CATEGORY_FRACTION = 0.10
SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY = 5_000
SYNTHETIC_RANDOM_SEED = 42

# Conservative synthetic options.
SYNTHETIC_USE_FILE_MIRROR = True
SYNTHETIC_USE_SMALL_PAWN_SHIFTS = True
SYNTHETIC_USE_SINGLE_PAWN_RELOCATION = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 100
SYNTHETIC_COUNT_VALUE = 1


# =============================================================================
# Category downsizing settings
# =============================================================================

ENABLE_CATEGORY_DOWNSIZING = True
CATEGORY_DOWNSIZE_THRESHOLD_ROWS = 80_000
CATEGORY_DOWNSIZE_TARGET_ROWS = 80_000
CATEGORY_DOWNSIZE_RANDOM_SEED = 42

# If any side/category still needs synthetic rows after the normal 80k cap,
# optionally apply a second pre-synthetic cap to reduce majority classes before
# synthetic augmentation. This makes the later synthetic step smaller and keeps
# synthetic rows focused on truly rare categories.
ENABLE_EXTRA_40K_DOWNSIZING_BEFORE_SYNTHETIC_IF_NEEDED = True
EXTRA_PRE_SYNTHETIC_DOWNSIZE_THRESHOLD_ROWS = 40_000
EXTRA_PRE_SYNTHETIC_DOWNSIZE_TARGET_ROWS = 40_000


# =============================================================================
# Raw-FEN support count settings
# =============================================================================

# raw_fen_count helps you know how many distinct full-board piece placements
# collapsed into the same compact pawn-only FEN. It is used for reporting only;
# downsizing is random per the requested 80k cap.
TRACK_RAW_FEN_COUNT_FOR_SELECTION = True
RAW_FEN_COUNT_MODE = "board_fen"  # choose: "board_fen" or "full_fen"
RAW_FEN_COUNT_STORE_HASHES = True
RAW_FEN_HASH_DIGEST_SIZE = 8


# =============================================================================
# Basic helpers
# =============================================================================

def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def selected_colors(side: str) -> List[chess.Color]:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return [chess.WHITE]
    if side_clean == "black":
        return [chess.BLACK]
    if side_clean == "both":
        return [chess.WHITE, chess.BLACK]
    raise ValueError("SIDE_TO_ANALYZE must be 'white', 'black', or 'both'.")


def opposite_color(color: chess.Color) -> chess.Color:
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def opposite_side_name(side: str) -> str:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return "black"
    if side_clean == "black":
        return "white"
    raise ValueError("side must be 'white' or 'black'.")


def color_from_side(side: str) -> chess.Color:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return chess.WHITE
    if side_clean == "black":
        return chess.BLACK
    raise ValueError("side must be 'white' or 'black'.")


# =============================================================================
# Doubled-pawn feature logic
# =============================================================================

def pawn_file_counts(board: chess.Board, color: chess.Color) -> Tuple[int, ...]:
    """Return an 8-item tuple with selected-side pawn count on each file."""
    counts = [0] * 8
    for square in board.pieces(chess.PAWN, color):
        counts[chess.square_file(square)] += 1
    return tuple(counts)


def doubled_pawn_files_from_counts(file_counts: Sequence[int]) -> Tuple[int, ...]:
    """Return file indices where the side has two or more pawns."""
    return tuple(file_idx for file_idx, count in enumerate(file_counts) if count >= 2)


def count_doubled_pawn_files(board: chess.Board, color: chess.Color) -> int:
    """Return the number of files containing two or more selected-side pawns."""
    return len(doubled_pawn_files_from_counts(pawn_file_counts(board, color)))


def categorize_double_pawns(board: chess.Board, color: chess.Color) -> Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]:
    """
    Return doubled-pawn category, doubled-file count, doubled files, and all file counts.

    Categories:
        0 = no doubled-pawn files
        1 = exactly one doubled-pawn file, and that file has exactly two pawns
        2 = two or more doubled-pawn files, OR any file has three or more pawns
    """
    file_counts = pawn_file_counts(board, color)
    doubled_files = doubled_pawn_files_from_counts(file_counts)
    doubled_file_count = len(doubled_files)
    has_tripled_or_more = any(count >= 3 for count in file_counts)

    if doubled_file_count == 0:
        category = 0
    elif doubled_file_count == 1 and not has_tripled_or_more:
        category = 1
    else:
        category = 2

    return category, doubled_file_count, doubled_files, file_counts


# =============================================================================
# Compact FEN generation
# =============================================================================

def compact_board_fen_for_double_pawns(board: chess.Board, color: chess.Color) -> str:
    """
    Create a board-only compact FEN for the selected side's doubled-pawn feature.

    Only selected-side pawns are kept. All other pieces and all opponent pawns
    are removed. The result intentionally omits turn, castling rights,
    en-passant, and clocks.
    """
    keep_squares = set(board.pieces(chess.PAWN, color))
    ranks: List[str] = []

    for rank_idx in range(7, -1, -1):
        empty_count = 0
        rank_text = ""

        for file_idx in range(8):
            square = chess.square(file_idx, rank_idx)
            piece = board.piece_at(square)

            if piece is not None and square in keep_squares:
                if empty_count:
                    rank_text += str(empty_count)
                    empty_count = 0
                rank_text += piece.symbol()
            else:
                empty_count += 1

        if empty_count:
            rank_text += str(empty_count)

        ranks.append(rank_text or "8")

    return "/".join(ranks)


def board_from_fen_or_board_fen(fen: str) -> chess.Board:
    """Accept either a full FEN or a board-only FEN."""
    fen_clean = fen.strip()

    try:
        return chess.Board(fen_clean)
    except ValueError:
        board = chess.Board(None)
        board.set_board_fen(fen_clean.split()[0])
        return board


def compact_board_from_fen(board_fen: str) -> chess.Board:
    """Create a python-chess board from a board-only compact FEN."""
    board = chess.Board(None)
    board.set_board_fen(board_fen.strip())
    return board


def simplify_fen_for_double_pawns_model(fen: str, side: str) -> str:
    """
    Simplify any full FEN with the same rule used for dataset generation.

    Args:
        fen:  A full legal FEN, or a board-only FEN accepted by python-chess.
        side: "white" or "black". Do not use "both" for a single model input.

    Returns:
        Board-only compact FEN containing selected-side pawns only.
    """
    color = color_from_side(side)
    board = board_from_fen_or_board_fen(fen)
    return compact_board_fen_for_double_pawns(board, color)


# =============================================================================
# PGN processing and DataFrame creation
# =============================================================================

RawFenSetMap = Dict[Tuple[str, str, int], Set[Hashable]]


def raw_fen_identifier_for_count(board: chess.Board) -> Hashable:
    """
    Return the raw-position identifier used for raw_fen_count.

    RAW_FEN_COUNT_MODE options:
        "board_fen": piece placement only before simplification
        "full_fen" : full python-chess FEN including side to move, castling,
                     en-passant, and clocks
    """
    mode = RAW_FEN_COUNT_MODE.lower().strip()
    if mode == "board_fen":
        raw_text = board.board_fen()
    elif mode == "full_fen":
        raw_text = board.fen()
    else:
        raise ValueError('RAW_FEN_COUNT_MODE must be "board_fen" or "full_fen".')

    if RAW_FEN_COUNT_STORE_HASHES:
        return hashlib.blake2b(
            raw_text.encode("utf-8"),
            digest_size=int(RAW_FEN_HASH_DIGEST_SIZE),
        ).digest()

    return raw_text


def add_board_position_to_counter(
    counter: Counter,
    raw_fen_sets: RawFenSetMap,
    board: chess.Board,
    colors: Sequence[chess.Color],
) -> None:
    """Add one board position for each selected side."""
    raw_fen_id = raw_fen_identifier_for_count(board) if TRACK_RAW_FEN_COUNT_FOR_SELECTION else None

    for color in colors:
        category, _, _, _ = categorize_double_pawns(board, color)
        compact_fen = compact_board_fen_for_double_pawns(board, color)
        key = (color_name(color), compact_fen, category)
        counter[key] += 1

        if TRACK_RAW_FEN_COUNT_FOR_SELECTION:
            raw_fen_sets.setdefault(key, set()).add(raw_fen_id)


def process_pgn_files(pgn_files: Iterable[Path], colors: Sequence[chess.Color]) -> Tuple[Counter, RawFenSetMap, Dict[str, int]]:
    """Read PGN files, replay mainlines, and count compact FEN/category rows."""
    counter: Counter = Counter()
    raw_fen_sets: RawFenSetMap = {}
    total_games = 0
    total_board_positions = 0
    total_side_positions = 0

    for pgn_file_path in pgn_files:
        if not pgn_file_path.exists():
            print(f"WARNING: file not found, skipped: {pgn_file_path}")
            continue

        games_in_file = 0
        board_positions_in_file = 0

        with pgn_file_path.open("r", encoding="utf-8", errors="replace") as pgn_file:
            while True:
                if MAX_GAMES_PER_FILE is not None and games_in_file >= MAX_GAMES_PER_FILE:
                    break

                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                board = game.board()
                games_in_file += 1
                total_games += 1

                if INCLUDE_INITIAL_POSITION:
                    add_board_position_to_counter(counter, raw_fen_sets, board, colors)
                    board_positions_in_file += 1
                    total_board_positions += 1
                    total_side_positions += len(colors)

                for move in game.mainline_moves():
                    board.push(move)
                    add_board_position_to_counter(counter, raw_fen_sets, board, colors)
                    board_positions_in_file += 1
                    total_board_positions += 1
                    total_side_positions += len(colors)

        print(
            f"Finished {pgn_file_path} | "
            f"games={games_in_file:,}, board_positions={board_positions_in_file:,}"
        )

    print(
        f"\nRaw read complete: games={total_games:,}, "
        f"board_positions={total_board_positions:,}, "
        f"side_positions={total_side_positions:,}"
    )

    stats = {
        "total_games": total_games,
        "total_board_positions": total_board_positions,
        "total_side_positions": total_side_positions,
    }
    return counter, raw_fen_sets, stats


def counter_to_dataframe(counter: Counter, raw_fen_sets: Optional[RawFenSetMap] = None) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for (side, fen, category), count in counter.items():
        key = (side, fen, category)
        raw_fen_count = len(raw_fen_sets.get(key, set())) if raw_fen_sets is not None else int(count)
        rows.append({
            "side": side,
            "fen": fen,
            "category": int(category),
            "count": int(count),
            "raw_fen_count": int(raw_fen_count),
        })

    columns = ["side", "fen", "category", "count", "raw_fen_count"]
    if not rows:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(rows, columns=columns)


# =============================================================================
# Conflict handling and final deduplication
# =============================================================================

def resolve_label_conflicts(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Resolve cases where the same side+compact FEN has multiple labels.

    For doubled pawns this should normally be zero because selected-side pawns
    fully determine the label. The policy is still included for consistency with
    related dataset builders.
    """
    if df.empty:
        return df.copy(), 0

    label_counts = df.groupby(["side", "fen"])["category"].nunique().reset_index(name="n_labels")
    conflict_keys = label_counts[label_counts["n_labels"] > 1][["side", "fen"]]
    num_conflicts = int(len(conflict_keys))

    if num_conflicts == 0 or CONFLICT_POLICY == "keep":
        return df.copy(), num_conflicts

    if CONFLICT_POLICY == "drop":
        conflict_keys = conflict_keys.assign(_conflict=True)
        df2 = df.merge(conflict_keys, on=["side", "fen"], how="left")
        df2 = df2[df2["_conflict"].isna()].drop(columns=["_conflict"])
        return df2.reset_index(drop=True), num_conflicts

    if CONFLICT_POLICY == "majority":
        # True majority policy: largest PGN occurrence count wins first.
        df2 = df.sort_values(
            by=["side", "fen", "count", "raw_fen_count", "category"],
            ascending=[True, True, False, False, True],
        )
        df2 = df2.drop_duplicates(subset=["side", "fen"], keep="first")
        return df2.reset_index(drop=True), num_conflicts

    raise ValueError("CONFLICT_POLICY must be 'majority', 'drop', or 'keep'.")


def filter_output_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder for optional feature-specific filtering.

    Doubled-pawn labels are simple and compact, so no minimum occurrence filter
    is applied by default. This keeps the logic flow parallel to related builders.
    """
    return df.copy()


def remove_duplicate_fens(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Guarantee one row per side+FEN in the final output.

    Policy:
        1) Exact side+FEN+category duplicates are collapsed by summing counts.
        2) If a side+FEN still has multiple categories, keep one row using:
             - larger occurrence count
             - larger raw_fen_count
             - real row before synthetic row
             - smaller category as a stable final tie-breaker
    """
    if df.empty or not DEDUPLICATE_FINAL_FENS:
        return df.copy(), 0

    before_rows = int(len(df))
    work = df.copy()
    had_synthetic_col = "synthetic" in work.columns

    if "raw_fen_count" not in work.columns:
        work["raw_fen_count"] = work["count"]
    if not had_synthetic_col:
        work["synthetic"] = False

    collapsed = (
        work.groupby(["side", "fen", "category"], as_index=False)
        .agg(
            count=("count", "sum"),
            raw_fen_count=("raw_fen_count", "sum"),
            synthetic=("synthetic", "all"),
        )
    )

    collapsed = collapsed.sort_values(
        by=["side", "fen", "count", "raw_fen_count", "synthetic", "category"],
        ascending=[True, True, False, False, True, True],
    )
    deduped = collapsed.drop_duplicates(subset=["side", "fen"], keep="first").reset_index(drop=True)

    if not had_synthetic_col:
        deduped = deduped.drop(columns=["synthetic"])

    removed = before_rows - int(len(deduped))
    return deduped, removed


# =============================================================================
# Category downsizing
# =============================================================================

def random_state_for_group(side: str, category: int, stage: str) -> int:
    side_offset = 0 if side == "white" else 10_000
    stage_offset_map = {
        "before_synthetic": 0,
        "pre_synthetic_extra_40k": 50_000,
        "final_safety": 100_000,
    }
    stage_offset = stage_offset_map.get(stage, 200_000 + sum(ord(ch) for ch in stage) % 10_000)
    return CATEGORY_DOWNSIZE_RANDOM_SEED + side_offset + 100 * int(category) + stage_offset


def downsize_by_side_category(
    df: pd.DataFrame,
    stage: str,
    threshold_rows: Optional[int] = None,
    target_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Randomly cap each side/category group at the requested target row count."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_CATEGORY_DOWNSIZING:
        return df.copy(), report

    threshold = int(CATEGORY_DOWNSIZE_THRESHOLD_ROWS if threshold_rows is None else threshold_rows)
    target = int(CATEGORY_DOWNSIZE_TARGET_ROWS if target_rows is None else target_rows)
    if threshold <= 0 or target <= 0:
        raise ValueError("downsizing threshold_rows and target_rows must be positive.")

    kept_groups: List[pd.DataFrame] = []

    for (side, category), group_df in df.groupby(["side", "category"], sort=True):
        before_rows = int(len(group_df))

        if before_rows >= threshold and before_rows > target:
            seed = random_state_for_group(str(side), int(category), stage)
            kept = group_df.sample(n=target, random_state=seed).copy()
            note = "randomly capped"
        else:
            seed = None
            kept = group_df.copy()
            note = "not needed"

        after_rows = int(len(kept))
        kept_groups.append(kept)

        report.append({
            "stage": stage,
            "side": side,
            "category": int(category),
            "threshold_rows": threshold,
            "target_rows": target,
            "before_rows": before_rows,
            "after_rows": after_rows,
            "removed_rows": before_rows - after_rows,
            "random_seed": seed,
            "note": note,
        })

    if not kept_groups:
        return df.copy(), report

    return pd.concat(kept_groups, ignore_index=True), report


# =============================================================================
# Synthetic augmentation for rare categories
# =============================================================================

def clone_piece_board(board: chess.Board) -> chess.Board:
    """Clone only piece placement. Turn/castling/check legality are irrelevant."""
    clone = chess.Board(None)
    for square, piece in board.piece_map().items():
        clone.set_piece_at(square, chess.Piece(piece.piece_type, piece.color))
    return clone


def canonical_compact_board(board: chess.Board, selected_color: chess.Color) -> chess.Board:
    """Re-apply the doubled-pawn compact-FEN rule to any piece-placement board."""
    compact_fen = compact_board_fen_for_double_pawns(board, selected_color)
    return compact_board_from_fen(compact_fen)


def file_mirror_square(square: chess.Square) -> chess.Square:
    """Mirror a square left-right: a-file <-> h-file, b-file <-> g-file, etc."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(7 - file_idx, rank_idx)


def file_mirror_board(board: chess.Board) -> chess.Board:
    """Mirror a compact board left-right while preserving piece colors."""
    mirrored = chess.Board(None)
    for square, piece in board.piece_map().items():
        mirrored.set_piece_at(
            file_mirror_square(square),
            chess.Piece(piece.piece_type, piece.color),
        )
    return mirrored


def rank_flip_square(square: chess.Square) -> chess.Square:
    """Flip a square vertically: rank 1 <-> rank 8, rank 2 <-> rank 7, etc."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(file_idx, 7 - rank_idx)


def rank_flip_and_swap_colors_board(board: chess.Board) -> chess.Board:
    """
    Convert a white compact pattern into the analogous black compact pattern,
    or a black compact pattern into the analogous white compact pattern.
    """
    transformed = chess.Board(None)
    for square, piece in board.piece_map().items():
        transformed.set_piece_at(
            rank_flip_square(square),
            chess.Piece(piece.piece_type, opposite_color(piece.color)),
        )
    return transformed


def legal_synthetic_pawn_squares() -> List[chess.Square]:
    """Return non-promotion-rank squares where compact synthetic pawns may sit."""
    return [
        chess.square(file_idx, rank_idx)
        for file_idx in range(8)
        for rank_idx in range(1, 7)
    ]


def pawn_shift_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """
    Return conservative one-square vertical pawn-shift destinations.

    This is a small static-position perturbation, not a legal-move generator.
    The generated board is accepted only if the recomputed doubled-pawn category
    stays unchanged.
    """
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    for dr in (-1, 1):
        new_rank = rank_idx + dr
        # Avoid placing pawns on first/eighth ranks in synthetic compact FENs.
        if not 1 <= new_rank <= 6:
            continue

        dest = chess.square(file_idx, new_rank)
        if board.piece_at(dest) is None:
            destinations.append(dest)

    return destinations


def random_vertical_shift_compact_board(
    board: chess.Board,
    selected_color: chess.Color,
    rng: random.Random,
) -> Optional[chess.Board]:
    """Move one selected-side pawn one rank up/down if an empty square exists."""
    mutated = clone_piece_board(board)
    pawn_squares = list(mutated.pieces(chess.PAWN, selected_color))
    rng.shuffle(pawn_squares)

    for square in pawn_squares:
        destinations = pawn_shift_destinations(mutated, square)
        if not destinations:
            continue

        dest = rng.choice(destinations)
        mutated.remove_piece_at(square)
        mutated.set_piece_at(dest, chess.Piece(chess.PAWN, selected_color))
        return mutated

    return None


def random_relocation_compact_board(
    board: chess.Board,
    selected_color: chess.Color,
    rng: random.Random,
) -> Optional[chess.Board]:
    """
    Move one pawn to another empty non-promotion square.

    This intentionally allows changing files, but candidates are still accepted
    only after category recomputation confirms that the label is unchanged.
    """
    mutated = clone_piece_board(board)
    pawn_squares = list(mutated.pieces(chess.PAWN, selected_color))
    if not pawn_squares:
        return None

    empty_squares = [sq for sq in legal_synthetic_pawn_squares() if mutated.piece_at(sq) is None]
    if not empty_squares:
        return None

    source = rng.choice(pawn_squares)
    destination = rng.choice(empty_squares)
    mutated.remove_piece_at(source)
    mutated.set_piece_at(destination, chess.Piece(chess.PAWN, selected_color))
    return mutated


def random_mutated_compact_board(
    board: chess.Board,
    selected_color: chess.Color,
    rng: random.Random,
) -> Optional[chess.Board]:
    """Apply one conservative synthetic mutation to a compact pawn board."""
    mutation_choices = []
    if SYNTHETIC_USE_SMALL_PAWN_SHIFTS:
        mutation_choices.append("vertical_shift")
    if SYNTHETIC_USE_SINGLE_PAWN_RELOCATION:
        mutation_choices.append("relocation")

    if not mutation_choices:
        return None

    rng.shuffle(mutation_choices)
    for choice in mutation_choices:
        if choice == "vertical_shift":
            mutated = random_vertical_shift_compact_board(board, selected_color, rng)
        else:
            mutated = random_relocation_compact_board(board, selected_color, rng)

        if mutated is not None:
            return mutated

    return None


def needed_synthetic_rows(current: int, total: int, threshold: float) -> int:
    """
    Return n such that (current + n) / (total + n) >= threshold.

    Each synthetic row contributes one row because SYNTHETIC_COUNT_VALUE=1.
    """
    if total <= 0:
        return 0

    if current / total >= threshold:
        return 0

    required = (threshold * total - current) / (1.0 - threshold)
    return max(0, math.ceil(required))


def synthetic_need_report(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Return side/category groups that would need synthetic rows."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_SYNTHETIC_AUGMENTATION:
        return report

    if not 0 < SYNTHETIC_MIN_CATEGORY_FRACTION < 1:
        raise ValueError("SYNTHETIC_MIN_CATEGORY_FRACTION must be between 0 and 1.")

    for side in sorted(df["side"].dropna().unique().tolist()):
        side_df = df[df["side"] == side]
        total = int(len(side_df))
        for category in [0, 1, 2]:
            current = int(len(side_df[side_df["category"] == category]))
            before_fraction = current / total if total else 0.0
            needed_uncapped = needed_synthetic_rows(current, total, SYNTHETIC_MIN_CATEGORY_FRACTION)
            needed_capped = min(needed_uncapped, int(SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY))
            if needed_capped > 0:
                report.append({
                    "side": side,
                    "category": category,
                    "current_rows": current,
                    "side_total_rows": total,
                    "before_fraction": before_fraction,
                    "needed_uncapped": needed_uncapped,
                    "needed_capped": needed_capped,
                })

    return report


def apply_extra_40k_downsizing_if_synthetic_needed(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[Dict[str, object]]]:
    """
    If synthetic rows are still needed after the normal 80k cap, apply a second
    pre-synthetic cap to 40k before synthetic generation starts.
    """
    need_report = synthetic_need_report(df)

    if not ENABLE_EXTRA_40K_DOWNSIZING_BEFORE_SYNTHETIC_IF_NEEDED or not need_report:
        return df.copy(), [], need_report

    downsized_df, downsize_report = downsize_by_side_category(
        df,
        stage="pre_synthetic_extra_40k",
        threshold_rows=EXTRA_PRE_SYNTHETIC_DOWNSIZE_THRESHOLD_ROWS,
        target_rows=EXTRA_PRE_SYNTHETIC_DOWNSIZE_TARGET_ROWS,
    )
    return downsized_df, downsize_report, need_report


def synthetic_row_from_board(side: str, board: chess.Board, category: int) -> Dict[str, object]:
    color = color_from_side(side)
    compact_fen = compact_board_fen_for_double_pawns(board, color)
    row: Dict[str, object] = {
        "side": side,
        "fen": compact_fen,
        "category": int(category),
        "count": int(SYNTHETIC_COUNT_VALUE),
        # Synthetic rows do not correspond to raw PGN positions.
        "raw_fen_count": 0,
    }
    if ADD_SYNTHETIC_FLAG_COLUMN:
        row["synthetic"] = True
    return row


def maybe_add_synthetic_board(
    candidate_board: chess.Board,
    existing_fens: Set[str],
    new_rows: List[Dict[str, object]],
    side: str,
    category: int,
    color: chess.Color,
) -> bool:
    """Accept a synthetic candidate only if it is new and its recomputed label matches."""
    candidate_board = canonical_compact_board(candidate_board, color)
    compact_fen = candidate_board.board_fen()

    if compact_fen in existing_fens:
        return False

    recomputed_category, _, _, _ = categorize_double_pawns(candidate_board, color)
    if recomputed_category != category:
        return False

    existing_fens.add(compact_fen)
    new_rows.append(synthetic_row_from_board(side, candidate_board, category))
    return True


def generate_same_side_file_mirror_rows_for_category(
    working_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    side: str,
    category: int,
    n_needed: int,
) -> List[Dict[str, object]]:
    """Priority 1: generate same-side rows using left-right file mirror only."""
    if n_needed <= 0 or seed_df.empty or not SYNTHETIC_USE_FILE_MIRROR:
        return []

    color = color_from_side(side)
    existing_fens: Set[str] = set(working_df.loc[working_df["side"] == side, "fen"])
    new_rows: List[Dict[str, object]] = []

    for fen in seed_df["fen"].tolist():
        if len(new_rows) >= n_needed:
            break
        try:
            board = compact_board_from_fen(fen)
        except ValueError:
            continue
        maybe_add_synthetic_board(file_mirror_board(board), existing_fens, new_rows, side, category, color)

    return new_rows


def generate_same_side_random_mutation_rows_for_category(
    working_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Priority 3: generate same-side rows using random conservative mutations."""
    if n_needed <= 0 or seed_df.empty:
        return []
    if not (SYNTHETIC_USE_SMALL_PAWN_SHIFTS or SYNTHETIC_USE_SINGLE_PAWN_RELOCATION):
        return []

    color = color_from_side(side)
    existing_fens: Set[str] = set(working_df.loc[working_df["side"] == side, "fen"])
    new_rows: List[Dict[str, object]] = []
    seed_fens = seed_df["fen"].tolist()
    max_attempts = max(1, n_needed * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE)
    attempts = 0

    while len(new_rows) < n_needed and attempts < max_attempts:
        attempts += 1
        fen = rng.choice(seed_fens)

        try:
            board = compact_board_from_fen(fen)
        except ValueError:
            continue

        mutated = board
        for _ in range(rng.randint(1, 3)):
            next_board = random_mutated_compact_board(mutated, color, rng)
            if next_board is None:
                break
            mutated = next_board

        maybe_add_synthetic_board(mutated, existing_fens, new_rows, side, category, color)

    return new_rows


def generate_opposite_side_mimic_rows_for_category(
    working_df: pd.DataFrame,
    opposite_seed_df: pd.DataFrame,
    target_side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
    allow_random_mutations: bool = False,
) -> List[Dict[str, object]]:
    """
    Priority 2 or 4: generate target-side rows by mimicking opposite-side rows.

    With allow_random_mutations=False, this only uses deterministic rank-flip +
    color-swap, plus optional file mirror. With allow_random_mutations=True, it
    mutates transformed templates only after deterministic methods were tried.
    """
    if n_needed <= 0 or opposite_seed_df.empty:
        return []

    target_color = color_from_side(target_side)
    existing_fens: Set[str] = set(working_df.loc[working_df["side"] == target_side, "fen"])
    new_rows: List[Dict[str, object]] = []
    transformed_boards: List[chess.Board] = []

    # Deterministic cross-side transformation.
    for fen in opposite_seed_df["fen"].tolist():
        if len(new_rows) >= n_needed:
            break

        try:
            opposite_board = compact_board_from_fen(fen)
        except ValueError:
            continue

        transformed = rank_flip_and_swap_colors_board(opposite_board)
        transformed_boards.append(transformed)
        maybe_add_synthetic_board(transformed, existing_fens, new_rows, target_side, category, target_color)

        if len(new_rows) >= n_needed:
            break

        if SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR:
            maybe_add_synthetic_board(
                file_mirror_board(transformed),
                existing_fens,
                new_rows,
                target_side,
                category,
                target_color,
            )

    # Random mutations of transformed opposite-side templates are intentionally last.
    if (
        allow_random_mutations
        and len(new_rows) < n_needed
        and transformed_boards
        and (SYNTHETIC_USE_SMALL_PAWN_SHIFTS or SYNTHETIC_USE_SINGLE_PAWN_RELOCATION)
    ):
        max_attempts = max(1, (n_needed - len(new_rows)) * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE)
        attempts = 0

        while len(new_rows) < n_needed and attempts < max_attempts:
            attempts += 1
            board = rng.choice(transformed_boards)

            mutated = board
            for _ in range(rng.randint(1, 3)):
                next_board = random_mutated_compact_board(mutated, target_color, rng)
                if next_board is None:
                    break
                mutated = next_board

            maybe_add_synthetic_board(mutated, existing_fens, new_rows, target_side, category, target_color)

    return new_rows


def add_synthetic_samples_for_rare_categories(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Add synthetic rows when a side/category is below the configured threshold."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_SYNTHETIC_AUGMENTATION:
        return df.copy(), report

    if not 0 < SYNTHETIC_MIN_CATEGORY_FRACTION < 1:
        raise ValueError("SYNTHETIC_MIN_CATEGORY_FRACTION must be between 0 and 1.")

    rng = random.Random(SYNTHETIC_RANDOM_SEED)
    working_df = df.copy()

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" not in working_df.columns:
        working_df["synthetic"] = False

    sides_present = sorted(working_df["side"].dropna().unique().tolist())

    for side in sides_present:
        for category in [0, 1, 2]:
            side_df = working_df[working_df["side"] == side]
            category_df = side_df[side_df["category"] == category]

            total = int(len(side_df))
            current = int(len(category_df))
            before_fraction = current / total if total else 0.0
            n_needed = needed_synthetic_rows(current, total, SYNTHETIC_MIN_CATEGORY_FRACTION)
            n_needed = min(n_needed, int(SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY))

            if n_needed <= 0:
                report.append({
                    "side": side,
                    "category": category,
                    "before_fraction": before_fraction,
                    "needed": 0,
                    "generated": 0,
                    "generated_same_side": 0,
                    "generated_opposite_mimic": 0,
                    "generated_same_side_file_mirror": 0,
                    "generated_opposite_mimic_direct": 0,
                    "generated_same_side_random": 0,
                    "generated_opposite_mimic_random": 0,
                    "priority_order": "not needed",
                    "note": "already above threshold",
                })
                continue

            new_rows: List[Dict[str, object]] = []
            generated_same_side_file_mirror = 0
            generated_opposite_mimic_direct = 0
            generated_same_side_random = 0
            generated_opposite_mimic_random = 0

            def append_rows(rows: List[Dict[str, object]]) -> None:
                nonlocal working_df, new_rows
                if not rows:
                    return
                new_rows.extend(rows)
                working_df = pd.concat([working_df, pd.DataFrame(rows)], ignore_index=True)

            # Priority 1: same-side left-right file mirror.
            if not category_df.empty:
                rows = generate_same_side_file_mirror_rows_for_category(
                    working_df=working_df,
                    seed_df=category_df,
                    side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                )
                generated_same_side_file_mirror = len(rows)
                append_rows(rows)

            # Priority 2: opposite-side mimic before any random mutation.
            if (
                SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC
                and len(new_rows) < n_needed
                and {"white", "black"}.issubset(set(working_df["side"].unique()))
            ):
                other_side = opposite_side_name(side)
                opposite_seed_df = working_df[
                    (working_df["side"] == other_side)
                    & (working_df["category"] == category)
                ]
                rows = generate_opposite_side_mimic_rows_for_category(
                    working_df=working_df,
                    opposite_seed_df=opposite_seed_df,
                    target_side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                    rng=rng,
                    allow_random_mutations=False,
                )
                generated_opposite_mimic_direct = len(rows)
                append_rows(rows)

            # Priority 3: same-side random vertical shifts / relocation.
            if len(new_rows) < n_needed and not category_df.empty:
                rows = generate_same_side_random_mutation_rows_for_category(
                    working_df=working_df,
                    seed_df=category_df,
                    side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                    rng=rng,
                )
                generated_same_side_random = len(rows)
                append_rows(rows)

            # Priority 4: random mutations of opposite-side mimic templates.
            if (
                SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC
                and len(new_rows) < n_needed
                and {"white", "black"}.issubset(set(working_df["side"].unique()))
            ):
                other_side = opposite_side_name(side)
                opposite_seed_df = working_df[
                    (working_df["side"] == other_side)
                    & (working_df["category"] == category)
                ]
                rows = generate_opposite_side_mimic_rows_for_category(
                    working_df=working_df,
                    opposite_seed_df=opposite_seed_df,
                    target_side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                    rng=rng,
                    allow_random_mutations=True,
                )
                generated_opposite_mimic_random = len(rows)
                append_rows(rows)

            generated_same_side = generated_same_side_file_mirror + generated_same_side_random
            generated_opposite_mimic = generated_opposite_mimic_direct + generated_opposite_mimic_random

            if len(new_rows) >= n_needed:
                note = "ok"
            elif category_df.empty and generated_opposite_mimic == 0:
                note = "partial: no same-side seeds and no usable opposite-side mimic seeds"
            elif generated_opposite_mimic > 0:
                note = "partial: prioritized mimic helped but could not safely generate enough rows"
            else:
                note = "partial: could not safely generate enough rows"

            report.append({
                "side": side,
                "category": category,
                "before_fraction": before_fraction,
                "needed": n_needed,
                "generated": len(new_rows),
                "generated_same_side": generated_same_side,
                "generated_opposite_mimic": generated_opposite_mimic,
                "generated_same_side_file_mirror": generated_same_side_file_mirror,
                "generated_opposite_mimic_direct": generated_opposite_mimic_direct,
                "generated_same_side_random": generated_same_side_random,
                "generated_opposite_mimic_random": generated_opposite_mimic_random,
                "priority_order": "same-side mirror -> opposite mimic -> same-side random -> opposite mimic random",
                "note": note,
            })

    return working_df, report


# =============================================================================
# Validation, output, and summary
# =============================================================================

def allowed_piece_symbols_for_side(side: str) -> Set[str]:
    """Return piece symbols allowed in compact doubled-pawns FENs."""
    side_clean = side.lower().strip()
    if side_clean == "white":
        return {"P"}
    if side_clean == "black":
        return {"p"}
    raise ValueError("side must be 'white' or 'black'.")


def validate_compact_fen_piece_content(df: pd.DataFrame) -> None:
    """Raise an error if a final compact FEN contains non-selected-side pawns."""
    if df.empty:
        return

    non_piece_chars = set("12345678/")
    invalid_examples: List[Dict[str, object]] = []

    for row in df[["side", "fen"]].itertuples(index=False):
        allowed = allowed_piece_symbols_for_side(str(row.side))
        pieces_in_fen = set(str(row.fen)) - non_piece_chars
        invalid = pieces_in_fen - allowed
        if invalid:
            invalid_examples.append({
                "side": row.side,
                "fen": row.fen,
                "invalid_symbols": "".join(sorted(invalid)),
                "allowed_symbols": "".join(sorted(allowed)),
            })
            if len(invalid_examples) >= 5:
                break

    if invalid_examples:
        example_text = pd.DataFrame(invalid_examples).to_string(index=False)
        raise ValueError(
            "Compact FEN piece-content validation failed. Examples:\n" + example_text
        )

    print("\nCompact FEN piece-content check passed.")
    for side in sorted(df["side"].unique()):
        allowed = "".join(sorted(allowed_piece_symbols_for_side(str(side))))
        print(f"  {side} rows allowed piece symbols: {allowed}")


def validate_category_matches_fen(df: pd.DataFrame) -> None:
    """Raise an error if a row's category does not match its compact FEN."""
    if df.empty:
        return

    bad_rows: List[Dict[str, object]] = []
    for row in df[["side", "fen", "category"]].itertuples(index=False):
        side = str(row.side)
        color = color_from_side(side)
        board = compact_board_from_fen(str(row.fen))
        recomputed, doubled_file_count, doubled_files, file_counts = categorize_double_pawns(board, color)
        if int(row.category) != int(recomputed):
            bad_rows.append({
                "side": side,
                "fen": row.fen,
                "stored_category": int(row.category),
                "recomputed_category": int(recomputed),
                "doubled_file_count": int(doubled_file_count),
                "doubled_files": doubled_files,
                "file_counts": file_counts,
            })
            if len(bad_rows) >= 5:
                break

    if bad_rows:
        example_text = pd.DataFrame(bad_rows).to_string(index=False)
        raise ValueError("Category/FEN validation failed. Examples:\n" + example_text)

    print("Doubled-pawn category recomputation check passed.")



def run_feature_logic_self_test() -> None:
    """Check the core doubled-pawn labels before processing PGNs."""
    def board_with_white_pawns(squares: Sequence[str]) -> chess.Board:
        board = chess.Board(None)
        for square_name in squares:
            board.set_piece_at(chess.parse_square(square_name), chess.Piece(chess.PAWN, chess.WHITE))
        return board

    test_cases = [
        ([], 0, "no pawns"),
        (["a2"], 0, "single pawn"),
        (["a2", "a3"], 1, "one doubled file with exactly two pawns"),
        (["a2", "a3", "a4"], 2, "one tripled file"),
        (["a2", "a3", "c2", "c4"], 2, "two doubled files"),
    ]

    for squares, expected_category, description in test_cases:
        board = board_with_white_pawns(squares)
        category, _, _, file_counts = categorize_double_pawns(board, chess.WHITE)
        if category != expected_category:
            raise AssertionError(
                f"Doubled-pawn self-test failed for {description}: "
                f"squares={squares}, file_counts={file_counts}, "
                f"expected={expected_category}, got={category}"
            )

    print("Doubled-pawn feature logic self-test passed.")

def requested_output_sides(side_setting: str) -> List[str]:
    side_clean = side_setting.lower().strip()
    if side_clean == "both":
        return ["white", "black"]
    if side_clean in {"white", "black"}:
        return [side_clean]
    raise ValueError("SIDE_TO_ANALYZE must be 'white', 'black', or 'both'.")


def output_column_order(df: pd.DataFrame) -> List[str]:
    columns = ["side", "fen", "category", "count", "raw_fen_count"]
    if ADD_SYNTHETIC_FLAG_COLUMN:
        columns.append("synthetic")
    return [column for column in columns if column in df.columns]


def save_outputs(df: pd.DataFrame, output_dir: Path, side_setting: str) -> None:
    """Save separate side CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = output_column_order(df)

    for side in requested_output_sides(side_setting):
        side_path = output_dir / f"{OUTPUT_PREFIX}_{side}.csv"
        side_df = df[df["side"] == side].copy() if not df.empty else pd.DataFrame(columns=columns)
        if columns:
            side_df = side_df.reindex(columns=columns)
        side_df.to_csv(side_path, index=False)
        print(f"Saved {side} output: {side_path}")


def print_grouped_counts(df: pd.DataFrame, title: str, count_column: Optional[str] = None) -> None:
    if df.empty:
        print(f"\n{title}\n  none")
        return

    print(f"\n{title}")
    if count_column is None:
        table = (
            df.groupby(["side", "category"])
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["side", "category"])
        )
    else:
        output_name = "raw_fens" if count_column == "raw_fen_count" else "occurrences"
        table = (
            df.groupby(["side", "category"])[count_column]
            .sum()
            .rename(output_name)
            .reset_index()
            .sort_values(["side", "category"])
        )
    print(table.to_string(index=False))


def print_downsizing_report(report: List[Dict[str, object]], title: str) -> None:
    print(f"\n{title}")
    if not report:
        print("  no downsizing report")
        return

    report_df = pd.DataFrame(report)
    removed_total = int(report_df["removed_rows"].sum()) if "removed_rows" in report_df.columns else 0
    if removed_total == 0:
        print("  no rows removed")
    else:
        print(report_df.to_string(index=False))


def print_summary(
    df_raw: pd.DataFrame,
    df_final: pd.DataFrame,
    read_stats: Dict[str, int],
    num_conflicts: int,
    duplicate_fens_removed: int,
    synthetic_report: Optional[List[Dict[str, object]]] = None,
    first_downsize_report: Optional[List[Dict[str, object]]] = None,
    extra_pre_synthetic_downsize_report: Optional[List[Dict[str, object]]] = None,
    synthetic_need_after_first_downsize_report: Optional[List[Dict[str, object]]] = None,
    final_downsize_report: Optional[List[Dict[str, object]]] = None,
) -> None:
    print("\nComplete!")
    print(f"Raw games read: {read_stats.get('total_games', 0):,}")
    print(f"Raw board positions replayed: {read_stats.get('total_board_positions', 0):,}")
    print(f"Raw rows before compact collapse, side-position basis: {read_stats.get('total_side_positions', 0):,}")
    print(f"Unique side/FEN/category rows before conflict resolution: {len(df_raw):,}")
    print(f"Compact FEN label conflicts found: {num_conflicts:,}")
    print(f"Duplicate FEN rows removed before saving: {duplicate_fens_removed:,}")
    print(f"Rows in final output: {len(df_final):,}")

    print_grouped_counts(df_raw, "Raw category counts by side:")
    print_grouped_counts(df_raw, "Raw occurrence counts by side/category:", count_column="count")
    if "raw_fen_count" in df_raw.columns:
        print_grouped_counts(df_raw, "Raw distinct raw-FEN counts by side/category:", count_column="raw_fen_count")

    print_downsizing_report(first_downsize_report or [], "Downsizing report after filtering/conflict resolution and before synthetic augmentation:")

    if synthetic_need_after_first_downsize_report:
        print("\nSynthetic need detected after normal 80k downsizing:")
        print(pd.DataFrame(synthetic_need_after_first_downsize_report).to_string(index=False))
    else:
        print("\nSynthetic need detected after normal 80k downsizing: none")

    print_downsizing_report(
        extra_pre_synthetic_downsize_report or [],
        "Extra 40k pre-synthetic downsizing report, triggered only if synthetic rows were still needed:",
    )
    print_downsizing_report(final_downsize_report or [], "Final safety downsizing report immediately before saving:")

    print_grouped_counts(df_final, "Final category counts by side:")
    print_grouped_counts(df_final, "Final occurrence counts by side/category:", count_column="count")
    if "raw_fen_count" in df_final.columns:
        print_grouped_counts(df_final, "Final distinct raw-FEN counts by side/category:", count_column="raw_fen_count")

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        synthetic_df = df_final[df_final["synthetic"] == True]
        if synthetic_df.empty:
            print("\nSynthetic rows added by side/category: none")
        else:
            print("\nSynthetic rows added by side/category:")
            print(
                synthetic_df.groupby(["side", "category"])
                .size()
                .rename("synthetic_rows")
                .reset_index()
                .sort_values(["side", "category"])
                .to_string(index=False)
            )

    if synthetic_report:
        print("\nSynthetic augmentation report:")
        print(pd.DataFrame(synthetic_report).to_string(index=False))


# =============================================================================
# Main script
# =============================================================================

def main() -> None:
    if RUN_FEATURE_LOGIC_SELF_TEST:
        run_feature_logic_self_test()

    side_setting = SIDE_TO_ANALYZE.lower().strip()
    colors = selected_colors(side_setting)

    counter, raw_fen_sets, read_stats = process_pgn_files(PGN_FILES, colors)
    df_raw = counter_to_dataframe(counter, raw_fen_sets)

    df_resolved, num_conflicts = resolve_label_conflicts(df_raw)
    df_filtered = filter_output_rows(df_resolved)

    # Apply the normal category cap after filtering/conflict resolution and before synthetic augmentation.
    df_capped, first_downsize_report = downsize_by_side_category(
        df_filtered,
        stage="before_synthetic",
    )

    # Optionally reduce side/category groups again before synthetic row creation
    # if the configured synthetic-fraction target is still not met.
    (
        df_pre_synthetic,
        extra_pre_synthetic_downsize_report,
        synthetic_need_after_first_downsize_report,
    ) = apply_extra_40k_downsizing_if_synthetic_needed(df_capped)

    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(df_pre_synthetic)
    df_deduped, duplicate_fens_removed = remove_duplicate_fens(df_augmented)

    # Apply the final safety cap immediately before saving.
    df_final, final_downsize_report = downsize_by_side_category(
        df_deduped,
        stage="final_safety",
    )

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" not in df_final.columns:
        df_final["synthetic"] = False

    if not df_final.empty:
        sort_columns = ["side", "category", "synthetic", "count", "raw_fen_count", "fen"]
        sort_columns = [column for column in sort_columns if column in df_final.columns]
        ascending = []
        for column in sort_columns:
            if column in {"count", "raw_fen_count"}:
                ascending.append(False)
            else:
                ascending.append(True)

        df_final = df_final.sort_values(by=sort_columns, ascending=ascending).reset_index(drop=True)

    if not ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        df_final = df_final.drop(columns=["synthetic"])

    validate_compact_fen_piece_content(df_final)
    validate_category_matches_fen(df_final)
    save_outputs(df_final, OUTPUT_DIR, side_setting)
    print_summary(
        df_raw=df_raw,
        df_final=df_final,
        read_stats=read_stats,
        num_conflicts=num_conflicts,
        duplicate_fens_removed=duplicate_fens_removed,
        synthetic_report=synthetic_report,
        first_downsize_report=first_downsize_report,
        extra_pre_synthetic_downsize_report=extra_pre_synthetic_downsize_report,
        synthetic_need_after_first_downsize_report=synthetic_need_after_first_downsize_report,
        final_downsize_report=final_downsize_report,
    )


if __name__ == "__main__":
    main()
