"""
Build a compact pawn-islands dataset from PGN files.

Labels:
    0 = zero or one pawn island
    1 = two pawn islands
    2 = three or more pawn islands

The script replays mainline PGN positions, extracts selected-side pawn-only
board FENs, resolves duplicate/conflicting labels, optionally downsizes
overrepresented classes, optionally adds conservative synthetic examples,
validates the output, and saves separate CSV files for white and/or black.

A pawn island is one connected group of same-side pawns on adjacent files.
Doubled or tripled pawns on one file still occupy one file for island counting.

Compact FENs are board-only piece-placement strings. They keep only
selected-side pawns because the label depends only on selected-side pawn
file occupancy.

Outputs:
    pawn_islands_white.csv
    pawn_islands_black.csv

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
OUTPUT_PREFIX = "pawn_islands"

MAX_GAMES_PER_FILE: Optional[int] = None
INCLUDE_INITIAL_POSITION = True

# If the same side+compact FEN somehow receives more than one category, choose
# one of: "majority", "drop", or "keep". For pawn islands, conflicts should be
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
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 80
SYNTHETIC_COUNT_VALUE = 1


# =============================================================================
# Category downsizing settings
# =============================================================================

ENABLE_CATEGORY_DOWNSIZING = True
CATEGORY_DOWNSIZE_THRESHOLD_ROWS = 80_000
CATEGORY_DOWNSIZE_TARGET_ROWS = 80_000
CATEGORY_DOWNSIZE_RANDOM_SEED = 42


# =============================================================================
# Raw-FEN support count settings
# =============================================================================

# raw_fen_count helps you know how many distinct full-board piece placements
# collapsed into the same compact pawn-only FEN. This is only for inspection and
# reporting; downsizing is random using the configured 80k cap.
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
# Pawn-island feature logic
# =============================================================================

def occupied_pawn_files(board: chess.Board, color: chess.Color) -> Tuple[int, ...]:
    """
    Return sorted unique file indices containing at least one selected-side pawn.

    Doubled/tripled pawns still occupy only one file for pawn-island counting.
    """
    return tuple(sorted({chess.square_file(square) for square in board.pieces(chess.PAWN, color)}))


def count_pawn_islands_from_files(files: Sequence[int]) -> int:
    """Count connected groups of occupied adjacent files."""
    if not files:
        return 0

    files_sorted = sorted(set(files))
    islands = 1

    for prev_file, curr_file in zip(files_sorted, files_sorted[1:]):
        if curr_file != prev_file + 1:
            islands += 1

    return islands


def count_pawn_islands(board: chess.Board, color: chess.Color) -> int:
    """Return the selected side's pawn-island count."""
    return count_pawn_islands_from_files(occupied_pawn_files(board, color))


def categorize_pawn_islands(board: chess.Board, color: chess.Color) -> Tuple[int, int, Tuple[int, ...]]:
    """
    Return pawn-island category, island count, and occupied pawn files.

    Categories:
        0 = zero or one pawn island
        1 = two pawn islands
        2 = three or more pawn islands
    """
    files = occupied_pawn_files(board, color)
    island_count = count_pawn_islands_from_files(files)

    if island_count <= 1:
        category = 0
    elif island_count == 2:
        category = 1
    else:
        category = 2

    return category, island_count, files


# =============================================================================
# Compact FEN generation
# =============================================================================

def compact_board_fen_for_pawn_islands(board: chess.Board, color: chess.Color) -> str:
    """
    Create a board-only compact FEN for the selected side's pawn-island feature.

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


def simplify_fen_for_pawn_islands_model(fen: str, side: str) -> str:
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
    return compact_board_fen_for_pawn_islands(board, color)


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
        category, _, _ = categorize_pawn_islands(board, color)
        compact_fen = compact_board_fen_for_pawn_islands(board, color)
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

    For pawn islands this should normally be zero because selected-side pawns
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

    Pawn-island labels are simple and compact, so no minimum occurrence filter is
    applied by default. This keeps the logic flow parallel to related builders.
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
    stage_offset = 0 if stage == "before_synthetic" else 100_000
    return CATEGORY_DOWNSIZE_RANDOM_SEED + side_offset + 100 * int(category) + stage_offset


def downsize_by_side_category(df: pd.DataFrame, stage: str) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Randomly cap each side/category group at CATEGORY_DOWNSIZE_TARGET_ROWS."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_CATEGORY_DOWNSIZING:
        return df.copy(), report

    threshold = int(CATEGORY_DOWNSIZE_THRESHOLD_ROWS)
    target = int(CATEGORY_DOWNSIZE_TARGET_ROWS)
    if threshold <= 0 or target <= 0:
        raise ValueError("CATEGORY_DOWNSIZE_THRESHOLD_ROWS and CATEGORY_DOWNSIZE_TARGET_ROWS must be positive.")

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
    """Re-apply the pawn-island compact-FEN rule to any piece-placement board."""
    compact_fen = compact_board_fen_for_pawn_islands(board, selected_color)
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


def pawn_shift_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """
    Return conservative one-square vertical pawn-shift destinations.

    This is a small static-position perturbation, not a legal-move generator.
    The generated board is accepted only if the recomputed pawn-island category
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


def random_mutated_compact_board(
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


def synthetic_row_from_board(side: str, board: chess.Board, category: int) -> Dict[str, object]:
    color = color_from_side(side)
    compact_fen = compact_board_fen_for_pawn_islands(board, color)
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


def generate_synthetic_rows_for_category(
    working_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Generate same-side synthetic rows for one side/category."""
    if n_needed <= 0 or seed_df.empty:
        return []

    color = color_from_side(side)
    existing_fens = set(working_df.loc[working_df["side"] == side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, color)
        compact_fen = candidate_board.board_fen()

        if compact_fen in existing_fens:
            return False

        recomputed_category, _, _ = categorize_pawn_islands(candidate_board, color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(side, candidate_board, category))
        return True

    # 1) Safest deterministic augmentation: left-right mirror.
    if SYNTHETIC_USE_FILE_MIRROR:
        for fen in seed_df["fen"].tolist():
            if len(new_rows) >= n_needed:
                break
            try:
                board = compact_board_from_fen(fen)
                maybe_add_board(file_mirror_board(board))
            except ValueError:
                continue

    # 2) Small random pawn shifts, accepted only if label stays unchanged.
    if SYNTHETIC_USE_SMALL_PAWN_SHIFTS and len(new_rows) < n_needed:
        seed_fens = seed_df["fen"].tolist()
        max_attempts = max(
            1,
            (n_needed - len(new_rows)) * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE,
        )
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

            maybe_add_board(mutated)

    return new_rows


def generate_opposite_side_mimic_rows_for_category(
    working_df: pd.DataFrame,
    opposite_seed_df: pd.DataFrame,
    target_side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Generate target-side rows by mimicking opposite-side same-category rows."""
    if n_needed <= 0 or opposite_seed_df.empty:
        return []

    target_color = color_from_side(target_side)
    existing_fens = set(working_df.loc[working_df["side"] == target_side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, target_color)
        compact_fen = candidate_board.board_fen()

        if compact_fen in existing_fens:
            return False

        recomputed_category, _, _ = categorize_pawn_islands(candidate_board, target_color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(target_side, candidate_board, category))
        return True

    transformed_boards: List[chess.Board] = []

    # 1) Deterministic cross-side transformation.
    for fen in opposite_seed_df["fen"].tolist():
        if len(new_rows) >= n_needed:
            break

        try:
            opposite_board = compact_board_from_fen(fen)
        except ValueError:
            continue

        transformed = rank_flip_and_swap_colors_board(opposite_board)
        transformed_boards.append(transformed)
        maybe_add_board(transformed)

        if len(new_rows) >= n_needed:
            break

        if SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR:
            maybe_add_board(file_mirror_board(transformed))

    # 2) Tiny mutations of transformed templates if more rows are needed.
    if SYNTHETIC_USE_SMALL_PAWN_SHIFTS and len(new_rows) < n_needed and transformed_boards:
        max_attempts = max(
            1,
            (n_needed - len(new_rows)) * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE,
        )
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

            maybe_add_board(mutated)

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
                    "note": "already above threshold",
                })
                continue

            new_rows: List[Dict[str, object]] = []
            generated_same_side = 0
            generated_opposite_mimic = 0

            # Same-side conservative augmentation first.
            if not category_df.empty:
                same_side_rows = generate_synthetic_rows_for_category(
                    working_df=working_df,
                    seed_df=category_df,
                    side=side,
                    category=category,
                    n_needed=n_needed,
                    rng=rng,
                )
                new_rows.extend(same_side_rows)
                generated_same_side = len(same_side_rows)

                if same_side_rows:
                    working_df = pd.concat([working_df, pd.DataFrame(same_side_rows)], ignore_index=True)

            # Opposite-side mimic if same-side seeds are missing or insufficient.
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

                mimic_rows = generate_opposite_side_mimic_rows_for_category(
                    working_df=working_df,
                    opposite_seed_df=opposite_seed_df,
                    target_side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                    rng=rng,
                )
                new_rows.extend(mimic_rows)
                generated_opposite_mimic = len(mimic_rows)

                if mimic_rows:
                    working_df = pd.concat([working_df, pd.DataFrame(mimic_rows)], ignore_index=True)

            if len(new_rows) >= n_needed:
                note = "ok"
            elif category_df.empty and generated_opposite_mimic == 0:
                note = "partial: no same-side seeds and no usable opposite-side mimic seeds"
            elif generated_opposite_mimic > 0:
                note = "partial: opposite-side mimic helped but could not safely generate enough rows"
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
                "note": note,
            })

    return working_df, report


# =============================================================================
# Validation, output, and summary
# =============================================================================

def allowed_piece_symbols_for_side(side: str) -> Set[str]:
    """Return piece symbols allowed in compact pawn-island FENs."""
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

    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(df_capped)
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
    save_outputs(df_final, OUTPUT_DIR, side_setting)
    print_summary(
        df_raw=df_raw,
        df_final=df_final,
        read_stats=read_stats,
        num_conflicts=num_conflicts,
        duplicate_fens_removed=duplicate_fens_removed,
        synthetic_report=synthetic_report,
        first_downsize_report=first_downsize_report,
        final_downsize_report=final_downsize_report,
    )


if __name__ == "__main__":
    main()
