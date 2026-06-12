"""
Build compact king-safety datasets from PGN files.

This script reads one or more PGN files, replays the mainline positions, and
creates side-specific compact board-only FEN datasets for structural king-safety
classification. The default compact FEN keeps only the selected-side king and
selected-side pawns.

Labels:
    0 = safe king structure / good friendly pawn protection
    1 = moderate positional king-safety weakness
    2 = severe positional king-safety weakness

The labeler is intentionally structural. It does not use castling rights,
opponent pieces, opponent pawns, checks, tactical attacks, or engine evaluation.

Outputs:
    {OUTPUT_PREFIX}_white.csv
    {OUTPUT_PREFIX}_black.csv

Output columns:
    side      : "white" or "black"
    fen       : compact board-only FEN used for model training
    category  : integer class label
    count     : number of raw PGN positions mapped to this compact FEN/category
    synthetic : optional flag for generated augmentation rows

Requirements:
    python-chess, pandas
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import chess
import chess.pgn
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

# Choose: "white", "black", or "both"
SIDE_TO_ANALYZE = "both"

# Repository-relative paths. Put PGN files in data/raw_pgn/ by default.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
PGN_DIR = PROJECT_ROOT / "data" / "raw_pgn"
OUTPUT_DIR = PROJECT_ROOT / "data" / "csv"
PGN_FILES = sorted(PGN_DIR.glob("*.pgn"))
OUTPUT_PREFIX = "king_safety"

# When SIDE_TO_ANALYZE = "both", save only separate side files by default:
#     king_safety_white.csv
#     king_safety_black.csv
# Set True only if you also want king_safety_both.csv.
SAVE_COMBINED_BOTH_FILE = False
SAVE_SEPARATE_SIDE_FILES = True

# If None, read every game. Use a small integer for quick tests.
MAX_GAMES_PER_FILE: Optional[int] = None

# Include starting position before moves are played.
INCLUDE_INITIAL_POSITION = True

# Final deduplication policy.
DEDUPLICATE_FINAL_FENS = True

# If a compact FEN gets different labels, choose one of: "majority", "drop", or "keep".
# With the default compact-FEN settings, conflicts should usually be zero because the
# compact FEN preserves exactly the king and pawns used by the labeler.
CONFLICT_POLICY = "majority"

# Filtering policy. Default keeps every real compact row.
MIN_COUNT_FOR_REAL_ROWS = 1

# =============================================================================
# Compact FEN settings
# =============================================================================

# Default compact-FEN settings.
KEEP_SELECTED_SIDE_KING = True
KEEP_SELECTED_SIDE_PAWNS = True
KEEP_SELECTED_SIDE_NON_KING_PIECES = False
KEEP_OPPONENT_PAWNS = False
KEEP_OPPONENT_PIECES = False
KEEP_CASTLING_RIGHTS = False

# This script always saves board-only compact FEN by default. KEEP_CASTLING_RIGHTS
# is included to make the compact-FEN policy explicit, but castling is ignored unless you
# customize compact_fen_for_king_safety() to return a full FEN.


# =============================================================================
# Synthetic augmentation settings
# =============================================================================

ENABLE_SYNTHETIC_AUGMENTATION = True
SYNTHETIC_MIN_CATEGORY_FRACTION = 0.10

# Balance by unique rows or by the sum of the count column.
# Most downstream ML scripts read each CSV row once, so "rows" is usually correct.
SYNTHETIC_BALANCE_BASIS = "rows"  # choose: "rows" or "occurrences"

# Safety cap so augmentation does not explode when a class is very rare.
SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY = 5_000
SYNTHETIC_RANDOM_SEED = 42
SYNTHETIC_COUNT_VALUE = 1

# Same-side synthetic generation.
SYNTHETIC_USE_FILE_MIRROR = True
SYNTHETIC_USE_RANDOM_MUTATION = True

# Opposite-side mimic generation.
# Example: black category-2 king-pawn patterns can be converted into white
# category-2 king-pawn patterns by rank-flipping and color-swapping.
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 80

# Keep a flag in the output so synthetic rows can be inspected or filtered later.
ADD_SYNTHETIC_FLAG_COLUMN = True


# =============================================================================
# King-safety scoring thresholds
# =============================================================================

# Category thresholds based on the risk score.
# You should tune these after visual inspection of sampled compact FENs.
CATEGORY_0_MAX_SCORE = 3
CATEGORY_1_MAX_SCORE = 6

# King-file groups. a=0, b=1, ..., h=7.
CENTER_FILES = {2, 3, 4, 5}       # c, d, e, f
DEEP_CENTER_FILES = {3, 4}        # d, e
SIDE_FILES = {0, 1, 6, 7}         # a, b, g, h


# =============================================================================
# Basic helpers
# =============================================================================

def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def selected_colors(side: str) -> List[chess.Color]:
    side = side.lower().strip()
    if side == "white":
        return [chess.WHITE]
    if side == "black":
        return [chess.BLACK]
    if side == "both":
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


def perspective_rank(square: chess.Square, color: chess.Color) -> int:
    """Return rank from the selected side's perspective.

    For both colors:
        0 = own back rank
        1 = normal own pawn starting rank
        7 = opponent back rank
    """
    rank_idx = chess.square_rank(square)
    return rank_idx if color == chess.WHITE else 7 - rank_idx


def forward_rank(rank_idx: int, color: chess.Color, steps: int = 1) -> Optional[int]:
    """Return actual board rank index after moving forward from color's perspective."""
    new_rank = rank_idx + steps if color == chess.WHITE else rank_idx - steps
    if 0 <= new_rank <= 7:
        return new_rank
    return None


def square_forward(square: chess.Square, color: chess.Color, steps: int = 1) -> Optional[chess.Square]:
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    new_rank = forward_rank(rank_idx, color, steps)
    if new_rank is None:
        return None
    return chess.square(file_idx, new_rank)


def is_own_pawn(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    piece = board.piece_at(square)
    return piece is not None and piece.color == color and piece.piece_type == chess.PAWN


# =============================================================================
# Own king + own pawn feature extraction
# =============================================================================

def own_king_square(board: chess.Board, color: chess.Color) -> Optional[chess.Square]:
    """Return selected side's king square, or None if missing."""
    return board.king(color)


def nearby_files(file_idx: int, radius: int = 1) -> List[int]:
    return [f for f in range(file_idx - radius, file_idx + radius + 1) if 0 <= f <= 7]


def own_pawn_squares(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    return set(board.pieces(chess.PAWN, color))


def count_friendly_pawns_on_squares(
    board: chess.Board,
    squares: Iterable[chess.Square],
    color: chess.Color,
) -> int:
    return sum(1 for sq in squares if is_own_pawn(board, sq, color))


def shield_squares_for_king(
    king_square: chess.Square,
    color: chess.Color,
    steps_forward: int,
    file_radius: int = 1,
) -> List[chess.Square]:
    """Squares in the pawn shield in front of the king.

    Example for a white king on g1 and steps_forward=1:
        f2, g2, h2
    Example for a black king on g8 and steps_forward=1:
        f7, g7, h7
    """
    k_file = chess.square_file(king_square)
    k_rank = chess.square_rank(king_square)
    shield_rank = forward_rank(k_rank, color, steps_forward)
    if shield_rank is None:
        return []
    return [chess.square(f, shield_rank) for f in nearby_files(k_file, file_radius)]


def count_nearby_friendly_pawns(
    board: chess.Board,
    king_square: chess.Square,
    color: chess.Color,
    radius: int,
) -> int:
    """Count selected-side pawns within Chebyshev distance <= radius of king."""
    k_file = chess.square_file(king_square)
    k_rank = chess.square_rank(king_square)
    count = 0

    for pawn_square in board.pieces(chess.PAWN, color):
        p_file = chess.square_file(pawn_square)
        p_rank = chess.square_rank(pawn_square)
        if max(abs(p_file - k_file), abs(p_rank - k_rank)) <= radius:
            count += 1

    return count


def file_has_own_pawn(board: chess.Board, color: chess.Color, file_idx: int) -> bool:
    for pawn_square in board.pieces(chess.PAWN, color):
        if chess.square_file(pawn_square) == file_idx:
            return True
    return False


def file_has_own_pawn_in_front_of_king(
    board: chess.Board,
    color: chess.Color,
    file_idx: int,
    king_perspective_rank: int,
) -> bool:
    """Return True if an own pawn is on this file ahead of the king."""
    for pawn_square in board.pieces(chess.PAWN, color):
        if chess.square_file(pawn_square) != file_idx:
            continue
        if perspective_rank(pawn_square, color) > king_perspective_rank:
            return True
    return False


def count_open_near_king_files(
    board: chess.Board,
    color: chess.Color,
    king_square: chess.Square,
) -> Tuple[int, int, int]:
    """Count open or weak files near the king caused by missing own pawns.

    Returns:
        fully_open_near_files:
            Number of king/adjacent files with no selected-side pawn anywhere.
        front_open_near_files:
            Number of king/adjacent files with no selected-side pawn ahead of king.
        king_file_fully_open:
            1 if the king's own file has no selected-side pawn anywhere, else 0.
    """
    k_file = chess.square_file(king_square)
    k_prank = perspective_rank(king_square, color)

    fully_open = 0
    front_open = 0

    for f in nearby_files(k_file, radius=1):
        if not file_has_own_pawn(board, color, f):
            fully_open += 1
        if not file_has_own_pawn_in_front_of_king(board, color, f, k_prank):
            front_open += 1

    king_file_fully_open = 0 if file_has_own_pawn(board, color, k_file) else 1
    return fully_open, front_open, king_file_fully_open


def count_advanced_shield_pawns(
    board: chess.Board,
    color: chess.Color,
    king_square: chess.Square,
) -> int:
    """Count nearby files where the normal shield is missing because pawn is advanced.

    A file is counted when:
        - it is the king file or an adjacent file,
        - there is no own pawn one or two squares in front of the king, and
        - an own pawn on that file is three or more ranks ahead of the king.

    This captures structures like a king on g1 with h-pawn pushed far up the board,
    leaving h2/h3 empty.
    """
    k_file = chess.square_file(king_square)
    k_prank = perspective_rank(king_square, color)
    advanced_files = 0

    front_1 = set(shield_squares_for_king(king_square, color, steps_forward=1, file_radius=1))
    front_2 = set(shield_squares_for_king(king_square, color, steps_forward=2, file_radius=1))

    for f in nearby_files(k_file, radius=1):
        has_near_shield = False
        has_far_advanced_pawn = False

        for sq in list(front_1) + list(front_2):
            if chess.square_file(sq) == f and is_own_pawn(board, sq, color):
                has_near_shield = True
                break

        for pawn_square in board.pieces(chess.PAWN, color):
            if chess.square_file(pawn_square) != f:
                continue
            if perspective_rank(pawn_square, color) >= k_prank + 3:
                has_far_advanced_pawn = True
                break

        if not has_near_shield and has_far_advanced_pawn:
            advanced_files += 1

    return advanced_files


def king_location_risk(king_square: chess.Square, color: chess.Color) -> int:
    """Risk score from the king's own location only, not castling status.

    From the selected side's perspective:
        rank 0-1: home/back-rank area
        rank 2-3: exposed middle-zone king
        rank 4+: very exposed/advanced king

    Center files receive extra risk because a centralized king with weak pawn cover
    is usually more exposed in middlegame-like positions.
    """
    file_idx = chess.square_file(king_square)
    p_rank = perspective_rank(king_square, color)

    risk = 0

    if p_rank <= 1:
        # Home rank can be safe, but a central home king still needs pawn cover.
        if file_idx in DEEP_CENTER_FILES:
            risk += 1
    elif p_rank == 2:
        risk += 1 if file_idx in SIDE_FILES else 2
    elif p_rank == 3:
        risk += 2 if file_idx in SIDE_FILES else 3
    else:
        risk += 3
        if file_idx in CENTER_FILES:
            risk += 1

    return risk


def king_safety_features(board: chess.Board, color: chess.Color) -> Dict[str, object]:
    """Compute king-safety features using only selected-side king and pawns."""
    king_square = own_king_square(board, color)

    if king_square is None:
        # Missing king should not happen in normal PGN positions. Treat as severe.
        return {
            "has_king": False,
            "king_square": None,
            "king_file": None,
            "king_perspective_rank": None,
            "front1_pawns": 0,
            "front2_pawns": 0,
            "nearby_pawns_r1": 0,
            "nearby_pawns_r2": 0,
            "fully_open_near_files": 3,
            "front_open_near_files": 3,
            "king_file_fully_open": 1,
            "advanced_shield_pawn_files": 3,
            "location_risk": 5,
            "risk_score": 99,
            "severe_rule": "missing selected-side king",
        }

    k_file = chess.square_file(king_square)
    k_prank = perspective_rank(king_square, color)

    front1_squares = shield_squares_for_king(king_square, color, steps_forward=1, file_radius=1)
    front2_squares = shield_squares_for_king(king_square, color, steps_forward=2, file_radius=1)

    front1_pawns = count_friendly_pawns_on_squares(board, front1_squares, color)
    front2_pawns = count_friendly_pawns_on_squares(board, front2_squares, color)
    nearby_pawns_r1 = count_nearby_friendly_pawns(board, king_square, color, radius=1)
    nearby_pawns_r2 = count_nearby_friendly_pawns(board, king_square, color, radius=2)

    fully_open_near_files, front_open_near_files, king_file_fully_open = count_open_near_king_files(
        board, color, king_square
    )
    advanced_files = count_advanced_shield_pawns(board, color, king_square)
    loc_risk = king_location_risk(king_square, color)

    score = 0

    # Direct pawn shield in front of king.
    # front1 normally has up to 3 squares. Fewer files exist near a/h edges.
    expected_front1 = len(front1_squares)
    expected_front2 = len(front2_squares)

    if expected_front1 == 0:
        score += 3
    else:
        missing_front1 = expected_front1 - front1_pawns
        if front1_pawns == 0:
            score += 3
        elif missing_front1 >= 2:
            score += 2
        elif missing_front1 == 1:
            score += 1

    # Second-rank support behind the primary shield from the king's perspective.
    total_front_cover = front1_pawns + front2_pawns
    if expected_front2 > 0:
        if total_front_cover <= 1:
            score += 2
        elif total_front_cover == 2:
            score += 1

    # Nearby friendly pawn cover.
    if nearby_pawns_r1 == 0:
        score += 2
    elif nearby_pawns_r1 == 1:
        score += 1

    if nearby_pawns_r2 <= 1:
        score += 3
    elif nearby_pawns_r2 == 2:
        score += 2
    elif nearby_pawns_r2 == 3:
        score += 1

    # Open or weak files near the king caused by missing own pawns.
    score += min(2, fully_open_near_files)
    if king_file_fully_open:
        score += 1
    if front_open_near_files >= 3:
        score += 2
    elif front_open_near_files == 2:
        score += 1

    # Advanced pawns that have left the king area uncovered.
    score += min(2, advanced_files)

    # King location itself.
    score += loc_risk

    severe_rule = ""
    if nearby_pawns_r2 <= 1 and (fully_open_near_files >= 2 or k_prank >= 2):
        severe_rule = "very low nearby pawn cover with open/exposed king"
    elif front1_pawns == 0 and total_front_cover <= 1 and k_prank <= 2 and front_open_near_files >= 2:
        severe_rule = "missing front shield near home king"
    elif k_prank >= 4 and nearby_pawns_r2 <= 2:
        severe_rule = "advanced centralized/exposed king with little pawn cover"

    return {
        "has_king": True,
        "king_square": chess.square_name(king_square),
        "king_file": k_file,
        "king_perspective_rank": k_prank,
        "front1_pawns": front1_pawns,
        "front2_pawns": front2_pawns,
        "nearby_pawns_r1": nearby_pawns_r1,
        "nearby_pawns_r2": nearby_pawns_r2,
        "fully_open_near_files": fully_open_near_files,
        "front_open_near_files": front_open_near_files,
        "king_file_fully_open": king_file_fully_open,
        "advanced_shield_pawn_files": advanced_files,
        "location_risk": loc_risk,
        "risk_score": score,
        "severe_rule": severe_rule,
    }


def categorize_king_safety(board: chess.Board, color: chess.Color) -> Tuple[int, Dict[str, object]]:
    """Return category 0/1/2 for selected side's king safety.

    The category uses only the selected side's king and selected side's pawns.
    Opponent material, attacks, checks, and castling rights are ignored.
    """
    features = king_safety_features(board, color)
    score = int(features["risk_score"])
    severe_rule = str(features.get("severe_rule", ""))

    if score <= CATEGORY_0_MAX_SCORE and not severe_rule:
        category = 0
    elif score <= CATEGORY_1_MAX_SCORE and not severe_rule:
        category = 1
    else:
        category = 2

    features["category"] = category
    return category, features


# =============================================================================
# Compact FEN generation
# =============================================================================

def relevant_king_safety_squares(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    """Select occupied squares preserved in the compact FEN.

    Default compact FEN keeps only:
        selected-side king + selected-side pawns

    It removes:
        opponent king
        opponent pawns
        opponent pieces
        selected-side queen/rooks/bishops/knights
    """
    keep_squares: Set[chess.Square] = set()
    opponent = opposite_color(color)

    if KEEP_SELECTED_SIDE_KING:
        king_square = board.king(color)
        if king_square is not None:
            keep_squares.add(king_square)

    if KEEP_SELECTED_SIDE_PAWNS:
        keep_squares.update(board.pieces(chess.PAWN, color))

    if KEEP_SELECTED_SIDE_NON_KING_PIECES:
        for piece_type in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
            keep_squares.update(board.pieces(piece_type, color))

    if KEEP_OPPONENT_PAWNS:
        keep_squares.update(board.pieces(chess.PAWN, opponent))

    if KEEP_OPPONENT_PIECES:
        for piece_type in [chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
            keep_squares.update(board.pieces(piece_type, opponent))

    return keep_squares


def compact_fen_for_king_safety(board: chess.Board, color: chess.Color) -> str:
    """Create board-only compact FEN for the selected side's king-safety feature."""
    keep_squares = relevant_king_safety_squares(board, color)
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


def simplify_fen_for_king_safety_model(fen: str, side: str) -> str:
    """Simplify any new full FEN into the same compact FEN used for training.

    Use this before feeding a new position into a trained white or black model.

    Args:
        fen:  A full legal FEN, or any FEN accepted by python-chess.
        side: "white" or "black". Do not use "both" for one model input.

    Returns:
        Board-only compact FEN using the active KEEP_* settings above.
    """
    color = color_from_side(side)
    board = chess.Board(fen)
    return compact_fen_for_king_safety(board, color)


def categorize_full_fen_for_king_safety(fen: str, side: str) -> Tuple[int, Dict[str, object]]:
    """Inference/debug helper: label a full FEN using the same king-safety rules."""
    color = color_from_side(side)
    board = chess.Board(fen)
    return categorize_king_safety(board, color)


# =============================================================================
# PGN processing and DataFrame creation
# =============================================================================

def add_board_position_to_counter(
    counter: Counter,
    board: chess.Board,
    colors: Sequence[chess.Color],
) -> None:
    """Add one board position for each selected side."""
    for color in colors:
        category, _ = categorize_king_safety(board, color)
        compact_fen = compact_fen_for_king_safety(board, color)
        counter[(color_name(color), compact_fen, category)] += 1


def process_pgn_files(
    pgn_files: Iterable[Path],
    colors: Sequence[chess.Color],
) -> Counter:
    """Read PGN files and count compact FEN/category rows."""
    counter: Counter = Counter()
    total_games = 0
    total_positions = 0

    for pgn_file_path in pgn_files:
        if not pgn_file_path.exists():
            print(f"WARNING: file not found, skipped: {pgn_file_path}")
            continue

        games_in_file = 0
        positions_in_file = 0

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
                    add_board_position_to_counter(counter, board, colors)
                    positions_in_file += 1
                    total_positions += 1

                for move in game.mainline_moves():
                    board.push(move)
                    add_board_position_to_counter(counter, board, colors)
                    positions_in_file += 1
                    total_positions += 1

        print(
            f"Finished {pgn_file_path} | "
            f"games={games_in_file:,}, board_positions={positions_in_file:,}"
        )

    print(f"\nRaw read complete: games={total_games:,}, board_positions={total_positions:,}")
    return counter


def counter_to_dataframe(counter: Counter) -> pd.DataFrame:
    rows = [
        {
            "side": side,
            "fen": fen,
            "category": category,
            "count": count,
        }
        for (side, fen, category), count in counter.items()
    ]

    if not rows:
        return pd.DataFrame(columns=["side", "fen", "category", "count"])

    return pd.DataFrame(rows)


def resolve_label_conflicts(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Resolve cases where the same side+compact FEN has multiple labels."""
    if df.empty:
        return df, 0

    label_counts = df.groupby(["side", "fen"])["category"].nunique().reset_index(name="n_labels")
    conflict_keys = label_counts[label_counts["n_labels"] > 1][["side", "fen"]]
    num_conflicts = len(conflict_keys)

    if num_conflicts == 0 or CONFLICT_POLICY == "keep":
        return df, num_conflicts

    if CONFLICT_POLICY == "drop":
        conflict_keys = conflict_keys.assign(_conflict=True)
        df2 = df.merge(conflict_keys, on=["side", "fen"], how="left")
        df2 = df2[df2["_conflict"].isna()].drop(columns=["_conflict"])
        return df2.reset_index(drop=True), num_conflicts

    if CONFLICT_POLICY == "majority":
        df2 = df.sort_values(
            by=["side", "fen", "count", "category"],
            ascending=[True, True, False, True],
        )
        df2 = df2.drop_duplicates(subset=["side", "fen"], keep="first")
        return df2.reset_index(drop=True), num_conflicts

    raise ValueError("CONFLICT_POLICY must be 'majority', 'drop', or 'keep'.")


def filter_output_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply optional minimum occurrence filtering for real rows."""
    if df.empty:
        return df
    return df[df["count"] >= MIN_COUNT_FOR_REAL_ROWS].copy()


# =============================================================================
# Synthetic augmentation helpers
# =============================================================================

def compact_board_from_fen(board_fen: str) -> chess.Board:
    """Create a python-chess board from a board-only compact FEN."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    return board


def clone_piece_board(board: chess.Board) -> chess.Board:
    """Clone only piece placement. Turn/castling/check legality are irrelevant."""
    clone = chess.Board(None)
    for square, piece in board.piece_map().items():
        clone.set_piece_at(square, chess.Piece(piece.piece_type, piece.color))
    return clone


def canonical_compact_board(board: chess.Board, selected_color: chess.Color) -> chess.Board:
    """Re-apply compact-FEN rule after synthetic mutation."""
    compact_fen = compact_fen_for_king_safety(board, selected_color)
    return compact_board_from_fen(compact_fen)


def file_mirror_square(square: chess.Square) -> chess.Square:
    """Mirror a square left-right: a-file <-> h-file, b-file <-> g-file."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(7 - file_idx, rank_idx)


def file_mirror_board(board: chess.Board) -> chess.Board:
    """Mirror a compact board left-right."""
    mirrored = chess.Board(None)
    for square, piece in board.piece_map().items():
        mirrored.set_piece_at(
            file_mirror_square(square),
            chess.Piece(piece.piece_type, piece.color),
        )
    return mirrored


def rank_flip_square(square: chess.Square) -> chess.Square:
    """Flip a square vertically: rank 1 <-> rank 8, rank 2 <-> rank 7."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(file_idx, 7 - rank_idx)


def rank_flip_and_swap_colors_board(board: chess.Board) -> chess.Board:
    """Convert a white king-pawn pattern into an analogous black pattern, or vice versa."""
    transformed = chess.Board(None)
    for square, piece in board.piece_map().items():
        transformed.set_piece_at(
            rank_flip_square(square),
            chess.Piece(piece.piece_type, opposite_color(piece.color)),
        )
    return transformed


def king_candidate_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """Return empty adjacent squares for tiny synthetic king movement."""
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            new_file = file_idx + df
            new_rank = rank_idx + dr
            if not (0 <= new_file <= 7 and 0 <= new_rank <= 7):
                continue
            dest = chess.square(new_file, new_rank)
            if board.piece_at(dest) is None:
                destinations.append(dest)

    return destinations


def pawn_candidate_destinations(board: chess.Board, square: chess.Square, color: chess.Color) -> List[chess.Square]:
    """Return conservative one-square forward/backward pawn shifts.

    These are not meant to reproduce legal game history. They are small local
    perturbations of pawn structure. The generated row is accepted only when the
    category recomputed from the compact board stays unchanged.
    """
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    for dr in (-1, 1):
        new_rank = rank_idx + dr
        # Avoid impossible pawn placement on first/eighth ranks.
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
    """Make one tiny synthetic mutation of a compact king-pawn board."""
    mutated = clone_piece_board(board)
    candidates = list(mutated.piece_map().items())
    rng.shuffle(candidates)

    for square, piece in candidates:
        destinations: List[chess.Square] = []

        if piece.piece_type == chess.KING and piece.color == selected_color:
            destinations = king_candidate_destinations(mutated, square)
        elif piece.piece_type == chess.PAWN:
            destinations = pawn_candidate_destinations(mutated, square, piece.color)

        if not destinations:
            continue

        dest = rng.choice(destinations)
        mutated.remove_piece_at(square)
        mutated.set_piece_at(dest, chess.Piece(piece.piece_type, piece.color))
        return mutated

    return None


def basis_total(df: pd.DataFrame) -> int:
    """Total class-size basis for augmentation."""
    basis = SYNTHETIC_BALANCE_BASIS.lower().strip()
    if basis == "rows":
        return int(len(df))
    if basis == "occurrences":
        return int(df["count"].sum())
    raise ValueError("SYNTHETIC_BALANCE_BASIS must be 'rows' or 'occurrences'.")


def needed_synthetic_rows(current: int, total: int, threshold: float) -> int:
    """Return n such that (current + n) / (total + n) >= threshold."""
    if total <= 0:
        return 0
    if current / total >= threshold:
        return 0
    required = (threshold * total - current) / (1.0 - threshold)
    return max(0, math.ceil(required))


def synthetic_row_from_board(
    side: str,
    board: chess.Board,
    category: int,
    synthetic_tag: bool = True,
) -> Dict[str, object]:
    color = color_from_side(side)
    compact_fen = compact_fen_for_king_safety(board, color)
    row: Dict[str, object] = {
        "side": side,
        "fen": compact_fen,
        "category": int(category),
        "count": SYNTHETIC_COUNT_VALUE,
    }
    if ADD_SYNTHETIC_FLAG_COLUMN:
        row["synthetic"] = synthetic_tag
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

        recomputed_category, _ = categorize_king_safety(candidate_board, color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(side, candidate_board, category))
        return True

    # 1) Safest augmentation: left-right mirror.
    if SYNTHETIC_USE_FILE_MIRROR:
        for fen in seed_df["fen"].tolist():
            if len(new_rows) >= n_needed:
                break
            try:
                board = compact_board_from_fen(fen)
                maybe_add_board(file_mirror_board(board))
            except ValueError:
                continue

    # 2) Tiny random mutations, accepted only if category remains stable.
    if SYNTHETIC_USE_RANDOM_MUTATION and len(new_rows) < n_needed:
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
    """Generate target-side samples by mimicking the opposite side's same category."""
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

        recomputed_category, _ = categorize_king_safety(candidate_board, target_color)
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

    # 2) Tiny random mutations of transformed opposite-side templates.
    if SYNTHETIC_USE_RANDOM_MUTATION and len(new_rows) < n_needed and transformed_boards:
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


def add_synthetic_samples_for_rare_categories(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Add synthetic rows when a side/category is below the configured threshold."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_SYNTHETIC_AUGMENTATION:
        return df, report

    if not 0 < SYNTHETIC_MIN_CATEGORY_FRACTION < 1:
        raise ValueError("SYNTHETIC_MIN_CATEGORY_FRACTION must be between 0 and 1.")

    rng = random.Random(SYNTHETIC_RANDOM_SEED)
    working_df = df.copy()

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" not in working_df.columns:
        working_df["synthetic"] = False

    sides_present = set(working_df["side"].unique())

    for side in sorted(sides_present):
        for category in [0, 1, 2]:
            side_df = working_df[working_df["side"] == side]
            category_df = side_df[side_df["category"] == category]

            total = basis_total(side_df)
            current = basis_total(category_df) if not category_df.empty else 0
            before_fraction = current / total if total else 0.0

            n_needed = needed_synthetic_rows(
                current,
                total,
                SYNTHETIC_MIN_CATEGORY_FRACTION,
            )
            n_needed = min(n_needed, SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY)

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

            # First use same-side seeds if available.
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
                    working_df = pd.concat(
                        [working_df, pd.DataFrame(same_side_rows)],
                        ignore_index=True,
                    )

            # If same-side seeds are missing or not enough, mimic opposite side.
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
                    working_df = pd.concat(
                        [working_df, pd.DataFrame(mimic_rows)],
                        ignore_index=True,
                    )

            if category_df.empty and generated_opposite_mimic == 0:
                note = "partial: no same-side seeds and no usable opposite-side mimic seeds"
            elif len(new_rows) >= n_needed:
                note = "ok"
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


def remove_duplicate_fens(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Guarantee one row per side+FEN in final output."""
    if df.empty or not DEDUPLICATE_FINAL_FENS:
        return df, 0

    before_rows = len(df)
    before_unique_keys = len(df[["side", "fen"]].drop_duplicates())

    work = df.copy()
    has_synthetic_col = "synthetic" in work.columns
    if not has_synthetic_col:
        work["synthetic"] = False

    # Collapse exact side+FEN+category duplicates. A collapsed row is synthetic
    # only if all rows collapsed into it were synthetic.
    collapsed = (
        work.groupby(["side", "fen", "category"], as_index=False)
        .agg(
            count=("count", "sum"),
            synthetic=("synthetic", "all"),
        )
    )

    # Resolve remaining category conflicts for same side+FEN.
    # Larger count wins; real row wins over synthetic row; smaller category is tie-breaker.
    collapsed = collapsed.sort_values(
        by=["side", "fen", "count", "synthetic", "category"],
        ascending=[True, True, False, True, True],
    )
    deduped = collapsed.drop_duplicates(subset=["side", "fen"], keep="first")
    deduped = deduped.reset_index(drop=True)

    if not has_synthetic_col:
        deduped = deduped.drop(columns=["synthetic"])

    removed = before_rows - len(deduped)

    if len(deduped) != before_unique_keys:
        print(
            "WARNING: deduplication sanity check failed: "
            f"unique side+FEN keys={before_unique_keys:,}, rows after={len(deduped):,}"
        )

    return deduped, removed


# =============================================================================
# Saving and summary
# =============================================================================

def save_outputs(df: pd.DataFrame, output_dir: Path, side_setting: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if side_setting == "both":
        if SAVE_SEPARATE_SIDE_FILES and not df.empty:
            for side, side_df in df.groupby("side"):
                side_path = output_dir / f"{OUTPUT_PREFIX}_{side}.csv"
                side_df.to_csv(side_path, index=False)
                print(f"Saved {side} output: {side_path}")

        if SAVE_COMBINED_BOTH_FILE:
            combined_path = output_dir / f"{OUTPUT_PREFIX}_both.csv"
            df.to_csv(combined_path, index=False)
            print(f"Saved combined output: {combined_path}")
        else:
            print("Skipped combined output because SAVE_COMBINED_BOTH_FILE = False")

    else:
        single_path = output_dir / f"{OUTPUT_PREFIX}_{side_setting}.csv"
        df.to_csv(single_path, index=False)
        print(f"Saved {side_setting} output: {single_path}")


def print_summary(
    df_raw: pd.DataFrame,
    df_final: pd.DataFrame,
    num_conflicts: int,
    synthetic_report: Optional[List[Dict[str, object]]] = None,
    duplicate_fens_removed: int = 0,
) -> None:
    print("\nComplete!")
    print(f"Unique side/FEN/category rows before conflict resolution: {len(df_raw):,}")
    print(f"Compact FEN label conflicts found: {num_conflicts:,}")
    print(f"Duplicate FEN rows removed before saving: {duplicate_fens_removed:,}")
    print(f"Rows in final output: {len(df_final):,}")

    if not df_raw.empty:
        print("\nRaw occurrence counts by side/category before conflict resolution:")
        print(
            df_raw.groupby(["side", "category"])["count"]
            .sum()
            .rename("occurrences")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )

    if not df_final.empty:
        print("\nFinal category counts by side:")
        print(
            df_final.groupby(["side", "category"])
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )

        print("\nFinal total occurrence counts by side/category:")
        print(
            df_final.groupby(["side", "category"])["count"]
            .sum()
            .rename("occurrences")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )

        if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
            synthetic_counts = (
                df_final[df_final["synthetic"] == True]
                .groupby(["side", "category"])
                .size()
                .rename("synthetic_rows")
                .reset_index()
                .sort_values(["side", "category"])
            )
            print("\nSynthetic rows added by side/category:")
            if synthetic_counts.empty:
                print("No synthetic rows in final output.")
            else:
                print(synthetic_counts.to_string(index=False))

    if synthetic_report:
        print("\nSynthetic augmentation report:")
        print(pd.DataFrame(synthetic_report).to_string(index=False))


# =============================================================================
# Main script
# =============================================================================

def main() -> None:
    side_setting = SIDE_TO_ANALYZE.lower().strip()
    colors = selected_colors(side_setting)

    counter = process_pgn_files(PGN_FILES, colors)
    df_raw = counter_to_dataframe(counter)

    df_resolved, num_conflicts = resolve_label_conflicts(df_raw)
    df_filtered = filter_output_rows(df_resolved)
    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(df_filtered)
    df_final, duplicate_fens_removed = remove_duplicate_fens(df_augmented)

    # Stable ordering for inspection.
    if not df_final.empty:
        df_final = df_final.sort_values(
            by=["side", "category", "count", "fen"],
            ascending=[True, True, False, True],
        ).reset_index(drop=True)

    if not ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        df_final = df_final.drop(columns=["synthetic"])

    save_outputs(df_final, OUTPUT_DIR, side_setting)
    print_summary(
        df_raw=df_raw,
        df_final=df_final,
        num_conflicts=num_conflicts,
        synthetic_report=synthetic_report,
        duplicate_fens_removed=duplicate_fens_removed,
    )


if __name__ == "__main__":
    main()
