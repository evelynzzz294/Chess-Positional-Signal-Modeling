import chess


# ── 1. Bad Bishop ────────────────────────────────────────────────────────────

def square_color(sq):
    return (chess.square_rank(sq) + chess.square_file(sq)) % 2 == 1

def count_bad_bishops(fen, color):
    """
    Count bad bishops for a given color.

    A bishop is bad if:
      - Fully blocked: ALL its existing forward diagonals are blocked by
        same-color pawns (always bad, regardless of pawn majority)
      - Partially blocked: at least one forward diagonal is blocked AND
        same-color pawns outnumber opposite-color pawns (strict majority)

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)

    pawns   = [sq for sq in chess.SQUARES if (p := board.piece_at(sq)) and p.piece_type == chess.PAWN   and p.color == color]
    bishops = [sq for sq in chess.SQUARES if (p := board.piece_at(sq)) and p.piece_type == chess.BISHOP and p.color == color]

    if not pawns or not bishops:
        return 0

    pawn_counts = {True: 0, False: 0}
    for sq in pawns:
        pawn_counts[square_color(sq)] += 1

    bad_count = 0
    for b_sq in bishops:
        b_rank  = chess.square_rank(b_sq)
        b_file  = chess.square_file(b_sq)
        b_color = square_color(b_sq)

        def is_forward_diagonal(sq):
            dr = chess.square_rank(sq) - b_rank
            df = chess.square_file(sq) - b_file
            if abs(dr) != abs(df):
                return False
            return dr > 0 if color == chess.WHITE else dr < 0

        blocking_pawns = [sq for sq in pawns if square_color(sq) == b_color and is_forward_diagonal(sq)]

        if not blocking_pawns:
            continue

        has_left  = b_file > 0
        has_right = b_file < 7
        left_blocked  = any(chess.square_file(sq) < b_file for sq in blocking_pawns)
        right_blocked = any(chess.square_file(sq) > b_file for sq in blocking_pawns)
        fully_blocked = (not has_left or left_blocked) and (not has_right or right_blocked)

        if fully_blocked:
            bad_count += 1
        elif pawn_counts[b_color] > pawn_counts[not b_color]:
            bad_count += 1

    return min(bad_count, 2)


# ── 2. Double Pawns ──────────────────────────────────────────────────────────

def count_double_pawns(fen, color):
    """
    Count doubled pawns for a given color.

    Each extra pawn beyond the first on a file counts as +1.
    A tripled pawn = 2. Two separate doubled files = 2. Capped at 2.

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)

    file_counts = {f: 0 for f in range(8)}
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color == color:
            file_counts[chess.square_file(sq)] += 1

    return min(sum(c - 1 for c in file_counts.values() if c >= 2), 2)


# ── 3. Pawn Islands ──────────────────────────────────────────────────────────

def count_pawn_islands(fen, color):
    """
    Count pawn islands for a given color.

    A pawn island = group of pawns on consecutive files with no pawn
    on the file(s) in between.

    Scoring:
      0 or 1 island → 0
      2 islands     → 1
      3+ islands    → 2

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)

    occupied_files = set()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color == color:
            occupied_files.add(chess.square_file(sq))

    if not occupied_files:
        return 0

    sorted_files = sorted(occupied_files)
    islands = 1
    for i in range(1, len(sorted_files)):
        if sorted_files[i] > sorted_files[i - 1] + 1:
            islands += 1

    if islands <= 1:   return 0
    elif islands == 2: return 1
    else:              return islands


# ── 4. Rooks on Open Files ───────────────────────────────────────────────────

def count_rooks_on_open_files(fen, color):
    """
    Count rooks on open or semi-open files for a given color.

    Open file      = no pawns of either color.
    Semi-open file = no own pawns, but opponent pawns exist.
    Both count.

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)

    own_pawn_files = set()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color == color:
            own_pawn_files.add(chess.square_file(sq))

    count = sum(
        1 for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.ROOK
        and p.color == color
        and chess.square_file(sq) not in own_pawn_files
    )

    return min(count, 2)


# ── 5. Outpost Pieces ────────────────────────────────────────────────────────

def count_outpost_pieces(fen, color):
    """
    Count knights and bishops on outpost squares.

    An outpost square:
      - Cannot be attacked by any opponent pawn
      - Is in the opponent's half (rank 5+ for white, rank 4- for black)

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)
    opp   = not color

    opp_pawn_attacks = chess.SquareSet()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color == opp:
            opp_pawn_attacks |= board.attacks(sq)

    count = sum(
        1 for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.color == color
        and p.piece_type in (chess.KNIGHT, chess.BISHOP)
        and (chess.square_rank(sq) >= 4 if color == chess.WHITE else chess.square_rank(sq) <= 3)
        and sq not in opp_pawn_attacks
    )

    return min(count, 2)


# ── 6. King Safety ───────────────────────────────────────────────────────────

def king_safety_score(fen, color):
    """
    Score king safety based on pawn shield.

    Checks the 3 squares directly in front of the king.

    Returns:
      0 → no pawns in shield (unsafe)
      1 → 1-2 pawns in shield
      2 → 3 pawns (fully shielded)
    """
    board      = chess.Board(fen)
    king_sq    = board.king(color)
    if king_sq is None:
        return 0

    king_file   = chess.square_file(king_sq)
    king_rank   = chess.square_rank(king_sq)
    forward     = 1 if color == chess.WHITE else -1
    shield_rank = king_rank + forward

    if not (0 <= shield_rank <= 7):
        return 0

    shield_files = [f for f in [king_file - 1, king_file, king_file + 1] if 0 <= f <= 7]

    pawn_count = sum(
        1 for f in shield_files
        if (p := board.piece_at(chess.square(f, shield_rank)))
        and p.piece_type == chess.PAWN
        and p.color == color
    )

    return pawn_count


# ── 7. Connected Rooks ───────────────────────────────────────────────────────

def are_rooks_connected(fen, color):
    """
    Check if the two rooks of the given color are connected.

    Connected = on the same rank or file with no pieces between them.

    Returns: 0 not connected, 1 connected
    """
    board = chess.Board(fen)

    rook_sqs = [
        sq for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.ROOK
        and p.color == color
    ]

    if len(rook_sqs) < 2:
        return 0

    r1, r2    = rook_sqs[0], rook_sqs[1]
    rank1, f1 = chess.square_rank(r1), chess.square_file(r1)
    rank2, f2 = chess.square_rank(r2), chess.square_file(r2)

    if rank1 == rank2:
        lo, hi = min(f1, f2), max(f1, f2)
        return 1 if all(board.piece_at(chess.square(f, rank1)) is None for f in range(lo + 1, hi)) else 0

    if f1 == f2:
        lo, hi = min(rank1, rank2), max(rank1, rank2)
        return 1 if all(board.piece_at(chess.square(f1, r)) is None for r in range(lo + 1, hi)) else 0

    return 0


# ── 8. Piece Mobility (Comprehensive) ────────────────────────────────────────

def piece_mobility_score(fen, color):
    """
    Comprehensive piece mobility evaluation.

    Components:
      1. Safe mobility      — squares not attacked by opponent pawns, per piece
      2. Forward bonus      — forward squares weighted 1.5x
      3. Center bonus       — center +1.0, extended center +0.5
                             (contributes up to 0.15 tiebreaker to piece_score)
      4. Per-piece thresholds (safe moves):
           Knight: lo=3,  hi=6   (max 8)
           Bishop: lo=10, hi=12  (max 13) ← high threshold, few-sq bishop = low
           Rook:   lo=5,  hi=10  (max 14)
           Queen:  lo=10, hi=19  (max 27)
      5. MAX of individual piece scores used for final output
         (active pieces not dragged down by inactive ones)
      6. Bishop pair bonus  — +0.15 per bishop if both square colors covered
      7. Trapped penalty    — -0.75 to individual piece score if truly trapped
                             (0 legal moves AND no own pawn can free it)

    Buckets (best piece score):
      >= 1.5 → 2 (high)
      >= 0.8 → 1 (medium)
      else   → 0 (low/poor)

    Returns: 0, 1, or 2
    """
    board = chess.Board(fen)

    CENTER = {chess.D4, chess.D5, chess.E4, chess.E5}
    EXTENDED_CENTER = {
        chess.C3, chess.C4, chess.C5, chess.C6,
        chess.D3, chess.D4, chess.D5, chess.D6,
        chess.E3, chess.E4, chess.E5, chess.E6,
        chess.F3, chess.F4, chess.F5, chess.F6,
    }

    opp_pawn_attacks = chess.SquareSet()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color != color:
            opp_pawn_attacks |= board.attacks(sq)

    def is_forward(sq):
        rank = chess.square_rank(sq)
        return rank >= 4 if color == chess.WHITE else rank <= 3

    PIECE_TYPES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)

    THRESHOLDS = {
        chess.KNIGHT: (3,  6),
        chess.BISHOP: (10, 12),
        chess.ROOK:   (5,  10),
        chess.QUEEN:  (10, 19),
    }

    # Bishop pair check
    bishops = [
        sq for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.BISHOP
        and p.color == color
    ]
    has_bishop_pair = (
        len(bishops) >= 2 and
        len(set((chess.square_rank(sq) + chess.square_file(sq)) % 2 for sq in bishops)) == 2
    )

    piece_scores = []

    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if not p or p.color != color or p.piece_type not in PIECE_TYPES:
            continue

        attacks      = board.attacks(sq)
        safe_attacks = attacks - opp_pawn_attacks
        raw          = len(safe_attacks)

        # Weighted safe count for tiebreaker
        safe_weighted = sum(
            (1.5 if is_forward(t) else 1.0)
            + (1.0 if t in CENTER else 0.5 if t in EXTENDED_CENTER else 0.0)
            for t in safe_attacks
        )

        # Base score from safe move count vs per-piece thresholds
        lo, hi = THRESHOLDS[p.piece_type]
        if raw >= hi:
            base = 2.0
        elif raw >= lo:
            base = 1.0 + (raw - lo) / (hi - lo)
        else:
            base = raw / lo if lo > 0 else 0.0

        # Small center/forward tiebreaker (max 0.15 — won't flip a bucket)
        tiebreaker  = min(0.15, (safe_weighted / max(raw, 1) - 1.0) * 0.1) if raw > 0 else 0.0
        piece_score = min(2.0, base + tiebreaker)

        # Bishop pair bonus applied per bishop
        if has_bishop_pair and p.piece_type == chess.BISHOP:
            piece_score = min(2.0, piece_score + 0.15)

        # Trapped piece check: 0 legal moves AND no own pawn can free it
        has_legal = any(m.from_square == sq for m in board.legal_moves)
        if not has_legal:
            freed = False
            for pawn_move in [
                m for m in board.legal_moves
                if (pp := board.piece_at(m.from_square))
                and pp.piece_type == chess.PAWN
                and pp.color == color
            ]:
                board.push(pawn_move)
                board.turn = color
                if any(m.from_square == sq for m in board.legal_moves):
                    freed = True
                board.turn = not color
                board.pop()
                if freed:
                    break
            if not freed:
                piece_score = max(0.0, piece_score - 0.75)

        piece_scores.append(piece_score)

    if not piece_scores:
        return 0

    # Use MAX — best piece drives the score, not the average
    best = max(piece_scores)

    return best


# ── 9. Space Advantage ───────────────────────────────────────────────────────

def space_advantage_score(fen, color):
    """
    Count own pawns advanced past the center into opponent's half.

    White: rank 5+ (index >= 4)
    Black: rank 4- (index <= 3)

    Returns:
      0 → 0-1 advanced pawns
      1 → 2-3 advanced pawns
      2 → 4+ advanced pawns
    """
    board = chess.Board(fen)

    count = sum(
        1 for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.PAWN
        and p.color == color
        and (chess.square_rank(sq) >= 4 if color == chess.WHITE else chess.square_rank(sq) <= 3)
    )

    return count

# ── 10. Central Outposts ──────────────────────────────────────────────────────

CENTRAL_OUTPOST_SQUARES_WHITE = [chess.C5, chess.D5, chess.E5, chess.F5]
CENTRAL_OUTPOST_SQUARES_BLACK = [chess.C4, chess.D4, chess.E4, chess.F4]


def count_central_outposts(fen, color):
    """Count knights/bishops on central outpost squares not attacked by opp pawns."""
    board = chess.Board(fen)
    opp = not color

    opp_pawn_attacks = chess.SquareSet()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN and p.color == opp:
            opp_pawn_attacks |= board.attacks(sq)

    target_squares = (CENTRAL_OUTPOST_SQUARES_WHITE if color == chess.WHITE
                      else CENTRAL_OUTPOST_SQUARES_BLACK)

    count = 0
    for sq in target_squares:
        piece = board.piece_at(sq)
        if (piece and piece.color == color
            and piece.piece_type in (chess.KNIGHT, chess.BISHOP)
            and sq not in opp_pawn_attacks):
            count += 1

    return min(count, 2)
# ── 11. King Centralization ───────────────────────────────────────────────────

def king_centralization(fen, color):
    """Score king centralization (4=corner, 7=on center square)."""
    board   = chess.Board(fen)
    king_sq = board.king(color)
    if king_sq is None:
        return 0

    file = chess.square_file(king_sq)
    rank = chess.square_rank(king_sq)

    df = min(abs(file - 3), abs(file - 4))
    dr = min(abs(rank - 3), abs(rank - 4))
    distance = max(df, dr)

    return 7 - distance


# ── 12. Passed Pawns ──────────────────────────────────────────────────────────

def count_passed_pawns(fen, color):
    """Count this side's passed pawns (no opposing pawns blocking promotion)."""
    board = chess.Board(fen)

    own_pawns = [
        sq for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.PAWN
        and p.color == color
    ]
    opp_pawns = [
        sq for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.PAWN
        and p.color != color
    ]

    if not own_pawns:
        return 0

    passed = 0
    for sq in own_pawns:
        file = chess.square_file(sq)
        rank = chess.square_rank(sq)
        ranks_ahead = range(rank + 1, 8) if color == chess.WHITE else range(rank - 1, -1, -1)

        blocked = False
        for opp_sq in opp_pawns:
            if abs(chess.square_file(opp_sq) - file) > 1:
                continue
            if chess.square_rank(opp_sq) not in ranks_ahead:
                continue
            blocked = True
            break

        if not blocked:
            passed += 1

    return passed


# ── 13. Prophylactic Pawns ────────────────────────────────────────────────────

def count_prophylactic_pawns(fen, color):
    """Count own flank pawns on the 3rd/6th rank (proxy for prophylactic moves)."""
    board = chess.Board(fen)

    target_rank = 2 if color == chess.WHITE else 5
    flank_files = {0, 1, 6, 7}

    return sum(
        1 for sq in chess.SQUARES
        if (p := board.piece_at(sq))
        and p.piece_type == chess.PAWN
        and p.color == color
        and chess.square_rank(sq) == target_rank
        and chess.square_file(sq) in flank_files
    )
# ── 14. King Activity ─────────────────────────────────────────────────────────

def king_activity_score(fen, color):
    """Count safe squares around the king (not attacked by opponent)."""
    board   = chess.Board(fen)
    king_sq = board.king(color)
    if king_sq is None:
        return 0

    opp_attacks = chess.SquareSet()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.color != color:
            opp_attacks |= board.attacks(sq)

    safe_around = 0
    for sq in board.attacks(king_sq):
        if sq not in opp_attacks:
            safe_around += 1

    return safe_around
# ── Tests ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    all_tests = {

        "Bad Bishop": [
            ("8/8/8/8/8/8/8/B6K w - - 0 1",                                        chess.WHITE, 0, "No pawns → 0"),
            ("8/8/8/8/5P2/8/2B5/7K w - - 0 1",                                     chess.WHITE, 0, "Bishop c2, pawn f5 — same color, NOT on diagonal → 0"),
            ("8/8/8/8/2B5/8/5P2/7K w - - 0 1",                                     chess.WHITE, 0, "Bishop c4, pawn f2 — BEHIND bishop → 0"),
            ("8/8/8/8/5P2/8/P7/2B4K w - - 0 1",                                    chess.WHITE, 0, "Bishop c1, equal split, only right diagonal blocked → 0"),
            ("8/8/8/8/8/8/1PP1PP2/3B3K w - - 0 1",                                 chess.WHITE, 1, "Bishop d1, both diagonals blocked, equal split → fully blocked → 1"),
            ("8/8/8/8/1P6/2P5/8/B6K w - - 0 1",                                    chess.WHITE, 1, "Bishop a1 (corner), pawn b4 blocks only diagonal → 1"),
            ("8/8/8/8/5P2/8/8/2B4K w - - 0 1",                                     chess.WHITE, 1, "Bishop c1, pawn f4 — majority dark, right diagonal blocked → 1"),
            ("7k/8/8/8/2b5/1p6/8/7K b - - 0 1",                                    chess.BLACK, 1, "Black bishop c4, pawn b3 — ahead for black → 1"),
            ("8/8/8/8/8/8/1P1P1P2/B3B2K w - - 0 1",                                chess.WHITE, 2, "Bishops a1+e1, pawns b2+d2+f2 block both → 2"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 2, "Starting position white → 2"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.BLACK, 2, "Starting position black → 2"),
        ],

        "Double Pawns": [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position white → 0"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.BLACK, 0, "Starting position black → 0"),
            ("8/8/8/8/8/8/8/7K w - - 0 1",                                         chess.WHITE, 0, "No pawns → 0"),
            ("8/8/8/8/2P5/2P5/8/7K w - - 0 1",                                     chess.WHITE, 1, "Two white pawns on c-file → 1"),
            ("8/2p5/2p5/8/8/8/8/7K b - - 0 1",                                     chess.BLACK, 1, "Two black pawns on c-file → 1"),
            ("8/8/8/8/2P1P3/2P5/8/7K w - - 0 1",                                   chess.WHITE, 1, "Doubled on c-file, single on e-file → 1"),
            ("8/8/8/8/2P1P3/2P1P3/8/7K w - - 0 1",                                 chess.WHITE, 2, "Doubled on c + e files → 2"),
            ("8/8/8/8/2P5/2P5/2P5/7K w - - 0 1",                                   chess.WHITE, 2, "Triple pawn on c-file → 2"),
            ("8/8/8/2p5/2p5/2p5/8/7K b - - 0 1",                                   chess.BLACK, 2, "Triple black pawn on c-file → 2"),
            ("8/8/8/8/2P1P1P1/2P1P1P1/8/7K w - - 0 1",                             chess.WHITE, 2, "Doubled on c,e,g files — capped at 2"),
        ],

        "Pawn Islands": [
            ("8/8/8/8/8/8/8/7K w - - 0 1",                                         chess.WHITE, 0, "No pawns → 0"),
            ("8/8/8/8/8/8/PPPPPPPP/7K w - - 0 1",                                  chess.WHITE, 0, "All pawns consecutive → 1 island → 0"),
            ("8/8/8/8/8/8/PPP5/7K w - - 0 1",                                      chess.WHITE, 0, "Pawns a,b,c — 1 island → 0"),
            ("8/8/8/8/8/8/PP1PP3/7K w - - 0 1",                                    chess.WHITE, 1, "Pawns a,b + d,e — 2 islands → 1"),
            ("8/8/8/8/8/8/P6P/7K w - - 0 1",                                       chess.WHITE, 1, "Pawns a + h — 2 islands → 1"),
            ("8/2p4p/8/8/8/8/8/7K b - - 0 1",                                      chess.BLACK, 1, "Black pawns c + h — 2 islands → 1"),
            ("8/8/8/8/8/8/P1P1P3/7K w - - 0 1",                                    chess.WHITE, 2, "Pawns a,c,e — 3 islands → 2"),
            ("8/8/8/8/8/8/P1P1P1P1/7K w - - 0 1",                                  chess.WHITE, 2, "Pawns a,c,e,g — 4 islands → 2 (capped)"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position white → 1 island → 0"),
        ],

        "Rooks on Open Files": [
            ("8/8/8/8/8/8/PPPPPPPP/7K w - - 0 1",                                  chess.WHITE, 0, "No rooks → 0"),
            ("8/8/8/8/8/8/P7/R6K w - - 0 1",                                       chess.WHITE, 0, "White rook a1, own pawn a2 — closed → 0"),
            ("8/p7/8/8/8/8/8/R6K w - - 0 1",                                       chess.WHITE, 1, "White rook a1, black pawn a7 — semi-open → 1"),
            ("8/8/8/8/8/8/8/R6K w - - 0 1",                                        chess.WHITE, 1, "White rook a1, no pawns — fully open → 1"),
            ("8/8/8/8/8/8/8/R5RK w - - 0 1",                                       chess.WHITE, 2, "White rooks a1+g1, no pawns — both open → 2"),
            ("8/p5p1/8/8/8/8/1PPPPP2/R5RK w - - 0 1",                              chess.WHITE, 2, "Rooks a1+g1, black pawns a7+g7, no white pawns on a/g — semi-open → 2"),
            ("8/8/8/8/8/8/P7/R5RK w - - 0 1",                                      chess.WHITE, 1, "Rooks a1+g1, own pawn a2 — a closed, g open → 1"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position white → 0"),
        ],

        "Outpost Pieces": [
            ("8/8/8/3N4/8/8/8/7K w - - 0 1",                                       chess.WHITE, 1, "White knight d5, no black pawns → outpost → 1"),
            ("8/8/2p5/3N4/8/8/8/7K w - - 0 1",                                     chess.WHITE, 0, "White knight d5, black pawn c6 attacks d5 → 0"),
            ("8/8/8/3NN3/8/8/8/7K w - - 0 1",                                      chess.WHITE, 2, "Two knights d5+e5, no black pawns → 2"),
            ("8/8/8/8/3n4/8/PPP5/7K b - - 0 1",                                    chess.BLACK, 1, "Black knight d4, white pawns don't attack d4 → 1"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position — no pieces advanced → 0"),
        ],

        "King Safety": [
            ("8/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",                                 chess.WHITE, 2, "King e1, full pawn shield d2+e2+f2 → 2"),
            ("8/8/8/8/8/8/PPP5/6K1 w - - 0 1",                                     chess.WHITE, 0, "King g1, no pawns on f2/g2/h2 → 0"),
            ("8/8/8/8/8/8/PPPPPP2/6K1 w - - 0 1",                                  chess.WHITE, 1, "King g1, only f2 in shield → 1"),
            ("8/8/8/8/8/8/5PPP/6K1 w - - 0 1",                                     chess.WHITE, 2, "King g1, pawns f2+g2+h2 → 2"),
            ("6k1/5ppp/8/8/8/8/8/7K b - - 0 1",                                    chess.BLACK, 2, "Black king g8, pawns f7+g7+h7 → 2"),
            ("6k1/8/8/8/8/8/8/7K b - - 0 1",                                       chess.BLACK, 0, "Black king g8, no pawn shield → 0"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 2, "Starting position white → 2"),
        ],

        "Connected Rooks": [
            ("8/8/8/8/8/8/8/R6K w - - 0 1",                                        chess.WHITE, 0, "Only one rook → 0"),
            ("8/8/8/8/8/8/8/R5RK w - - 0 1",                                       chess.WHITE, 1, "Rooks a1+g1, nothing between → connected → 1"),
            ("8/8/8/8/8/8/8/R3B1RK w - - 0 1",                                     chess.WHITE, 0, "Rooks a1+g1, bishop e1 between → not connected → 0"),
            ("8/8/R7/8/8/8/8/R6K w - - 0 1",                                       chess.WHITE, 1, "Rooks a1+a6 same file, nothing between → connected → 1"),
            ("8/8/R7/8/8/P7/8/R6K w - - 0 1",                                      chess.WHITE, 0, "Rooks a1+a6, pawn a3 between → not connected → 0"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position — pieces between rooks → 0"),
        ],
 "King Centralization": [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",       chess.WHITE, 4, "Starting position Ke1 → corner-ish → 4"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",       chess.BLACK, 4, "Starting position Ke8 → corner-ish → 4"),
            ("8/8/8/8/4K3/8/8/8 w - - 0 1",                                    chess.WHITE, 7, "Ke4 on center → 7"),
            ("8/8/8/4K3/8/8/8/8 w - - 0 1",                                    chess.WHITE, 7, "Ke5 on center → 7"),
            ("8/8/8/8/8/8/8/7K w - - 0 1",                                     chess.WHITE, 4, "Kh1 corner → 4"),
            ("k7/8/8/8/8/8/8/7K w - - 0 1",                                    chess.BLACK, 4, "Ka8 corner → 4"),
            ("8/8/8/8/8/3K4/8/8 w - - 0 1",                                    chess.WHITE, 6, "Kd3 one step from center → 6"),
        ],
 
        "Passed Pawns": [
            ("8/8/8/8/8/8/8/7K w - - 0 1",                                     chess.WHITE, 0, "No pawns → 0"),
            ("8/8/8/3P4/8/8/8/7K w - - 0 1",                                   chess.WHITE, 1, "Pd5 alone, no opposition → 1"),
            ("8/8/3p4/3P4/8/8/8/7K w - - 0 1",                                 chess.WHITE, 0, "Pd5 vs pd6 blocked → 0"),
            ("8/8/2p5/3P4/8/8/8/7K w - - 0 1",                                 chess.WHITE, 0, "Pd5 vs pc6 (adjacent file) → 0"),
            ("8/p7/8/3P4/8/8/8/7K w - - 0 1",                                  chess.WHITE, 1, "Pd5 vs pa7 (far file) → 1"),
            ("8/8/8/PP6/8/8/8/7K w - - 0 1",                                   chess.WHITE, 2, "Pa5+Pb5, no opposition → 2"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",       chess.WHITE, 0, "Starting position — no passers → 0"),
        ],
 
        "Prophylactic Pawns": [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",       chess.WHITE, 0, "Starting position → 0"),
            ("rnbqkbnr/pppppppp/8/8/8/7P/PPPPPPP1/RNBQKBNR b KQkq - 0 1",      chess.WHITE, 1, "White Ph3 → 1"),
            ("rnbqkbnr/pppppppp/8/8/8/P6P/1PPPPPP1/RNBQKBNR b KQkq - 0 1",     chess.WHITE, 2, "White Ph3+Pa3 → 2"),
            ("rnbqkbnr/ppppppp1/7p/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",      chess.BLACK, 1, "Black ph6 → 1"),
            ("rnbqkbnr/p5pp/1p3p2/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",       chess.BLACK, 1, "Black pb6 (a-h flank), pf6 NOT flank → 1"),
            ("8/8/8/8/8/4P3/PPPP1PPP/RNBQKBNR w KQkq - 0 1",                   chess.WHITE, 0, "Pe3 is central, not flank → 0"),
        ],
    
 

        "Piece Mobility": [
            # ── No pieces ────────────────────────────────────────────────────
            ("8/8/8/8/8/8/8/7K w - - 0 1",                                         chess.WHITE, 0, "No pieces → 0"),

            # ── Low mobility ─────────────────────────────────────────────────
            ("8/8/8/8/8/8/8/N6K w - - 0 1",                                        chess.WHITE, 0, "Knight a1 corner — 2 safe moves → low → 0"),
            ("8/8/8/8/8/8/8/B6K w - - 0 1",                                        chess.WHITE, 0, "Bishop a1 — 7 sq but threshold lo=10 → low → 0"),

            # ── Safe mobility: all knight squares attacked by opp pawns ──────
            ("8/8/8/8/1p6/4p3/8/1N5K w - - 0 1",                                   chess.WHITE, 0, "Knight b1: pawns cover all escape squares → 0 safe → 0"),

            # ── Truly trapped piece ───────────────────────────────────────────
            ("8/8/8/8/8/1p6/PP6/B6K w - - 0 1",                                    chess.WHITE, 0, "Bishop a1 truly trapped — b2 own pawn, b3 black pawn blocks advance → 0"),

            # ── Medium mobility ───────────────────────────────────────────────
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 1, "Starting position — knights score ~1.0 (max) → medium → 1"),

            # ── High mobility ─────────────────────────────────────────────────
            ("8/8/8/3N4/8/8/8/7K w - - 0 1",                                       chess.WHITE, 2, "Knight d5 — 8 safe moves >= hi=6 → high → 2"),
            ("8/8/3b4/8/8/8/8/7K b - - 0 1",                                       chess.BLACK, 2, "Black bishop d6 — 11 safe moves → high → 2"),
            ("8/8/8/3Q4/8/8/8/7K w - - 0 1",                                       chess.WHITE, 2, "Queen d5 open board — 27 safe moves → high → 2"),
            ("8/8/8/3RR3/8/8/8/7K w - - 0 1",                                      chess.WHITE, 2, "Two rooks d5+e5 open board → high → 2"),
            ("8/8/8/3BB3/8/8/8/7K w - - 0 1",                                      chess.WHITE, 2, "Bishop pair d5+e5 open board + pair bonus → high → 2"),
        ],

        "Space Advantage": [
            ("8/8/8/8/8/8/PPPPPPPP/7K w - - 0 1",                                  chess.WHITE, 0, "All pawns on rank 2 — none advanced → 0"),
            ("8/8/8/PP6/8/8/8/7K w - - 0 1",                                       chess.WHITE, 1, "Two pawns on rank 5 → 1"),
            ("8/8/8/PPPP4/8/8/8/7K w - - 0 1",                                     chess.WHITE, 2, "Four pawns on rank 5 → 2"),
            ("8/8/8/8/8/pppp4/8/7K b - - 0 1",                                     chess.BLACK, 2, "Four black pawns on rank 3 → 2"),
            ("8/8/8/8/pp6/8/8/7K b - - 0 1",                                       chess.BLACK, 1, "Two black pawns on rank 4 → 1"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",          chess.WHITE, 0, "Starting position — no pawns advanced → 0"),
        ],
    }

    functions = {
        "Bad Bishop":          count_bad_bishops,
        "Double Pawns":        count_double_pawns,
        "Pawn Islands":        count_pawn_islands,
        "Rooks on Open Files": count_rooks_on_open_files,
        "Outpost Pieces":      count_outpost_pieces,
        "King Safety":         king_safety_score,
        "Connected Rooks":     are_rooks_connected,
        "Piece Mobility":      piece_mobility_score,
        "Space Advantage":     space_advantage_score,
        "King Centralization": king_centralization,
        "Passed Pawns":        count_passed_pawns,
        "Prophylactic Pawns":  count_prophylactic_pawns,
    }

    total_passed = 0
    total_failed = 0

    for name, tests in all_tests.items():
        print(f"\n{'─' * 60}")
        print(f"  {name}")
        print(f"{'─' * 60}")
        fn = functions[name]
        for fen, color, expected, desc in tests:
            result = fn(fen, color)
            status = "PASS" if result == expected else "FAIL"
            if status == "PASS": total_passed += 1
            else:                total_failed += 1
            print(f"  [{status}] {desc}")
            if status == "FAIL":
                print(f"           Expected {expected}, got {result}")

    print(f"\n{'═' * 60}")
    print(f"  {total_passed}/{total_passed + total_failed} tests passed")
    print(f"{'═' * 60}")
