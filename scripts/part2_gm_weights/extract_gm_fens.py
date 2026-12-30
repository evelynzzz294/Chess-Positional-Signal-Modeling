"""
GM FEN Extractor
================
Pulls grandmaster games (Lichess API or local PGN files) and extracts
clean, positional FENs suitable for training pawn-doubling / pawn-island /
bad-bishop CNN models and for the weight-learning step later.

Output CSV columns:
    fen           -- the board position (FEN string)
    move_played   -- the move the GM actually played from this position (UCI)
    player        -- target GM's Lichess username (or "pgn" for PGN-file mode)
    color         -- 'white' or 'black' (the GM's color in this game)
    game_id       -- Lichess game id, or filename:gameindex for PGN mode
    ply           -- half-move number where the FEN was captured

Filters applied:
    1. Only positions where it is the target GM's turn
    2. Skip while position is still in the opening book (Polyglot)
    3. Skip non-quiet positions:
         - last 2 plies contained a capture or check
         - Stockfish |eval| > QUIET_EVAL_CP centipawns (optional, slow)
    4. Skip positions before MIN_PLY (default 20 = move 10)

Usage:
    # Lichess API mode
    python extract_gm_fens.py --mode api \
        --players DrNykterstein,AnishGiri,LachesisQ \
        --max-games 200 --out gm_fens.csv

    # PGN file mode
    python extract_gm_fens.py --mode pgn --pgn-dir ./pgns --out gm_fens.csv

Requirements:
    pip install python-chess requests tqdm
    (Stockfish optional; install separately and pass --stockfish PATH)
"""

import argparse
import csv
import io
import os
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.polyglot
import requests
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------
MIN_PLY = 20                  # skip first 10 full moves (most are still book)
QUIET_LOOKBACK = 2            # plies to check for capture/check
QUIET_EVAL_CP = 150           # |eval| threshold for "quiet" (centipawns)
LICHESS_API = "https://lichess.org/api/games/user/{user}"
REQUEST_DELAY = 1.0           # seconds between API calls (Lichess politeness)


# ---------------------------------------------------------------------------
# Lichess API
# ---------------------------------------------------------------------------
def download_lichess_games(username, max_games=200, min_rating=2500,
                           perf_type="classical,rapid", token=None):
    """Stream games for a single Lichess user as a PGN string.

    Lichess streams up to ~300 games/min anonymously; use a token for higher
    quotas. We grab rated classical+rapid games only by default.
    """
    url = LICHESS_API.format(user=username)
    params = {
        "max": max_games,
        "rated": "true",
        "perfType": perf_type,
        "clocks": "false",
        "evals": "false",
        "opening": "false",
    }
    headers = {"Accept": "application/x-chess-pgn"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    print(f"  → fetching up to {max_games} games for {username}...")
    r = requests.get(url, params=params, headers=headers, stream=True, timeout=60)
    if r.status_code == 404:
        print(f"     ✗ user '{username}' not found on Lichess (skipping)")
        return ""
    r.raise_for_status()
    return r.text


# ---------------------------------------------------------------------------
# Position filters
# ---------------------------------------------------------------------------
def is_in_book(board, book_reader):
    """Return True if this position has an entry in the Polyglot book."""
    if book_reader is None:
        return False
    try:
        next(book_reader.find_all(board))
        return True
    except StopIteration:
        return False


def recent_was_noisy(board, lookback=QUIET_LOOKBACK):
    """Check if any of the last `lookback` plies was a capture or check."""
    move_stack = board.move_stack
    if not move_stack:
        return False
    # Replay last `lookback` moves on a copy to inspect them
    temp = board.copy()
    for _ in range(min(lookback, len(move_stack))):
        move = temp.pop()
        # We need the board state BEFORE the move to check is_capture
        if temp.is_capture(move):
            return True
        temp.push(move)
        if temp.is_check():
            return True
        temp.pop()
    return False


def is_quiet_eval(board, engine, eval_threshold_cp=QUIET_EVAL_CP, depth=8):
    """Optional Stockfish filter: skip wildly unbalanced positions."""
    if engine is None:
        return True
    try:
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        score = info["score"].white().score(mate_score=10000)
        if score is None:
            return True
        return abs(score) <= eval_threshold_cp
    except Exception:
        return True  # fail-open so we don't lose data on engine hiccups


# ---------------------------------------------------------------------------
# Core: walk a game and emit FENs
# ---------------------------------------------------------------------------
def extract_from_game(game, target_player, game_id, book_reader=None,
                      engine=None, min_ply=MIN_PLY):
    """Yield (fen, move_played_uci, color, ply) for each qualifying position.

    target_player: lowercase Lichess username (or None in PGN mode = both sides)
    """
    headers = game.headers
    white = headers.get("White", "").lower()
    black = headers.get("Black", "").lower()

    if target_player is not None:
        if target_player == white:
            target_color = chess.WHITE
        elif target_player == black:
            target_color = chess.BLACK
        else:
            return  # target didn't play this game
    else:
        target_color = None  # accept both sides

    board = game.board()
    ply = 0
    for move in game.mainline_moves():
        # Decide whether to emit BEFORE pushing the move
        emit = True
        if ply < min_ply:
            emit = False
        if emit and target_color is not None and board.turn != target_color:
            emit = False
        if emit and is_in_book(board, book_reader):
            emit = False
        if emit and recent_was_noisy(board):
            emit = False
        if emit and not is_quiet_eval(board, engine):
            emit = False

        if emit:
            color_str = "white" if board.turn == chess.WHITE else "black"
            yield (board.fen(), move.uci(), color_str, ply)

        board.push(move)
        ply += 1


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
def run_api_mode(players, args, writer, book_reader, engine):
    for player in players:
        pgn_text = download_lichess_games(
            player,
            max_games=args.max_games,
            min_rating=args.min_rating,
            token=args.lichess_token,
        )
        if not pgn_text:
            continue

        pgn_io = io.StringIO(pgn_text)
        game_idx = 0
        n_emitted = 0
        while True:
            game = chess.pgn.read_game(pgn_io)
            if game is None:
                break
            game_id = game.headers.get("Site", f"{player}#{game_idx}").split("/")[-1]
            for fen, move_uci, color, ply in extract_from_game(
                game, player.lower(), game_id, book_reader, engine, args.min_ply
            ):
                writer.writerow([fen, move_uci, player, color, game_id, ply])
                n_emitted += 1
            game_idx += 1

        print(f"     ✓ {game_idx} games → {n_emitted} FENs from {player}")
        time.sleep(REQUEST_DELAY)


def run_pgn_mode(pgn_dir, args, writer, book_reader, engine):
    pgn_files = sorted(Path(pgn_dir).glob("*.pgn"))
    if not pgn_files:
        print(f"  ✗ no .pgn files found in {pgn_dir}")
        return

    for pgn_path in pgn_files:
        print(f"  → reading {pgn_path.name}")
        n_emitted, game_idx = 0, 0
        with open(pgn_path, encoding="utf-8", errors="ignore") as f:
            pbar = tqdm(desc=pgn_path.name, unit="game")
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                game_id = f"{pgn_path.stem}:{game_idx}"
                # In PGN mode we accept both sides by default; if you want
                # to restrict, pass --players and we'll match against names.
                target = None
                if args.players:
                    white = game.headers.get("White", "").lower()
                    black = game.headers.get("Black", "").lower()
                    targets_lower = [p.lower() for p in args.players]
                    if any(t in white for t in targets_lower):
                        target = white
                    elif any(t in black for t in targets_lower):
                        target = black
                    else:
                        game_idx += 1
                        pbar.update(1)
                        continue

                for fen, move_uci, color, ply in extract_from_game(
                    game, target, game_id, book_reader, engine, args.min_ply
                ):
                    player_label = target if target else "pgn"
                    writer.writerow(
                        [fen, move_uci, player_label, color, game_id, ply]
                    )
                    n_emitted += 1
                game_idx += 1
                pbar.update(1)
            pbar.close()
        print(f"     ✓ {game_idx} games → {n_emitted} FENs from {pgn_path.name}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["api", "pgn"], required=True)
    p.add_argument("--players", type=lambda s: s.split(","), default=[],
                   help="Comma-separated Lichess usernames (api mode) "
                        "or substrings to match in PGN headers (pgn mode).")
    p.add_argument("--pgn-dir", default="./pgns", help="Directory of .pgn files (pgn mode).")
    p.add_argument("--out", default="gm_fens.csv", help="Output CSV path.")
    p.add_argument("--max-games", type=int, default=200,
                   help="Max games per player (api mode).")
    p.add_argument("--min-rating", type=int, default=2500,
                   help="Min rating filter for Lichess API.")
    p.add_argument("--min-ply", type=int, default=MIN_PLY,
                   help="Skip positions before this half-move number.")
    p.add_argument("--book", default=None,
                   help="Path to Polyglot .bin opening book (optional).")
    p.add_argument("--stockfish", default=None,
                   help="Path to Stockfish binary (optional, enables eval filter).")
    p.add_argument("--lichess-token", default=os.environ.get("LICHESS_TOKEN"),
                   help="Lichess API token (raises rate limit).")
    args = p.parse_args()

    # Open optional opening book
    book_reader = None
    if args.book and Path(args.book).exists():
        book_reader = chess.polyglot.open_reader(args.book)
        print(f"  ✓ opening book loaded: {args.book}")
    else:
        print("  ⚠  no Polyglot book provided — out-of-book filter disabled")

    # Open optional Stockfish
    engine = None
    if args.stockfish and Path(args.stockfish).exists():
        engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        print(f"  ✓ Stockfish engine loaded: {args.stockfish}")
    else:
        print("  ⚠  no Stockfish provided — eval filter disabled (faster)")

    # Open output CSV
    with open(args.out, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(["fen", "move_played", "player", "color", "game_id", "ply"])

        if args.mode == "api":
            if not args.players:
                raise SystemExit("--players required in api mode")
            run_api_mode(args.players, args, writer, book_reader, engine)
        else:
            run_pgn_mode(args.pgn_dir, args, writer, book_reader, engine)

    if engine:
        engine.quit()
    if book_reader:
        book_reader.close()

    print(f"\n✓ Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
