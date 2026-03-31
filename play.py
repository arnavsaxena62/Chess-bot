# Interactive play interface
# Renders the board with colored squares, piece symbols, and game info sidebar
# Supports algebraic and UCI notation, move hints, captured pieces display

import os
import chess
from model_io import load_model
from move_selection import select_move


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
CYAN = "\033[36m"
WHITE_FG = "\033[97m"
BLACK_FG = "\033[30m"

LIGHT_SQ = "\033[48;5;252m"
DARK_SQ = "\033[48;5;101m"
LIGHT_HIGHLIGHT = "\033[48;5;194m"
DARK_HIGHLIGHT = "\033[48;5;64m"

PIECES = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
}


def piece_symbol(piece):
    if piece is None:
        return " "
    return PIECES.get(piece.symbol(), piece.symbol())


def is_light_square(file, rank):
    return (file + rank) % 2 == 0


def print_board(board, last_move=None, legal_hints=None):
    last_from = last_move.from_square if last_move else -1
    last_to = last_move.to_square if last_move else -1

    header = f"  {'a':^3}{'b':^3}{'c':^3}{'d':^3}{'e':^3}{'f':^3}{'g':^3}{'h':^3}"
    print(f"\n{header}")
    print("  ┌───┬───┬───┬───┬───┬───┬───┬───┐")

    for rank in range(7, -1, -1):
        row = f"{rank+1} │"
        for file in range(8):
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            sym = piece_symbol(piece)

            highlighted = sq == last_from or sq == last_to
            light = is_light_square(file, rank)

            if highlighted:
                bg = LIGHT_HIGHLIGHT if light else DARK_HIGHLIGHT
            else:
                bg = LIGHT_SQ if light else DARK_SQ

            is_white = piece and piece.color == chess.WHITE
            fg = WHITE_FG if is_white else BLACK_FG

            row += f"{bg}{fg} {sym} {RESET}"
            if file < 7:
                row += "│"
            else:
                row += f"│ {rank+1}"

        print(row)
        if rank > 0:
            print("  ├───┼───┼───┼───┼───┼───┼───┼───┤")
        else:
            print("  └───┴───┴───┴───┴───┴───┴───┴───┘")

    print(f"{header}\n")

    if legal_hints:
        hint_str = ", ".join(sorted([m.uci()[:4] for m in legal_hints[:20]]))
        if len(legal_hints) > 20:
            hint_str += f" +{len(legal_hints) - 20} more"
        print(f"  {DIM}Legal moves ({len(legal_hints)}): {hint_str}{RESET}\n")


def print_sidebar(board, move_list, captured_white, captured_black, bot_eval):
    print(f"  {BOLD}Move History{RESET}")
    print(f"  {'─' * 20}")

    for i in range(0, len(move_list), 2):
        move_num = i // 2 + 1
        w = move_list[i] if i < len(move_list) else ""
        b = move_list[i + 1] if i + 1 < len(move_list) else ""
        print(f"  {move_num:>2}. {w:<8} {b}")

    print()

    if captured_white:
        syms = "".join([PIECES.get(p.symbol(), " ") for p in captured_white])
        print(f"  {DIM}Captured by you: {syms}{RESET}")
    if captured_black:
        syms = "".join([PIECES.get(p.symbol(), " ") for p in captured_black])
        print(f"  {DIM}Captured by bot: {syms}{RESET}")

    if bot_eval is not None:
        bar_len = 20
        filled = int((bot_eval + 1) / 2 * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        label = f"{bot_eval:+.2f}"
        print(f"\n  {DIM}Bot eval: [{bar}] {label}{RESET}")

    print()


def get_captured(board, move_list):
    temp = chess.Board()
    captured_white = []
    captured_black = []

    for uci in move_list:
        move = chess.Move.from_uci(uci)
        piece = temp.piece_at(move.to_square)
        if piece:
            if piece.color == chess.WHITE:
                captured_black.append(piece)
            else:
                captured_white.append(piece)
        temp.push(move)

    piece_order = {
        chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2,
        chess.KNIGHT: 3, chess.PAWN: 4,
    }
    captured_white.sort(key=lambda p: piece_order.get(p.piece_type, 5))
    captured_black.sort(key=lambda p: piece_order.get(p.piece_type, 5))

    return captured_white, captured_black


def parse_move(text, board):
    text = text.strip().lower()

    if text in ("quit", "q", "exit"):
        return "quit"
    if text in ("resign", "res"):
        return "resign"
    if text in ("undo", "u", "takeback"):
        return "undo"
    if text in ("hints", "h", "legal", "l"):
        return "hints"

    try:
        move = chess.Move.from_uci(text)
        if move in board.legal_moves:
            return move
    except ValueError:
        pass

    try:
        move = board.parse_san(text)
        if move in board.legal_moves:
            return move
    except (ValueError, chess.IllegalMoveError):
        pass

    return None


def play_human(model_path, color="black"):
    model = load_model(model_path)
    board = chess.Board()

    human_color = chess.WHITE if color.lower() == "white" else chess.BLACK

    os.system("cls" if os.name == "nt" else "clear")
    print(f"\n  {BOLD}Chessbot{RESET}  {DIM}— You play as {'White' if human_color == chess.WHITE else 'Black'}{RESET}")
    print(f"  {DIM}Moves: e4, Nf3, e2e4, e7e8q  |  Commands: quit, resign, undo, hints{RESET}")
    print(f"  {'─' * 60}")

    move_stack = [board.fen()]
    move_list = []
    last_move = None
    bot_eval = None

    while not board.is_game_over():
        captured_white, captured_black = get_captured(board, move_list)

        os.system("cls" if os.name == "nt" else "clear")
        print(f"\n  {BOLD}Chessbot{RESET}  {DIM}— You play as {'White' if human_color == chess.WHITE else 'Black'}{RESET}")
        print(f"  {DIM}Moves: e4, Nf3, e2e4  |  Commands: quit, resign, undo, hints{RESET}")
        print(f"  {'─' * 60}")

        print_board(board, last_move=last_move)
        print_sidebar(board, move_list, captured_white, captured_black, bot_eval)

        if board.turn == human_color:
            turn_label = f"{BOLD}{GREEN}Your turn{RESET}" if board.turn == chess.WHITE else f"{BOLD}{GREEN}Your turn{RESET}"
        else:
            turn_label = f"{BOLD}{YELLOW}Bot thinking...{RESET}"

        print(f"  {turn_label}", end="", flush=True)

        if board.turn == human_color:
            while True:
                try:
                    uinput = input(" > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print(f"\n{DIM}Quitting.{RESET}")
                    return

                result = parse_move(uinput, board)

                if result == "quit":
                    print(f"\n{DIM}Game aborted.{RESET}")
                    return
                if result == "resign":
                    print(f"\n{RED}You resigned.{RESET}")
                    break
                if result == "undo":
                    if len(move_stack) > 1:
                        board.pop()
                        board.pop()
                        move_stack.pop()
                        move_stack.pop()
                        move_list.pop()
                        move_list.pop()
                        last_move = chess.Move.from_uci(move_list[-1]) if move_list else None
                        continue
                    else:
                        print(f"  {DIM}Nothing to undo.{RESET}")
                        continue
                if result == "hints":
                    os.system("cls" if os.name == "nt" else "clear")
                    print(f"\n  {BOLD}Chessbot{RESET}  {DIM}— You play as {'White' if human_color == chess.WHITE else 'Black'}{RESET}")
                    print(f"  {DIM}Moves: e4, Nf3, e2e4  |  Commands: quit, resign, undo, hints{RESET}")
                    print(f"  {'─' * 60}")
                    print_board(board, last_move=last_move, legal_hints=list(board.legal_moves))
                    print(f"  {GREEN}Your turn{RESET}")
                    continue

                if result is None:
                    print(f"  {RED}Invalid move. Try e4, Nf3, or e2e4.{RESET}")
                    continue

                board.push(result)
                move_stack.append(board.fen())
                move_list.append(result.uci())
                last_move = result
                break

            if board.is_game_over():
                break
        else:
            move, val = select_move(model, board, temperature=0.0)
            bot_eval = val
            board.push(move)
            move_stack.append(board.fen())
            move_list.append(move.uci())
            last_move = move

    captured_white, captured_black = get_captured(board, move_list)

    os.system("cls" if os.name == "nt" else "clear")
    print(f"\n  {BOLD}Chessbot{RESET}  {DIM}— You play as {'White' if human_color == chess.WHITE else 'Black'}{RESET}")
    print(f"  {'─' * 60}")

    print_board(board, last_move=last_move)
    print_sidebar(board, move_list, captured_white, captured_black, bot_eval)

    res = board.result()
    print(f"  {BOLD}Game over: {res}{RESET}")

    if res == "1-0":
        msg = "You win!" if human_color == chess.WHITE else "Bot wins!"
        color_code = GREEN if human_color == chess.WHITE else RED
    elif res == "0-1":
        msg = "Bot wins!" if human_color == chess.BLACK else "You win!"
        color_code = GREEN if human_color == chess.BLACK else RED
    else:
        msg = "Draw."
        color_code = YELLOW

    print(f"  {BOLD}{color_code}{msg}{RESET}\n")
