# Interactive play interface
# Renders the board with Unicode pieces and handles human input
# Supports resign, undo, and quit commands

import chess
from model_io import load_model
from move_selection import select_move


def print_board(board):
    symbols = {
        "P": "♙",
        "N": "♘",
        "B": "♗",
        "R": "♖",
        "Q": "♕",
        "K": "♔",
        "p": "♟",
        "n": "♞",
        "b": "♝",
        "r": "♜",
        "q": "♛",
        "k": "♚",
    }
    print("\n  +---+---+---+---+---+---+---+---+")
    for rank in range(7, -1, -1):
        print(f"{rank+1} |", end="")
        for file in range(8):
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            ch = " " if piece is None else symbols.get(piece.symbol(), piece.symbol())
            print(f" {ch} |", end="")
        print(f"\n  +---+---+---+---+---+---+---+---+")
    print("    a   b   c   d   e   f   g   h\n")


def play_human(model_path, color="black"):
    model = load_model(model_path)
    board = chess.Board()

    human_color = chess.WHITE if color.lower() == "white" else chess.BLACK

    print(f"\nYou play as {'WHITE' if human_color == chess.WHITE else 'BLACK'}")
    print("Commands: e2e4, resign, undo, quit")

    move_stack = [board.fen()]

    while not board.is_game_over():
        print_board(board)

        if board.turn == human_color:
            while True:
                try:
                    uinput = input("Your move: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nQuitting.")
                    return

                if uinput.lower() == "quit":
                    print("Game aborted.")
                    return
                if uinput.lower() == "resign":
                    print("You resigned.")
                    break
                if uinput.lower() == "undo" and len(move_stack) > 1:
                    board.pop()
                    board.pop()
                    move_stack.pop()
                    move_stack.pop()
                    print("Undid last move pair.")
                    print_board(board)
                    continue
                if uinput.lower() == "undo":
                    print("Nothing to undo.")
                    continue

                try:
                    move = chess.Move.from_uci(uinput)
                    if move in board.legal_moves:
                        board.push(move)
                        move_stack.append(board.fen())
                        break
                    else:
                        print("Illegal move.")
                except ValueError:
                    print("Bad format. Use e2e4, e7e8q, etc.")

            if board.is_game_over():
                break
        else:
            print("Bot thinking...", end=" ", flush=True)
            move, val = select_move(model, board, temperature=0.0)
            board.push(move)
            move_stack.append(board.fen())
            print(f"{move.uci()}  (eval: {val:+.2f})")

    print_board(board)
    res = board.result()
    print(f"Game over: {res}")
    if res == "1-0":
        print("White wins!" if human_color == chess.WHITE else "Bot wins!")
    elif res == "0-1":
        print("Bot wins!" if human_color == chess.BLACK else "Black wins!")
    else:
        print("Draw.")
