# Board encoding and move representation
# Converts chess.Board objects to neural network input tensors
# Maps moves to indices in the policy output space

import chess
import numpy as np


def board_to_input(board):
    planes = np.zeros((12, 64), dtype=np.float32)
    for i, color in enumerate(chess.COLORS):
        for j, piece_type in enumerate(chess.PIECE_TYPES):
            mask = board.pieces_mask(piece_type, color)
            for sq in chess.scan_forward(mask):
                planes[i * 6 + j, sq] = 1.0

    extras = np.array(
        [
            float(board.turn),
            float(board.has_kingside_castling_rights(chess.WHITE)),
            float(board.has_queenside_castling_rights(chess.WHITE)),
            float(board.has_kingside_castling_rights(chess.BLACK)),
            float(board.has_queenside_castling_rights(chess.BLACK)),
            float(board.ep_square / 63) if board.ep_square else 0.0,
            float(board.halfmove_clock / 100),
        ],
        dtype=np.float32,
    )

    return np.concatenate([planes.flatten(), extras])


def move_to_index(move, board):
    from_sq = move.from_square
    to_sq = move.to_square

    file_diff = chess.square_file(to_sq) - chess.square_file(from_sq)
    rank_diff = chess.square_rank(to_sq) - chess.square_rank(from_sq)

    knight_offsets = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ]
    if (rank_diff, file_diff) in knight_offsets:
        knight_idx = knight_offsets.index((rank_diff, file_diff))
        return from_sq * 73 + 56 + knight_idx

    if move.promotion and move.promotion != chess.QUEEN:
        promo_piece = [chess.KNIGHT, chess.BISHOP, chess.ROOK].index(move.promotion)
        promo_dir = file_diff + 1
        return from_sq * 73 + 56 + 8 + promo_dir * 3 + promo_piece

    directions = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    norm_rank = (
        rank_diff // max(abs(rank_diff), abs(file_diff)) if rank_diff != 0 else 0
    )
    norm_file = (
        file_diff // max(abs(rank_diff), abs(file_diff)) if file_diff != 0 else 0
    )
    direction_idx = directions.index((norm_rank, norm_file))
    distance = max(abs(rank_diff), abs(file_diff)) - 1

    return from_sq * 73 + direction_idx * 7 + distance
