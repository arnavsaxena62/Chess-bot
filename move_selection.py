# Move selection logic
# Handles masking illegal moves, applying temperature, and sampling from policy

import torch
from board_encoding import board_to_input, move_to_index


def get_move_probs(policy_logits, board):
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m, board) for m in legal_moves]

    mask = torch.full((4672,), float("-inf"))
    mask[legal_indices] = 0.0
    masked_logits = policy_logits + mask
    probs = torch.softmax(masked_logits, dim=0)

    return legal_moves, probs[legal_indices]


def select_move(model, board, temperature=0.1):
    x = torch.tensor(board_to_input(board)).unsqueeze(0)
    with torch.no_grad():
        policy_logits, value = model(x)

    legal_moves, probs = get_move_probs(policy_logits.squeeze(), board)

    if temperature == 0:
        idx = torch.argmax(probs).item()
        return legal_moves[idx], value.item()

    logits = torch.log(probs + 1e-8) / temperature
    logits -= logits.max()
    probs = torch.softmax(logits, dim=0)

    idx = torch.multinomial(probs, 1).item()
    return legal_moves[idx], value.item()
