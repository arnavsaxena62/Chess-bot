# Training loop and self-play
# Generates training data by having the model play against itself
# Labels positions with game outcomes and trains policy + value heads

import chess
import torch
import torch.nn.functional as F
import numpy as np
from board_encoding import board_to_input, move_to_index
from move_selection import get_move_probs
from model_io import save_model


def get_result(board):
    result = board.result()
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    return 0.0


def label_history(history, final_result):
    labeled = []
    for i, (board_input, move_idx, predicted_value) in enumerate(history):
        outcome = final_result if i % 2 == 0 else -final_result
        labeled.append((board_input, move_idx, outcome))
    return labeled


def play_self(model, max_moves=200, temperature=1.0):
    board = chess.Board()
    history = []

    while not board.is_game_over() and board.fullmove_number < max_moves:
        x = torch.tensor(board_to_input(board)).unsqueeze(0)
        with torch.no_grad():
            policy_logits, value = model(x)

        legal_moves, probs = get_move_probs(policy_logits.squeeze(), board)

        logits = torch.log(probs + 1e-8) / temperature
        logits -= logits.max()
        probs = torch.softmax(logits, dim=0)

        idx = torch.multinomial(probs, 1).item()
        move = legal_moves[idx]
        move_idx = move_to_index(move, board)

        history.append((board_to_input(board), move_idx, value.item()))
        board.push(move)

    return board, history


def train(model, optimizer, n_games=100, epochs=10, save_path=None):
    all_data = []

    for game_num in range(n_games):
        board, history = play_self(model, temperature=1.2)
        result = get_result(board)
        all_data.extend(label_history(history, result))
        print(f"Game {game_num + 1}/{n_games} — result: {board.result()}")

    for epoch in range(epochs):
        np.random.shuffle(all_data)
        total_loss = 0

        for board_input, move_idx, outcome in all_data:
            x = torch.tensor(board_input).unsqueeze(0)
            policy_logits, value = model(x)

            value_loss = (value.squeeze() - outcome) ** 2

            move_tensor = torch.tensor([move_idx])
            policy_loss = F.cross_entropy(policy_logits, move_tensor)

            loss = value_loss + policy_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs} — loss: {total_loss / len(all_data):.4f}")

    if save_path:
        save_model(model, save_path)
