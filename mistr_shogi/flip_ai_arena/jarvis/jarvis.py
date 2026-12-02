"""PyTorch MLP agent for the FLIP AI Arena."""

import random
from pathlib import Path

import torch
from torch import nn

BOARD_SIZE = 10
MAX_FLIPS = 3
EXPLORATION_TOP_K = 2
SEARCH_CANDIDATES = 12
INPUT_SIZE = BOARD_SIZE * BOARD_SIZE * 3 + 2
OUTPUT_SIZE = BOARD_SIZE * BOARD_SIZE * 2
MODEL_PATH = Path(__file__).with_name("jarvis_model.pt")
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
FIVE_WINDOWS = tuple(
    tuple((row + i * row_step, col + i * col_step) for i in range(5))
    for row_step, col_step in DIRECTIONS
    for row in range(BOARD_SIZE)
    for col in range(BOARD_SIZE)
    if 0 <= row + 4 * row_step < BOARD_SIZE
    and 0 <= col + 4 * col_step < BOARD_SIZE
)
LINE_WEIGHTS = (0, 1, 8, 64, 512, 1_000_000)


class FlipMLP(nn.Module):
    def __init__(self, hidden_size=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, OUTPUT_SIZE),
        )

    def forward(self, state):
        return self.layers(state)


def _validate_state(board, my_color, my_flips, opponent_flips):
    if len(board) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in board):
        raise ValueError("Deska musí mít rozměry 10×10.")
    if my_color not in ("R", "B"):
        raise ValueError("Barva hráče musí být 'R' nebo 'B'.")
    if any(cell not in ("R", "B", ".") for row in board for cell in row):
        raise ValueError("Deska obsahuje neznámou hodnotu políčka.")
    if not 0 <= my_flips <= MAX_FLIPS or not 0 <= opponent_flips <= MAX_FLIPS:
        raise ValueError("Počet zbývajících FLIPů musí být mezi 0 a 3.")


def encode_state(board, my_color, my_flips, opponent_flips):
    """Encode the board from the current player's perspective."""
    _validate_state(board, my_color, my_flips, opponent_flips)
    opponent = "B" if my_color == "R" else "R"
    values = []
    for row in board:
        for cell in row:
            values.extend((cell == my_color, cell == opponent, cell == "."))
    values.extend((my_flips / MAX_FLIPS, opponent_flips / MAX_FLIPS))
    return torch.tensor(values, dtype=torch.float32)


def legal_action_mask(board, my_color, my_flips, opponent_flips):
    """Return a boolean mask for the 100 placements and 100 FLIP actions."""
    _validate_state(board, my_color, my_flips, opponent_flips)
    opponent = "B" if my_color == "R" else "R"
    legal = [False] * OUTPUT_SIZE
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            index = row * BOARD_SIZE + col
            legal[index] = board[row][col] == "."
            legal[BOARD_SIZE * BOARD_SIZE + index] = (
                my_flips > 0 and board[row][col] == opponent
            )
    return torch.tensor(legal, dtype=torch.bool)


def _wins_through(board, row, col, color):
    for row_step, col_step in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        for direction in (-1, 1):
            r = row + direction * row_step
            c = col + direction * col_step
            while (
                0 <= r < BOARD_SIZE
                and 0 <= c < BOARD_SIZE
                and board[r][c] == color
            ):
                count += 1
                r += direction * row_step
                c += direction * col_step
        if count >= 5:
            return True
    return False


def _move_wins(board, row, col, color):
    previous = board[row][col]
    board[row][col] = color
    wins = _wins_through(board, row, col, color)
    board[row][col] = previous
    return wins


def _winning_moves(board, color, flips):
    opponent = "B" if color == "R" else "R"
    winning = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            cell = board[row][col]
            if cell == "." and _move_wins(board, row, col, color):
                winning.append(row * BOARD_SIZE + col)
            elif flips > 0 and cell == opponent:
                if _move_wins(board, row, col, color):
                    winning.append(BOARD_SIZE * BOARD_SIZE + row * BOARD_SIZE + col)
    return winning


def _position_score(board, my_color, my_flips, opponent_flips):
    opponent = "B" if my_color == "R" else "R"
    score = 6 * (my_flips - opponent_flips)
    for window in FIVE_WINDOWS:
        my_count = sum(board[row][col] == my_color for row, col in window)
        opponent_count = sum(
            board[row][col] == opponent for row, col in window
        )
        if my_count and not opponent_count:
            score += LINE_WEIGHTS[my_count]
        elif opponent_count and not my_count:
            score -= 1.1 * LINE_WEIGHTS[opponent_count]
    return score


def _worst_reply_score(board, action_index, my_color, my_flips, opponent_flips):
    opponent = "B" if my_color == "R" else "R"
    cell_index = action_index % (BOARD_SIZE * BOARD_SIZE)
    row, col = divmod(cell_index, BOARD_SIZE)
    previous = board[row][col]
    board[row][col] = my_color
    remaining_my_flips = my_flips - int(action_index >= BOARD_SIZE * BOARD_SIZE)
    if _wins_through(board, row, col, my_color):
        board[row][col] = previous
        return LINE_WEIGHTS[5]

    replies = legal_action_mask(
        board, opponent, opponent_flips, remaining_my_flips
    ).nonzero(as_tuple=True)[0].tolist()
    if not replies:
        score = _position_score(
            board, my_color, remaining_my_flips, opponent_flips
        )
        board[row][col] = previous
        return score

    worst_score = float("inf")
    for reply_index in replies:
        reply_cell = reply_index % (BOARD_SIZE * BOARD_SIZE)
        reply_row, reply_col = divmod(reply_cell, BOARD_SIZE)
        reply_previous = board[reply_row][reply_col]
        board[reply_row][reply_col] = opponent
        if _wins_through(board, reply_row, reply_col, opponent):
            score = -LINE_WEIGHTS[5]
        else:
            remaining_opponent_flips = (
                opponent_flips - int(reply_index >= BOARD_SIZE * BOARD_SIZE)
            )
            score = _position_score(
                board,
                my_color,
                remaining_my_flips,
                remaining_opponent_flips,
            )
        board[reply_row][reply_col] = reply_previous
        worst_score = min(worst_score, score)
        if worst_score <= -LINE_WEIGHTS[5]:
            break
    board[row][col] = previous
    return worst_score


def _forces_win_next_turn(
    board, action_index, my_color, my_flips, opponent_flips
):
    opponent = "B" if my_color == "R" else "R"
    cell_index = action_index % (BOARD_SIZE * BOARD_SIZE)
    row, col = divmod(cell_index, BOARD_SIZE)
    previous = board[row][col]
    board[row][col] = my_color
    remaining_my_flips = my_flips - int(action_index >= BOARD_SIZE * BOARD_SIZE)

    if _wins_through(board, row, col, my_color):
        board[row][col] = previous
        return False

    replies = legal_action_mask(
        board, opponent, opponent_flips, remaining_my_flips
    ).nonzero(as_tuple=True)[0].tolist()
    if not replies:
        board[row][col] = previous
        return False

    for reply_index in replies:
        reply_cell = reply_index % (BOARD_SIZE * BOARD_SIZE)
        reply_row, reply_col = divmod(reply_cell, BOARD_SIZE)
        reply_previous = board[reply_row][reply_col]
        board[reply_row][reply_col] = opponent
        opponent_wins = _wins_through(board, reply_row, reply_col, opponent)
        has_winning_reply = False
        if not opponent_wins:
            has_winning_reply = bool(
                _winning_moves(board, my_color, remaining_my_flips)
            )
        board[reply_row][reply_col] = reply_previous
        if opponent_wins or not has_winning_reply:
            board[row][col] = previous
            return False

    board[row][col] = previous
    return True


def _tactical_mask(board, my_color, my_flips, opponent_flips, legal):
    legal_indices = legal.nonzero(as_tuple=True)[0].tolist()
    winning_moves = [
        index
        for index in legal_indices
        if _move_wins(
            board,
            (index % (BOARD_SIZE * BOARD_SIZE)) // BOARD_SIZE,
            index % BOARD_SIZE,
            my_color,
        )
    ]
    if winning_moves:
        selected = winning_moves
    else:
        opponent = "B" if my_color == "R" else "R"
        safe_moves = []
        least_threatened_moves = []
        fewest_winning_replies = None
        for index in legal_indices:
            cell_index = index % (BOARD_SIZE * BOARD_SIZE)
            row, col = divmod(cell_index, BOARD_SIZE)
            previous = board[row][col]
            board[row][col] = my_color
            winning_replies = len(
                _winning_moves(board, opponent, opponent_flips)
            )
            board[row][col] = previous
            if winning_replies == 0:
                safe_moves.append(index)
            elif (
                fewest_winning_replies is None
                or winning_replies < fewest_winning_replies
            ):
                fewest_winning_replies = winning_replies
                least_threatened_moves = [index]
            elif winning_replies == fewest_winning_replies:
                least_threatened_moves.append(index)
        selected = safe_moves or least_threatened_moves

    tactical = torch.zeros_like(legal)
    tactical[selected] = True
    return tactical


def choose_move(model, board, my_color, my_flips, opponent_flips, rng=None):
    state = encode_state(board, my_color, my_flips, opponent_flips).unsqueeze(0)
    legal = legal_action_mask(board, my_color, my_flips, opponent_flips)
    if not legal.any():
        raise ValueError("Na desce není žádný legální tah.")
    legal = _tactical_mask(board, my_color, my_flips, opponent_flips, legal)
    with torch.inference_mode():
        scores = model(state)[0].masked_fill(~legal, -torch.inf)
        candidate_count = min(SEARCH_CANDIDATES, int(legal.sum().item()))
        candidates = torch.topk(scores, candidate_count).indices.tolist()
        forced_wins = [
            index
            for index in candidates
            if _forces_win_next_turn(
                board, index, my_color, my_flips, opponent_flips
            )
        ]
        if forced_wins:
            candidates = forced_wins
        ranked_candidates = sorted(
            candidates,
            key=lambda index: (
                _worst_reply_score(
                    board, index, my_color, my_flips, opponent_flips
                ),
                float(scores[index].item()),
            ),
            reverse=True,
        )
        if rng is None:
            action_index = ranked_candidates[0]
        else:
            exploration_count = min(
                EXPLORATION_TOP_K, len(ranked_candidates)
            )
            action_index = rng.choice(ranked_candidates[:exploration_count])
    action = "flip" if action_index >= BOARD_SIZE * BOARD_SIZE else "place"
    cell_index = action_index % (BOARD_SIZE * BOARD_SIZE)
    return action, cell_index // BOARD_SIZE, cell_index % BOARD_SIZE


def load_model(path=MODEL_PATH):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError(f"Nepodporovaný formát modelu v souboru: {path}")
    model = FlipMLP(hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def make_agent(model_path):
    """Create an arena entry point that lazily loads its own checkpoint."""
    model_path = Path(model_path)
    model = None
    rng = random.Random()

    def agent_move(board, my_color, my_flips, opponent_flips):
        nonlocal model
        if model is None:
            model = load_model(model_path)
        return choose_move(model, board, my_color, my_flips, opponent_flips, rng)

    return agent_move


NAME = "Jarvis"
next_move = make_agent(MODEL_PATH)
