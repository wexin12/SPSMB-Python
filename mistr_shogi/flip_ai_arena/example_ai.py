import os

import torch
import torch.nn as nn


NAME = "Magnat lvl. 100"

BOARD_SIZE = 10
WIN_LENGTH = 5
INPUT_SIZE = 102
OUTPUT_SIZE = 200
MAX_FLIPS = 3

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "flip_model.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlipNet(nn.Module):
    """Stejná architektura jako při trénování modelu."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, OUTPUT_SIZE)
        )

    def forward(self, x):
        return self.network(x)


# Načtení natrénovaného modelu
model = FlipNet().to(DEVICE)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model nebyl nalezen: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint.get("input_size") != INPUT_SIZE:
    raise ValueError("Nesouhlasí input_size modelu!")

if checkpoint.get("board_size") != BOARD_SIZE:
    raise ValueError("Nesouhlasí board_size modelu!")

old_state = checkpoint["model_state_dict"]
if old_state["network.4.weight"].shape[0] == 100:
    # Zpětná kompatibilita se starým modelem: zachováme naučené place výstupy.
    new_state = model.state_dict()
    for key in ("network.0.weight", "network.0.bias",
                "network.2.weight", "network.2.bias"):
        new_state[key] = old_state[key]
    new_state["network.4.weight"][:100] = old_state["network.4.weight"]
    new_state["network.4.bias"][:100] = old_state["network.4.bias"]
    new_state["network.4.weight"][100:] = 0
    new_state["network.4.bias"][100:] = -5.0
    model.load_state_dict(new_state)
else:
    model.load_state_dict(old_state)
model.eval()


def other(player):
    return "B" if player == "R" else "R"


def copy_board(board):
    return [row[:] for row in board]


def encode_state(board, player, my_flips, opponent_flips):
    opponent = other(player)
    state = []

    for row in board:
        if len(row) != BOARD_SIZE:
            raise ValueError("Herní deska nemá správnou šířku.")

        for cell in row:
            if cell == ".":
                state.append(0.0)
            elif cell == player:
                state.append(1.0)
            elif cell == opponent:
                state.append(-1.0)
            else:
                raise ValueError(f"Neznámá hodnota na desce: {cell}")

    # Stejné pořadí a normalizace jako při trénování.
    state.append(my_flips / float(MAX_FLIPS))
    state.append(opponent_flips / float(MAX_FLIPS))

    return state


def has_five(board, player):
    """Vrátí True, pokud má hráč alespoň pět kamenů v řadě."""
    directions = (
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    )

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row][col] != player:
                continue

            for dr, dc in directions:
                end_row = row + (WIN_LENGTH - 1) * dr
                end_col = col + (WIN_LENGTH - 1) * dc

                if not (
                    0 <= end_row < BOARD_SIZE
                    and 0 <= end_col < BOARD_SIZE
                ):
                    continue

                if all(
                    board[row + i * dr][col + i * dc] == player
                    for i in range(WIN_LENGTH)
                ):
                    return True

    return False


def has_five_through(board, player, row, col):
    """Rychlá kontrola pěti v řadě přes právě změněné políčko."""
    if board[row][col] != player:
        return False

    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1

        for sign in (-1, 1):
            rr = row + dr * sign
            cc = col + dc * sign

            while (
                0 <= rr < BOARD_SIZE
                and 0 <= cc < BOARD_SIZE
                and board[rr][cc] == player
            ):
                count += 1
                rr += dr * sign
                cc += dc * sign

        if count >= WIN_LENGTH:
            return True

    return False


def legal_actions(board, player, flips_left):
    """Vrátí všechny legální tahy podle pravidel arény."""
    opponent = other(player)
    actions = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row][col] == ".":
                actions.append(("place", row, col))
            elif board[row][col] == opponent and flips_left > 0:
                actions.append(("flip", row, col))

    return actions


def simulate_action(board, player, action):
    """Provede tah na kopii desky a vrátí novou desku."""
    action_type, row, col = action
    result = copy_board(board)

    if action_type == "place":
        if result[row][col] != ".":
            raise ValueError("Pokus o položení na obsazené pole.")
    elif action_type == "flip":
        if result[row][col] != other(player):
            raise ValueError("FLIP lze použít pouze na soupeřův kámen.")
    else:
        raise ValueError(f"Neznámý typ tahu: {action_type}")

    # U FLIPu se soupeřův kámen změní na náš.
    result[row][col] = player
    return result


def winning_action(board, player, flips_left):
    """Najde tah, kterým může hráč okamžitě vyhrát."""
    for action in legal_actions(board, player, flips_left):
        new_board = simulate_action(board, player, action)
        _, row, col = action

        if has_five_through(new_board, player, row, col):
            return action

    return None


def opponent_can_win_next(board, opponent, opponent_flips):
    """
    Zjistí, jestli má soupeř po našem tahu alespoň jeden okamžitý
    vítězný tah. Kontroluje položení kamene i FLIP.
    """
    return winning_action(board, opponent, opponent_flips) is not None


def neural_scores(board, player, my_flips, opponent_flips):
    state = encode_state(board, player, my_flips, opponent_flips)
    x = torch.tensor([state], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        return model(x)[0].detach().cpu().tolist()


def window_score(board, player):
    """Poziční hodnocení pro případ, kdy síť nemá použitelný výstup."""
    opponent = other(player)
    score = 0
    weights = (0, 1, 8, 60, 500, 100000)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                er = row + (WIN_LENGTH - 1) * dr
                ec = col + (WIN_LENGTH - 1) * dc
                if not (0 <= er < BOARD_SIZE and 0 <= ec < BOARD_SIZE):
                    continue
                cells = [board[row+i*dr][col+i*dc] for i in range(WIN_LENGTH)]
                own_count, enemy_count = cells.count(player), cells.count(opponent)
                if enemy_count == 0:
                    score += weights[own_count]
                if own_count == 0:
                    score -= weights[enemy_count] * 1.15
    return score


def next_move(board, my_color, my_flips, opponent_flips):
    """Arénové rozhraní: vrací ('place'/'flip', row, col)."""
    if my_color not in ("R", "B"):
        raise ValueError(f"Neznámá barva hráče: {my_color}")
    if len(board) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in board):
        raise ValueError("Herní deska nemá správný rozměr 10x10.")

    opponent = other(my_color)
    actions = legal_actions(board, my_color, my_flips)
    if not actions:
        raise ValueError("Neexistuje žádný legální tah.")

    # Okamžitou výhru nikdy nepřenecháváme neuronové síti.
    win = winning_action(board, my_color, my_flips)
    if win is not None:
        return win

    # Bez aktuální soupeřovy výhružky není nutné simulovat každý tah.
    # Náš place/flip soupeřovy kameny nepřidává, takže novou okamžitou
    # výhru soupeři nevytvoří.
    if opponent_can_win_next(board, opponent, opponent_flips):
        safe = []
        for action in actions:
            new_board = simulate_action(board, my_color, action)
            if not opponent_can_win_next(new_board, opponent, opponent_flips):
                safe.append(action)
        candidates = safe if safe else actions
    else:
        candidates = actions

    scores = neural_scores(board, my_color, my_flips, opponent_flips)
    def action_score(action):
        kind, row, col = action
        index = row * BOARD_SIZE + col + (100 if kind == "flip" else 0)
        return scores[index]

    # Pokud jsou výstupy poškozené/nerozhodné, poziční skóre poslouží jako tie-break.
    return max(
        candidates,
        key=lambda action: (
            action_score(action),
            window_score(simulate_action(board, my_color, action), my_color)
        )
    )
