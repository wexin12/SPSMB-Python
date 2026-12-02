import random

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

BOARD_SIZE = 10
WIN_LENGTH = 5
MODEL_FILE = "model.pth"


# ---------------- NEURONOVA SIT ----------------

if nn is not None:
    class FlipNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(102, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 100)
            )

        def forward(self, x):
            return self.net(x)
else:
    FlipNet = None


def load_model():
    if torch is None:
        return None

    try:
        model = FlipNet()
        model.load_state_dict(
            torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
        )
        model.eval()
        return model
    except Exception:
        return None


MODEL = load_model()


# ---------------- BARVY ----------------

def get_opponent(color):
    return "B" if color == "R" else "R"


# ---------------- LEGALNI TAHY ----------------

def get_legal_moves(board, color, flips):
    opponent = get_opponent(color)
    moves = []

    for r in range(10):
        for c in range(10):
            if board[r][c] == ".":
                moves.append(("place", r, c))

            elif board[r][c] == opponent and flips > 0:
                moves.append(("flip", r, c))

    return moves


def simulate_move(board, move, color):
    action, r, c = move
    new_board = [row[:] for row in board]

    if action == "place":
        if new_board[r][c] != ".":
            return None
        new_board[r][c] = color

    elif action == "flip":
        if new_board[r][c] != get_opponent(color):
            return None
        new_board[r][c] = color

    else:
        return None

    return new_board


# ---------------- VYHRA ----------------

def has_five(board, color):
    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1)
    ]

    for r in range(10):
        for c in range(10):
            if board[r][c] != color:
                continue

            for dr, dc in directions:
                count = 1

                for i in range(1, 5):
                    nr = r + dr * i
                    nc = c + dc * i

                    if (
                        0 <= nr < 10
                        and 0 <= nc < 10
                        and board[nr][nc] == color
                    ):
                        count += 1
                    else:
                        break

                if count >= 5:
                    return True

    return False


# ---------------- HODNOCENI DESKY ----------------

def evaluate_board(board, color):
    opponent = get_opponent(color)
    score = 0

    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1)
    ]

    # Hodnoceni vsech petic
    for r in range(10):
        for c in range(10):
            for dr, dc in directions:
                end_r = r + 4 * dr
                end_c = c + 4 * dc

                if not (0 <= end_r < 10 and 0 <= end_c < 10):
                    continue

                window = [
                    board[r + i * dr][c + i * dc]
                    for i in range(5)
                ]

                mine = window.count(color)
                theirs = window.count(opponent)
                empty = window.count(".")

                if mine and theirs:
                    continue

                if mine == 5:
                    score += 100000
                elif mine == 4 and empty == 1:
                    score += 5000
                elif mine == 3 and empty == 2:
                    score += 500
                elif mine == 2 and empty == 3:
                    score += 50
                elif mine == 1:
                    score += 5

                if theirs == 5:
                    score -= 100000
                elif theirs == 4 and empty == 1:
                    score -= 6000
                elif theirs == 3 and empty == 2:
                    score -= 600
                elif theirs == 2 and empty == 3:
                    score -= 60
                elif theirs == 1:
                    score -= 5

    # Preference stredu desky
    for r in range(10):
        for c in range(10):
            distance = abs(r - 4.5) + abs(c - 4.5)

            if board[r][c] == color:
                score += int(10 - distance)

            elif board[r][c] == opponent:
                score -= int(10 - distance)

    return score


# ---------------- OKAMZITE HROZBY ----------------

def get_winning_moves(board, color, flips):
    moves = get_legal_moves(board, color, flips)
    wins = []

    for move in moves:
        test = simulate_move(board, move, color)

        if test is not None and has_five(test, color):
            wins.append(move)

    return wins


# ---------------- VSTUP PRO NEURONOVOU SIT ----------------

def encode_board(board, color, my_flips, opponent_flips):
    opponent = get_opponent(color)
    values = []

    for r in range(10):
        for c in range(10):
            if board[r][c] == color:
                values.append(1.0)
            elif board[r][c] == opponent:
                values.append(-1.0)
            else:
                values.append(0.0)

    values.append(my_flips / 3.0)
    values.append(opponent_flips / 3.0)

    return torch.tensor(values, dtype=torch.float32)


# ---------------- HLAVNI TAH ----------------

def next_move(board, my_color, my_flips, opponent_flips):
    opponent = get_opponent(my_color)

    legal = get_legal_moves(board, my_color, my_flips)

    if not legal:
        return None

    # 1. Pokud muzeme okamzite vyhrat, udelame to
    for move in legal:
        test = simulate_move(board, move, my_color)

        if test is not None and has_five(test, my_color):
            return move

    # 2. Zjistime, zda souper ma okamzitou vyhru
    threats_before = get_winning_moves(
        board,
        opponent,
        opponent_flips
    )

    # 3. Rozdelime tahy na pokladani a flipy
    placements = [m for m in legal if m[0] == "place"]
    flips = [m for m in legal if m[0] == "flip"]

    # 4. Dokud nejsou takticky nutne flipy,
    #    preferujeme vlastni prazdna policka
    candidates = placements[:]

    # Flipy povolime jako kandidaty v taktickych situacich
    if threats_before:
        candidates += flips

    # Pokud uz neni kam pokladat, povolime flipy
    if not candidates:
        candidates = legal[:]

    # 5. Skore tahu
    best_score = float("-inf")
    best_moves = []

    model_scores = None

    # Model pouzijeme jen jako pomoc pri vyberu policka
    if MODEL is not None and torch is not None:
        try:
            x = encode_board(
                board,
                my_color,
                my_flips,
                opponent_flips
            )

            with torch.no_grad():
                model_scores = MODEL(x.unsqueeze(0))[0]

        except Exception:
            model_scores = None

    for move in candidates:
        test = simulate_move(board, move, my_color)

        if test is None:
            continue

        score = evaluate_board(test, my_color)

        # 6. Flip ma velkou penalizaci,
        #    aby ho AI nepouzivalo zbytecne
        if move[0] == "flip":
            score -= 2500

        # 7. Pokud souper hrozil vyhrou,
        #    oceníme tah, ktery hrozbu odstrani
        if threats_before:
            threats_after = get_winning_moves(
                test,
                opponent,
                opponent_flips
            )

            if len(threats_after) < len(threats_before):
                score += 50000

            if not threats_after:
                score += 100000
            else:
                score -= len(threats_after) * 20000

        # 8. Neuronova sit pomaha vybrat policko,
        #    ale neprebije strategickou preferenci pokladani
        if model_scores is not None and move[0] == "place":
            index = move[1] * 10 + move[2]
            score += float(model_scores[index].item()) * 2

        # Nahodna drobna odchylka, aby nebyla hra vzdy stejna
        score += random.uniform(0, 0.1)

        if score > best_score:
            best_score = score
            best_moves = [move]

        elif score == best_score:
            best_moves.append(move)

    if best_moves:
        return random.choice(best_moves)

    return random.choice(legal)