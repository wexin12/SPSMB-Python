
import numpy as np
from pathlib import Path

NAME = "MLP-selfplay"

N = 10
WIN = 5
MAXF = 3

DIRS = [
    (1, 0),
    (0, 1),
    (1, 1),
    (1, -1)
]

# ============================================================
# 1. NAČTENÍ NEURONOVÉ SÍTĚ
# ============================================================

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.npz"

try:
    with np.load(WEIGHTS_PATH, allow_pickle=False) as data:

        required = (
            "W1", "b1",
            "W2", "b2",
            "W3", "b3"
        )

        missing = [k for k in required if k not in data.files]

        if missing:
            raise ValueError(f"V NPZ chybí váhy: {missing}")

        W1, b1, W2, b2, W3, b3 = (
            data[k].astype(np.float32)
            for k in required
        )

    expected = {
        "W1": (256, 202),
        "b1": (256,),
        "W2": (256, 256),
        "b2": (256,),
        "W3": (200, 256),
        "b3": (200,)
    }

    actual = {
        "W1": W1.shape,
        "b1": b1.shape,
        "W2": W2.shape,
        "b2": b2.shape,
        "W3": W3.shape,
        "b3": b3.shape
    }

    for key, shape in expected.items():
        if actual[key] != shape:
            raise ValueError(
                f"{key}: očekávám {shape}, "
                f"ale soubor obsahuje {actual[key]}"
            )

    for key, value in {
        "W1": W1, "b1": b1,
        "W2": W2, "b2": b2,
        "W3": W3, "b3": b3
    }.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{key} obsahuje neplatné hodnoty.")

    print(f"[{NAME}] Váhy úspěšně načteny.")

except Exception as e:
    raise RuntimeError(
        f"Nepodařilo se načíst neuronovou síť: {e}"
    ) from e


# ============================================================
# 2. POMOCNÉ FUNKCE
# ============================================================

def five_at(board, r, c, player):
    """Kontrola pěti kamenů v řadě."""

    for dr, dc in DIRS:
        count = 1

        for direction in (1, -1):
            rr = r + direction * dr
            cc = c + direction * dc

            while (
                0 <= rr < N
                and 0 <= cc < N
                and board[rr, cc] == player
            ):
                count += 1
                rr += direction * dr
                cc += direction * dc

        if count >= WIN:
            return True

    return False


def legal_mask(board, flips):
    """Vytvoří masku legálních tahů."""

    mask = np.zeros(2 * N * N, dtype=bool)

    # Umístění kamene
    mask[:N * N] = (board == 0).ravel()

    # FLIP
    if flips > 0:
        mask[N * N:] = (board == -1).ravel()

    return mask


def winning_actions(board, player, flips):
    """Najde všechny okamžité vítězné tahy."""

    result = []

    mask = np.zeros(2 * N * N, dtype=bool)

    mask[:N * N] = (board == 0).ravel()

    if flips > 0:
        mask[N * N:] = (board == -player).ravel()

    for action in np.flatnonzero(mask):

        action = int(action)

        r, c = divmod(action % (N * N), N)

        old = board[r, c]
        board[r, c] = player

        won = five_at(board, r, c, player)

        board[r, c] = old

        if won:
            result.append(action)

    return result


def apply_action(board, action, player):
    """Provede tah na kopii herní desky."""

    result = board.copy()

    r, c = divmod(action % (N * N), N)

    result[r, c] = player

    return result


# ============================================================
# 3. PŘEVOD DESKY
# ============================================================

def encode_board(board, my_color):

    if my_color not in ("R", "B"):
        raise ValueError(f"Neznámá barva hráče: {my_color}")

    if len(board) != N:
        raise ValueError("Deska musí mít 10 řádků.")

    result = np.zeros((N, N), dtype=np.int8)

    opponent = "B" if my_color == "R" else "R"

    for r in range(N):

        if len(board[r]) != N:
            raise ValueError(
                f"Řádek {r} nemá 10 políček."
            )

        for c in range(N):

            cell = board[r][c]

            if cell == my_color:
                result[r, c] = 1

            elif cell == opponent:
                result[r, c] = -1

            elif cell == ".":
                result[r, c] = 0

            else:
                raise ValueError(
                    f"Neznámá hodnota na poli ({r}, {c}): {cell}"
                )

    return result


# ============================================================
# 4. NEURONOVÁ SÍŤ
# ============================================================

def predict(board, my_flips, opponent_flips):

    x = np.concatenate([
        (board == 1).ravel(),
        (board == -1).ravel(),
        [
            my_flips / MAXF,
            opponent_flips / MAXF
        ]
    ]).astype(np.float32)

    # První vrstva
    h = np.maximum(W1 @ x + b1, 0)

    # Druhá vrstva
    h = np.maximum(W2 @ h + b2, 0)

    # Policy hlava
    logits = W3 @ h + b3

    return logits


# ============================================================
# 5. VÝBĚR NEJLEPŠÍHO TAHU
# ============================================================

def choose_best_action(actions, logits):

    if not actions:
        raise RuntimeError("Neexistuje žádný legální tah.")

    actions = np.asarray(actions, dtype=np.int64)

    scores = logits[actions]

    return int(actions[np.argmax(scores)])


def tactical_candidates(board, my_flips, opponent_flips):
    """
    Vyhodnotí bezpečnost jednotlivých tahů.

    Priorita:
    1. Vlastní okamžitá výhra.
    2. Zabránění soupeřově okamžité výhře.
    3. Minimalizace počtu soupeřových vítězných tahů.
    """

    legal = np.flatnonzero(
        legal_mask(board, my_flips)
    )

    if len(legal) == 0:
        raise RuntimeError("Na desce není žádný legální tah.")

    # Vlastní okamžitá výhra
    wins = winning_actions(board, 1, my_flips)

    if wins:
        return wins

    # Zjištění aktuálních hrozeb soupeře
    threats = winning_actions(
        board,
        -1,
        opponent_flips
    )

    if not threats:
        return legal.tolist()

    # Pokud soupeř může vyhrát, hledáme obranný tah.
    best_candidates = []
    minimum_threats = float("inf")

    for action in legal:

        action = int(action)

        # Simulace našeho tahu
        test_board = apply_action(
            board,
            action,
            1
        )

        # Kolik vítězných tahů zůstane soupeři?
        remaining = winning_actions(
            test_board,
            -1,
            opponent_flips
        )

        threat_count = len(remaining)

        if threat_count < minimum_threats:

            minimum_threats = threat_count
            best_candidates = [action]

        elif threat_count == minimum_threats:

            best_candidates.append(action)

        # Pokud jsme našli úplně bezpečný tah,
        # další kandidáty už není nutné vyhodnocovat.
        if minimum_threats == 0:
            # Zde ale musíme zachovat všechny bezpečné
            # kandidáty, proto pokračujeme.
            continue

    return best_candidates


# ============================================================
# 6. HLAVNÍ FUNKCE PRO FLIP AI ARENU
# ============================================================

def next_move(board, my_color, my_flips, opponent_flips):

    my_flips = int(my_flips)
    opponent_flips = int(opponent_flips)

    if not 0 <= my_flips <= MAXF:
        raise ValueError("Neplatný počet vlastních FLIPů.")

    if not 0 <= opponent_flips <= MAXF:
        raise ValueError("Neplatný počet soupeřových FLIPů.")

    # Převod desky:
    # já = 1
    # soupeř = -1
    # prázdné = 0

    b = encode_board(board, my_color)

    # Výpočet neuronové sítě
    logits = predict(
        b,
        my_flips,
        opponent_flips
    )

    # Taktické vyhodnocení
    candidates = tactical_candidates(
        b,
        my_flips,
        opponent_flips
    )

    # Neuronová síť vybírá nejlepší tah
    action = choose_best_action(
        candidates,
        logits
    )

    # Převod indexu na akci
    if action < N * N:

        row, col = divmod(action, N)

        return ("place", row, col)

    else:

        action -= N * N

        row, col = divmod(action, N)

        return ("flip", row, col)
