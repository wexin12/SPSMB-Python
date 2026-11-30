import random
from pathlib import Path
import numpy as np

NAME = "MLP-selfplay"
N, WIN, MAXF = 10, 5, 3
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]

try:
    _w = np.load(Path(__file__).resolve().parent / "weights_v1.npz")
    W1, b1, W2, b2, W3, b3 = (_w[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
except Exception:
    W1 = None


def five_at(b, r, c, p):
    for dr, dc in DIRS:
        n = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < N and 0 <= cc < N and b[rr, cc] == p:
                n += 1; rr += s * dr; cc += s * dc
        if n >= WIN:
            return True
    return False


def legal_mask(b, fl_me):
    m = np.zeros(2 * N * N, bool)
    m[:N * N] = (b == 0).ravel()
    if fl_me > 0:
        m[N * N:] = (b == -1).ravel()
    return m


def winning_actions(b, p, flips):
    res = []
    m = np.zeros(2 * N * N, bool)
    m[:N * N] = (b == 0).ravel()
    if flips > 0:
        m[N * N:] = (b == -p).ravel()
    for a in np.flatnonzero(m):
        r, c = divmod(int(a) % (N * N), N)
        old = b[r, c]; b[r, c] = p
        if five_at(b, r, c, p):
            res.append(int(a))
        b[r, c] = old
    return res


def next_move(board, my_color, my_flips, opponent_flips):
    # převod: já = 1, soupeř = -1
    b = np.zeros((N, N), np.int8)
    for r in range(N):
        for c in range(N):
            if board[r][c] == my_color:
                b[r, c] = 1
            elif board[r][c] != ".":
                b[r, c] = -1

    # taktika: vyhraj / zablokuj
    w = winning_actions(b, 1, my_flips)
    a = w[0] if w else None
    if a is None:
        th = [x for x in winning_actions(b, -1, opponent_flips) if x < N * N]
        if th:
            a = th[0]

    if a is None:
        m = legal_mask(b, my_flips)
        if W1 is None:
            a = int(random.choice(np.flatnonzero(m)))
        else:
            x = np.concatenate([(b == 1).ravel(), (b == -1).ravel(),
                                [my_flips / MAXF, opponent_flips / MAXF]]).astype(np.float32)
            h = np.maximum(W1 @ x + b1, 0)
            h = np.maximum(W2 @ h + b2, 0)
            logits = np.where(m, W3 @ h + b3, -1e9)
            a = int(logits.argmax())

    if a < N * N:
        return ("place", a // N, a % N)
    a -= N * N
    return ("flip", a // N, a % N)