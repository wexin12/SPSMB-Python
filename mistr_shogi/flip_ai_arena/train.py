import os, sys, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

N, WIN, MAXF = 10, 5, 3
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]
GAMMA = 0.97
CKPT = "ckpt.pt"
BENCH = "v2"          # označení měřítka síly (heuristic_v2)

# ---------------------------------------------------------------- engine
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

def legal_mask(b, p, fl):
    m = np.zeros(2 * N * N, bool)
    m[:N * N] = (b == 0).ravel()
    if fl[p] > 0:
        m[N * N:] = (b == -p).ravel()
    return m

def apply(b, p, fl, a):
    if a < N * N:
        r, c = divmod(a, N)
    else:
        r, c = divmod(a - N * N, N); fl[p] -= 1
    b[r, c] = p
    return r, c

def encode(b, p, fl):
    return np.concatenate([(b == p).ravel(), (b == -p).ravel(),
                           [fl[p] / MAXF, fl[-p] / MAXF]]).astype(np.float32)

def winning_actions(b, p, fl):
    res = []
    for a in np.flatnonzero(legal_mask(b, p, fl)):
        r, c = divmod(int(a) % (N * N), N)
        old = b[r, c]; b[r, c] = p
        if five_at(b, r, c, p):
            res.append(int(a))
        b[r, c] = old
    return res

def tactics(b, p, fl):
    """Okamžitá výhra; jinak obrana proti VŠEM soupeřovým výhrám,
    včetně výher dosažitelných soupeřovým FLIPem."""
    wins = winning_actions(b, p, fl)
    if wins:
        return int(wins[0])

    threats = winning_actions(b, -p, fl)
    if not threats:
        return None

    # Simuluj každý náš legální tah. Vyber ten, po kterém soupeři
    # zůstane nejméně okamžitých výher. Tím se řeší i counter-FLIP.
    legal = np.flatnonzero(legal_mask(b, p, fl))
    best_action, best_count = None, float("inf")

    for a in legal:
        a = int(a)
        b2 = b.copy()
        fl2 = fl.copy()
        r, c = apply(b2, p, fl2, a)

        if five_at(b2, r, c, p):
            return a

        remaining = winning_actions(b2, -p, fl2)
        count = len(remaining)

        if count < best_count:
            best_count = count
            best_action = a
            if count == 0:
                # Nezastavujeme hned: může existovat stejně bezpečný
                # tah, ale první bezpečný je už dostatečný pro obranu.
                break

    return best_action

# ---------------------------------------------------------------- soupeři
def run(b, r, c, p, dr, dc):
    n = 0
    for s in (1, -1):
        rr, cc = r + s * dr, c + s * dc
        while 0 <= rr < N and 0 <= cc < N and b[rr, cc] == p:
            n += 1; rr += s * dr; cc += s * dc
    return n

def heuristic_agent(b, p, fl):
    t = tactics(b, p, fl)
    if t is not None:
        return t
    legal = np.flatnonzero(legal_mask(b, p, fl))
    if len(legal) == 0:
        return None
    if not np.any(b == 0):
        return int(legal[0])
    best, bs = None, -1e9
    for r, c in zip(*np.where(b == 0)):
        s = random.random() * 2 - 0.02 * (abs(r - 4.5) + abs(c - 4.5))
        for dr, dc in DIRS:
            s += 5 ** run(b, r, c, p, dr, dc) + 4 ** run(b, r, c, -p, dr, dc)
        if s > bs:
            bs, best = s, int(r) * N + int(c)
    return best

def line_val(b, r, c, p):
    """Hodnota položení kamene p na (r,c) podle vzorů ve všech 4 směrech."""
    tot = 0
    for dr, dc in DIRS:
        n, e = 1, 0
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < N and 0 <= cc < N and b[rr, cc] == p:
                n += 1; rr += s * dr; cc += s * dc
            if 0 <= rr < N and 0 <= cc < N and b[rr, cc] == 0:
                e += 1
        if n >= 5:   tot += 1_000_000
        elif n == 4: tot += 50_000 if e == 2 else (5_000 if e == 1 else 0)
        elif n == 3: tot += 3_000 if e == 2 else (300 if e == 1 else 0)
        elif n == 2: tot += 200 if e == 2 else (20 if e == 1 else 0)
        else:        tot += 1
    return tot

def heuristic_v2(b, p, fl):
    t = tactics(b, p, fl)
    if t is not None:
        return int(t)

    legal = np.flatnonzero(legal_mask(b, p, fl))
    if len(legal) == 0:
        return None

    best_a, best_v = None, -1e30

    for a in legal:
        a = int(a)
        b2 = b.copy()
        fl2 = fl.copy()
        r, c = apply(b2, p, fl2, a)

        if five_at(b2, r, c, p):
            return a

        # Skutečná simulace umístění NEBO převrácení kamene.
        own = line_val(b2, r, c, p)
        enemy = line_val(b2, r, c, -p)

        danger = len(winning_actions(b2, -p, fl2))
        resource_cost = 0.0 if a < N * N else 180.0
        center = 0.02 * (abs(r - 4.5) + abs(c - 4.5))

        value = own - 1.10 * enemy - 30000.0 * danger
        value -= resource_cost + center
        value += random.random() * 0.01

        if value > best_v:
            best_v, best_a = value, a

    return int(best_a) if best_a is not None else int(legal[0])

def random_agent(b, p, fl):
    return int(random.choice(np.flatnonzero(legal_mask(b, p, fl))))

# ---------------------------------------------------------------- síť
class Net(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.fc1 = nn.Linear(2 * N * N + 2, h)
        self.fc2 = nn.Linear(h, h)
        self.pi = nn.Linear(h, 2 * N * N)
        self.v = nn.Linear(h, 1)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.pi(h), torch.tanh(self.v(h))[:, 0]

def net_act(model, b, p, fl, greedy=False, use_tactics=False, temp=1.0,
            use_search=False, search_depth=3, search_top_k=6):
    if use_tactics:
        t = tactics(b, p, fl)
        if t is not None:
            return t

    if use_search:
        action = search_best_action(
            model, b, p, fl,
            depth=search_depth,
            top_k=search_top_k
        )
        if action is not None:
            return int(action)

    x = torch.from_numpy(encode(b, p, fl))[None]
    m = torch.from_numpy(legal_mask(b, p, fl))
    with torch.no_grad():
        logits, _ = model(x)
    logits = logits[0].masked_fill(~m, -1e9)
    if greedy:
        return int(logits.argmax())
    return int(torch.multinomial(F.softmax(logits / temp, 0), 1))

def network_value(model, b, p, fl):
    """Odhad hodnoty pozice z pohledu hráče p."""
    x = torch.from_numpy(encode(b, p, fl))[None]
    with torch.no_grad():
        _, value = model(x)
    return float(value.item())


def candidate_actions(model, b, p, fl, top_k=6):
    """Vybere omezenou množinu tahů podle policy sítě a heuristiky."""
    legal = np.flatnonzero(legal_mask(b, p, fl))
    if len(legal) == 0:
        return []

    # Na prázdné desce začínáme poblíž středu.
    if not np.any(b):
        return [a for a in (44, 45, 54, 55) if legal_mask(b, p, fl)[a]]

    own_wins = winning_actions(b, p, fl)
    enemy_wins = winning_actions(b, -p, fl)

    forced = set(int(a) for a in own_wins)
    # Přímé bloky soupeřových výher umístěním kamene.
    # Do našeho seznamu patří jen naše legální obranné tahy.
    # Soupeřovy FLIP indexy nelze převzít jako naše akce.
    forced.update(int(a) for a in enemy_wins if a < N * N)

    # Pokud soupeř hrozí okamžitou výhrou (i přes FLIP), přidej
    # naše tahy, které jeho hrozby nejvíce omezí.
    if enemy_wins:
        defensive = []
        best_threats = float("inf")
        for a in legal:
            a = int(a)
            b2, fl2 = b.copy(), fl.copy()
            rr, cc = apply(b2, p, fl2, a)
            if five_at(b2, rr, cc, p):
                defensive = [a]
                best_threats = -1
                break
            count = len(winning_actions(b2, -p, fl2))
            if count < best_threats:
                best_threats, defensive = count, [a]
            elif count == best_threats:
                defensive.append(a)
        forced.update(defensive)

    # Umístění kamene omezíme na okolí již obsazených polí.
    # FLIP tahy zůstávají kandidáty, protože mohou být takticky zásadní.
    occupied = np.argwhere(b != 0)
    near = np.zeros((N, N), dtype=bool)

    for r, c in occupied:
        r0, r1 = max(0, int(r) - 2), min(N, int(r) + 3)
        c0, c1 = max(0, int(c) - 2), min(N, int(c) + 3)
        near[r0:r1, c0:c1] = True

    candidates = []
    for a in legal:
        a = int(a)
        if a >= N * N:
            candidates.append(a)
        else:
            r, c = divmod(a, N)
            if near[r, c]:
                candidates.append(a)

    # Pojistka: pokud je oblast okolí prázdná, dovolíme všechny legální tahy.
    if not candidates:
        candidates = [int(a) for a in legal]

    x = torch.from_numpy(encode(b, p, fl))[None]
    with torch.no_grad():
        logits, _ = model(x)
    logits = logits[0].detach().cpu().numpy()

    policy_best = sorted(
        candidates, key=lambda a: float(logits[a]), reverse=True
    )[:top_k]

    def heuristic_score(a):
        b2 = b.copy()
        fl2 = fl.copy()
        r, c = apply(b2, p, fl2, int(a))
        if five_at(b2, r, c, p):
            return 1e12
        own = line_val(b2, r, c, p)
        enemy = line_val(b2, r, c, -p)
        danger = len(winning_actions(b2, -p, fl2))
        flip_cost = 180.0 if a >= N * N else 0.0
        return own - 1.1 * enemy - 30000.0 * danger - flip_cost

    heuristic_best = sorted(
        candidates, key=heuristic_score, reverse=True
    )[:top_k]

    # Zachováme všechny okamžité výhry a přímé obrany.
    result = list(dict.fromkeys(
        sorted(forced) + policy_best + heuristic_best
    ))
    return result


def negamax(model, b, p, fl, depth, alpha, beta, top_k=6):
    """Negamax s Alpha-Beta pruningem; hodnota je vždy z pohledu p."""
    own_wins = winning_actions(b, p, fl)
    if own_wins:
        return 1.0, int(own_wins[0])

    if depth <= 0:
        return network_value(model, b, p, fl), None

    actions = candidate_actions(model, b, p, fl, top_k=top_k)
    if not actions:
        return 0.0, None

    best_score = -float("inf")
    best_action = None

    for a in actions:
        b2 = b.copy()
        fl2 = fl.copy()
        r, c = apply(b2, p, fl2, int(a))

        if five_at(b2, r, c, p):
            score = 1.0
        else:
            child_score, _ = negamax(
                model, b2, -p, fl2,
                depth - 1, -beta, -alpha, top_k
            )
            score = -child_score

        if score > best_score:
            best_score = score
            best_action = int(a)

        alpha = max(alpha, score)
        if alpha >= beta:
            break

    return best_score, best_action


def search_best_action(model, b, p, fl, depth=3, top_k=6):
    """Vrátí nejlepší tah podle neuronové sítě a minimax vyhledávání."""
    _, action = negamax(
        model, b, p, fl,
        depth, -float("inf"), float("inf"), top_k
    )
    return action


def net_opponent(sd, tactic_prob=0.7):
    m = Net(); m.load_state_dict(sd); m.eval()
    return lambda b, p, fl: net_act(m, b, p, fl, use_tactics=random.random() < tactic_prob)

# ---------------------------------------------------------------- partie
def play_game(learner, opp, lp):
    b = np.zeros((N, N), np.int8); fl = {1: MAXF, -1: MAXF}; p = 1
    rec = []
    while True:
        if p == lp:
            t = tactics(b, p, fl)
            if t is not None:
                a = t                      # jistý tah, neučíme se z něj
            else:
                m = legal_mask(b, p, fl); x = encode(b, p, fl)
                a = net_act(
                    learner, b, p, fl,
                    use_tactics=True,
                    use_search=True,
                    search_depth=2,
                    search_top_k=5
                )
                rec.append((x, m, a))
        else:
            a = opp(b, p, fl)
        r, c = apply(b, p, fl, a)
        if five_at(b, r, c, p):
            return rec, (1 if p == lp else -1)
        p = -p
        if not legal_mask(b, p, fl).any():
            return rec, 0

def duel(fa, fb, games):
    """Vrací (výhry A, remízy, výhry B). A střídá barvy."""
    w = d = l = 0
    for g in range(games):
        a_col = 1 if g % 2 == 0 else -1
        b = np.zeros((N, N), np.int8); fl = {1: MAXF, -1: MAXF}; p = 1
        while True:
            a = (fa if p == a_col else fb)(b, p, fl)
            r, c = apply(b, p, fl, a)
            if five_at(b, r, c, p):
                if p == a_col: w += 1
                else: l += 1
                break
            p = -p
            if not legal_mask(b, p, fl).any():
                d += 1; break
    return w, d, l

# ---------------------------------------------------------------- symetrie desky
def _perms():
    idx = np.arange(N * N).reshape(N, N); out = []
    for k in range(4):
        for f in (False, True):
            t = np.rot90(idx, k); t = t[:, ::-1] if f else t
            out.append(t.ravel().copy())
    return out
PERMS = _perms()
INVS = [np.argsort(p) for p in PERMS]

def augment(X, M, A):
    """Otočení a zrcadlení desky: 8 ekvivalentních pozic z každé."""
    Xs, Ms, As = [], [], []
    for p, inv in zip(PERMS, INVS):
        Xn = X.copy()
        Xn[:, :100] = X[:, :100][:, p]
        Xn[:, 100:200] = X[:, 100:200][:, p]
        Mn = M.copy()
        Mn[:, :100] = M[:, :100][:, p]
        Mn[:, 100:] = M[:, 100:][:, p]
        An = np.where(A < 100, inv[A % 100], 100 + inv[A % 100])
        Xs.append(Xn); Ms.append(Mn); As.append(An)
    return np.concatenate(Xs), np.concatenate(Ms), np.concatenate(As)

# ---------------------------------------------------------------- ukládání
def export(model, path):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(path, W1=sd["fc1.weight"], b1=sd["fc1.bias"],
             W2=sd["fc2.weight"], b2=sd["fc2.bias"],
             W3=sd["pi.weight"], b3=sd["pi.bias"],
             W4=sd["v.weight"], b4=sd["v.bias"])


def save_pth(model, path):
    """Uloží přenositelné váhy pro PyTorch i Arena adapter."""
    payload = {
        "format": "flip_ai_mlp_v2",
        "board_size": N,
        "win_length": WIN,
        "max_flips": MAXF,
        "model_config": {"hidden": 256, "input": 202, "policy": 200},
        "model_state_dict": {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        },
    }
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_npz_into(model, path):
    d = np.load(path)
    sd = model.state_dict()
    sd["fc1.weight"] = torch.from_numpy(d["W1"]); sd["fc1.bias"] = torch.from_numpy(d["b1"])
    sd["fc2.weight"] = torch.from_numpy(d["W2"]); sd["fc2.bias"] = torch.from_numpy(d["b2"])
    sd["pi.weight"] = torch.from_numpy(d["W3"]); sd["pi.bias"] = torch.from_numpy(d["b3"])
    if "W4" in d.files:                       # value hlava (starší exporty ji nemají)
        sd["v.weight"] = torch.from_numpy(d["W4"]); sd["v.bias"] = torch.from_numpy(d["b4"])
    model.load_state_dict(sd)

def save_ckpt(model, opt, pool, it, best, best_sd):
    tmp = CKPT + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), pool=pool,
                    it=it, best=best, best_sd=best_sd, bench=BENCH), tmp)
    os.replace(tmp, CKPT)                     # atomicky – soubor se nepoškodí ani při Ctrl+C

def evaluate(model, games, use_search=True, search_depth=3, search_top_k=6):
    model.eval()
    me = lambda b, p, fl: net_act(
        model, b, p, fl,
        greedy=True,
        use_tactics=True,
        use_search=use_search,
        search_depth=search_depth,
        search_top_k=search_top_k
    )
    return duel(me, heuristic_v2, games)

def pretrain(model, games=1500, epochs=10, lr=1e-3, bs=256):
    print("Předtrénování z heuristiky...", flush=True)
    X, Y, M = [], [], []
    for g in range(games):
        b = np.zeros((N, N), np.int8); fl = {1: MAXF, -1: MAXF}; p = 1
        while True:
            label = heuristic_agent(b, p, fl)
            X.append(encode(b, p, fl)); M.append(legal_mask(b, p, fl)); Y.append(label)
            a = random_agent(b, p, fl) if random.random() < 0.15 else label
            r, c = apply(b, p, fl, a)
            if five_at(b, r, c, p):
                break
            p = -p
            if not legal_mask(b, p, fl).any():
                break
    X = torch.from_numpy(np.array(X)); M = torch.from_numpy(np.array(M))
    Y = torch.tensor(Y)
    o = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            logits, _ = model(X[idx])
            loss = F.cross_entropy(logits.masked_fill(~M[idx], -1e9), Y[idx])
            o.zero_grad(); loss.backward(); o.step(); tot += loss.item() * len(idx)
        print(f"  epocha {ep+1}/{epochs} loss {tot/len(X):.3f}", flush=True)
    model.eval()

def clone_sd(model):
    return {k: t.clone() for k, t in model.state_dict().items()}

# ---------------------------------------------------------------- trénink
def train(iters=5_000, games_per_iter=24, eval_every=25, lr=1e-4,
          eval_games=40, fresh=False, from_npz=None):
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pool, best, best_sd, it0 = [], -1.0, None, 0

    if from_npz:                              # start z dříve exportovaných vah
        load_npz_into(model, from_npz)
        pool = [clone_sd(model)]
        w, d, l = evaluate(model, 100)
        best = w / 100
        best_sd = clone_sd(model)
        print(f"Načteno z {from_npz}: vs heuristic_v2 W{w} D{d} L{l} (best={best:.2f})")
    elif os.path.exists(CKPT) and not fresh:  # navázání
        ck = torch.load(CKPT)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = lr                      # použij aktuální learning rate
        pool, it0, best, best_sd = ck["pool"], ck["it"], ck["best"], ck["best_sd"]
        print(f"Navazuji od iterace {it0}, nejlepší dosavadní winrate {best:.2f}")
        if ck.get("bench") != BENCH:          # checkpoint byl měřen proti jinému soupeři
            w, d, l = evaluate(model, 100)
            best = w / 100
            best_sd = clone_sd(model)
            print(f"Nové měřítko (heuristic_v2): W{w} D{d} L{l} -> best={best:.2f}")
    else:
        print("Začínám od nuly.")
        pretrain(model)
        best_sd = clone_sd(model)
        save_pth(model, "best.pth")

    t0 = time.time()
    it = it0
    try:
        while it < it0 + iters:
            it += 1
            xs, ms, acts, rets, outs = [], [], [], [], []
            for _ in range(games_per_iter):
                r = random.random()
                if r < 0.30 or not pool:
                    opp = heuristic_v2
                elif r < 0.40:
                    opp = heuristic_agent
                elif r < 0.45:
                    opp = random_agent
                else:
                    opp = net_opponent(random.choice(pool + [model.state_dict()]))
                lp = random.choice([1, -1])
                model.eval()
                rec, out = play_game(model, opp, lp)
                outs.append(out)
                n = len(rec)
                for i, (x, m, a) in enumerate(rec):
                    xs.append(x); ms.append(m); acts.append(a)
                    rets.append(out * GAMMA ** (n - 1 - i))

            if not xs:
                continue

            model.train()
            X0 = np.array(xs); M0 = np.array(ms); A0 = np.array(acts)
            X1, M1, A1 = augment(X0, M0, A0)
            X = torch.from_numpy(X1); M = torch.from_numpy(M1)
            A = torch.from_numpy(A1).long()
            G = torch.tensor(np.tile(rets, 8), dtype=torch.float32)

            logits, v = model(X)
            logp = F.log_softmax(logits.masked_fill(~M, -1e9), 1)
            lpa = logp.gather(1, A[:, None])[:, 0]
            adv = G - v.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            ent = -(logp.exp() * logp).sum(1).mean()
            loss = -(lpa * adv).mean() + 0.5 * F.mse_loss(v, G) - 0.01 * ent
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # pool: přidej jen verzi, která poráží poslední verzi v poolu
            if it % 20 == 0:
                cand = clone_sd(model)
                if not pool:
                    pool.append(cand)
                else:
                    mc = Net(); mc.load_state_dict(cand); mc.eval()
                    last = net_opponent(pool[-1], tactic_prob=1.0)
                    me = lambda b, p, fl: net_act(mc, b, p, fl, greedy=True, use_tactics=True)
                    w, d, l = duel(me, last, 20)
                    if w >= 11:
                        pool.append(cand)
                        pool = pool[-15:]

            if it % eval_every == 0:
                w, d, l = evaluate(model, eval_games)
                wr = w / eval_games
                msg = ""
                if wr > best:                 # kandidát: potvrď dalšími partiemi
                    w2, d2, l2 = evaluate(model, eval_games)
                    wr = (w + w2) / (2 * eval_games)
                    if wr > best:
                        best = wr
                        best_sd = clone_sd(model)
                        pool.append(clone_sd(model))
                        pool = pool[-30:]
                        save_pth(model, "best.pth")
                        torch.save(best_sd, "model_state.pt")
                        msg = f" ** NOVÝ NEJLEPŠÍ {best:.2f} -> best.pth"
                save_pth(model, "latest.pth")
                export(model, "weights_latest.npz")  # kompatibilní záloha
                save_ckpt(model, opt, pool, it, best, best_sd)
                print(f"it {it:6d} | train winrate {np.mean(np.array(outs) == 1):.2f} "
                      f"| vs heuristic_v2 W{w} D{d} L{l} | best {best:.2f} "
                      f"| pool {len(pool)} | {time.time()-t0:.0f}s{msg}", flush=True)
    except KeyboardInterrupt:
        print("\nPřerušeno, ukládám stav...")
    finally:
        save_ckpt(model, opt, pool, it, best, best_sd)
        save_pth(model, "latest.pth")
        if best_sd is not None:
            best_model = Net()
            best_model.load_state_dict(best_sd)
            save_pth(best_model, "best.pth")
        export(model, "weights_latest.npz")  # kompatibilní záloha
        print(f"Uloženo (iterace {it}, best {best:.2f}). Příště pokračuj stejným příkazem.")

if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    from_npz = sys.argv[sys.argv.index("--from-npz") + 1] if "--from-npz" in sys.argv else None
    train(fresh=fresh, from_npz=from_npz)