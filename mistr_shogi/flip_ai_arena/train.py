import os
import glob
import json
import random
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# NASTAVENI
# ============================================================

LOGS_DIR = "logs"
MODEL_PATH = "flip_model.pth"
CANDIDATE_PATH = "flip_model_candidate.pth"

BOARD_SIZE = 10
WIN_LENGTH = 5
INPUT_SIZE = 102
OUTPUT_SIZE = 200
MAX_FLIPS = 3

# Trénování
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
EARLY_STOPPING = 15

# Self-play: počet partií AI proti AI při každém trénování.
# Pro první test můžeš dát třeba 20, později 100–300.
SELF_PLAY_GAMES = 100
SELF_PLAY_EXPLORATION = 0.15

# Turnaj kandidáta proti současnému šampionovi.
TOURNAMENT_GAMES = 200
REQUIRED_SCORE = 0.55

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# NEURONOVA SIT
# Architektura musí odpovídat example_ai.py.
# ============================================================

class FlipNet(nn.Module):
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


def save_model(model, path):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": INPUT_SIZE,
            "board_size": BOARD_SIZE,
            "max_flips": MAX_FLIPS,
            "output_size": OUTPUT_SIZE,
            "action_encoding": "place:0-99,flip:100-199"
        },
        path
    )


def load_model(path):
    model = FlipNet().to(DEVICE)
    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint.get("input_size") != INPUT_SIZE:
        raise ValueError("Model má jiné input_size.")
    if checkpoint.get("board_size") != BOARD_SIZE:
        raise ValueError("Model má jiné board_size.")

    old_state = checkpoint["model_state_dict"]
    if old_state["network.4.weight"].shape[0] == 100:
        # Zachováme naučené vrstvy a původních 100 výstupů pro pokládání.
        new_state = model.state_dict()
        for key in ("network.0.weight", "network.0.bias",
                    "network.2.weight", "network.2.bias"):
            new_state[key] = old_state[key]
        new_state["network.4.weight"][:100] = old_state["network.4.weight"]
        new_state["network.4.bias"][:100] = old_state["network.4.bias"]
        # Starý model FLIP nevybíral sítí, proto jeho baseline FLIP výstupy potlačíme.
        new_state["network.4.weight"][100:] = 0
        new_state["network.4.bias"][100:] = -5.0
        model.load_state_dict(new_state)
        print("  Starší 100výstupový model převeden; FLIP výstupy se doučí.")
    else:
        model.load_state_dict(old_state)
    model.eval()
    return model


# ============================================================
# PRAVIDLA HRY
# ============================================================

def other(player):
    return "B" if player == "R" else "R"


def copy_board(board):
    return [row[:] for row in board]


def encode_state(board, player, own_flips, enemy_flips):
    opponent = other(player)
    state = []

    for row in board:
        for cell in row:
            if cell == ".":
                state.append(0.0)
            elif cell == player:
                state.append(1.0)
            elif cell == opponent:
                state.append(-1.0)
            else:
                raise ValueError(f"Neznámá hodnota na desce: {cell}")

    state.append(own_flips / float(MAX_FLIPS))
    state.append(enemy_flips / float(MAX_FLIPS))
    return state


def has_five(board, player):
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


def legal_actions(board, player, flips_left):
    opponent = other(player)
    actions = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row][col] == ".":
                actions.append(("place", row, col))
            elif board[row][col] == opponent and flips_left > 0:
                actions.append(("flip", row, col))

    return actions


def apply_action(board, player, action):
    action_type, row, col = action
    result = copy_board(board)

    if action_type == "place":
        if result[row][col] != ".":
            raise ValueError("Položení na obsazené pole.")
        result[row][col] = player

    elif action_type == "flip":
        if result[row][col] != other(player):
            raise ValueError("FLIP musí mířit na soupeřův kámen.")
        result[row][col] = player

    else:
        raise ValueError(f"Neznámá akce: {action_type}")

    return result


def winning_action(board, player, flips_left):
    for action in legal_actions(board, player, flips_left):
        new_board = apply_action(board, player, action)
        if has_five(new_board, player):
            return action
    return None


def opponent_has_winning_move(board, opponent, opponent_flips):
    return winning_action(board, opponent, opponent_flips) is not None


# ============================================================
# JEDNODUCHE POZICNI HODNOCENI PRO FLIP
# ============================================================

def position_score(board, player):
    opponent = other(player)
    weights = (0, 1, 8, 60, 500, 100000)
    score = 0

    directions = (
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    )

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for dr, dc in directions:
                end_row = row + (WIN_LENGTH - 1) * dr
                end_col = col + (WIN_LENGTH - 1) * dc

                if not (
                    0 <= end_row < BOARD_SIZE
                    and 0 <= end_col < BOARD_SIZE
                ):
                    continue

                cells = [
                    board[row + i * dr][col + i * dc]
                    for i in range(WIN_LENGTH)
                ]

                own_count = cells.count(player)
                enemy_count = cells.count(opponent)

                if enemy_count == 0:
                    score += weights[own_count]

                if own_count == 0:
                    score -= weights[enemy_count] * 1.15

    return score


def neural_outputs(model, board, player, own_flips, enemy_flips):
    if model is None:
        return [0.0] * OUTPUT_SIZE

    state = encode_state(
        board, player, own_flips, enemy_flips
    )

    x = torch.tensor(
        [state],
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        return model(x)[0].detach().cpu().tolist()


def choose_action(
    board, player, own_flips, enemy_flips, model, rng=None, explore=False
):
    """Vybere legální tah z obou hlav neuronové sítě: place i flip."""
    opponent = other(player)
    actions = legal_actions(board, player, own_flips)
    if not actions:
        return None

    # Okamžitá výhra má vždy přednost před sítí.
    win = winning_action(board, player, own_flips)
    if win is not None:
        return win

    # Pokud soupeř už nyní nemá okamžitý vítězný tah, náš tah mu
    # novou výhru nevytvoří: place přidá náš kámen a flip soupeřův odebere.
    # Kontrolu všech pokračování proto děláme jen při existující hrozbě.
    if opponent_has_winning_move(board, opponent, enemy_flips):
        safe = []
        for action in actions:
            new_board = apply_action(board, player, action)
            if not opponent_has_winning_move(new_board, opponent, enemy_flips):
                safe.append(action)
        candidates = safe if safe else actions
    else:
        candidates = actions

    outputs = neural_outputs(model, board, player, own_flips, enemy_flips)
    def score_action(action):
        kind, row, col = action
        index = row * BOARD_SIZE + col
        if kind == "flip":
            index += 100
        score = outputs[index]
        if explore and rng is not None:
            score += rng.gauss(0, 0.30)
        return score

    # Malá průzkumná složka v self-playu, aby se model učil různé FLIPy.
    if explore and rng is not None and len(candidates) > 1 and rng.random() < SELF_PLAY_EXPLORATION:
        return rng.choice(candidates)
    return max(candidates, key=score_action)


# ============================================================
# NACITANI HERNICH LOGU
# ============================================================

def get_winner(records):
    """Zkusí zjistit vítěze z běžných polí v záznamu."""
    for record in records:
        if not isinstance(record, dict):
            continue

        values = [
            record.get("winner"),
            record.get("winning_player"),
            record.get("winner_color")
        ]

        outcome = record.get("outcome")
        if isinstance(outcome, dict):
            values.extend([
                outcome.get("winner"),
                outcome.get("player")
            ])
        elif isinstance(outcome, str):
            values.append(outcome)

        for value in values:
            if value in ("R", "B"):
                return value

    return None


def load_log_games():
    games = {}

    if not os.path.isdir(LOGS_DIR):
        print(f"Složka '{LOGS_DIR}' neexistuje. Přeskakuji logy.")
        return games

    files = []
    for root, _, filenames in os.walk(LOGS_DIR):
        for filename in filenames:
            if filename.lower().endswith(
                (".jsonl", ".json", ".log", ".txt")
            ):
                files.append(os.path.join(root, filename))

    print(f"Nalezeno log souborů: {len(files)}")

    for file_path in files:
        records_by_game = {}

        with open(file_path, "r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"  Přeskakuji chybný JSON: "
                        f"{file_path}, řádek {line_number}"
                    )
                    continue

                if not isinstance(record, dict):
                    continue

                game_id = record.get("game_id")
                if game_id is None:
                    continue

                key = (file_path, str(game_id))
                games.setdefault(
                    key,
                    {
                        "records": [],
                        "max_flips": MAX_FLIPS
                    }
                )
                games[key]["records"].append(record)

                if record.get("type") == "game_start":
                    games[key]["max_flips"] = int(
                        record.get("max_flips", MAX_FLIPS)
                    )

    result = {}

    total_samples = 0

    for key, game in games.items():
        records = game["records"]
        winner = get_winner(records)
        max_flips = max(int(game["max_flips"]), 1)
        samples = []

        for record in records:
            if record.get("type") != "move":
                continue

            action_type = record.get("action")
            if action_type not in ("place", "flip"):
                continue

            if record.get("illegal", False):
                continue

            player = record.get("player")
            if player not in ("R", "B"):
                continue

            try:
                board = record["board_before"]
                if len(board) != BOARD_SIZE:
                    continue

                state_board = []
                for row in board:
                    if len(row) != BOARD_SIZE:
                        raise ValueError("Špatný rozměr desky")

                    for cell in row:
                        if cell == ".":
                            state_board.append(0.0)
                        elif cell == player:
                            state_board.append(1.0)
                        elif cell in ("R", "B"):
                            state_board.append(-1.0)
                        else:
                            raise ValueError("Neznámá hodnota pole")

                row = int(record["row"])
                col = int(record["col"])

                if not (
                    0 <= row < BOARD_SIZE
                    and 0 <= col < BOARD_SIZE
                ):
                    continue

                target = row * BOARD_SIZE + col
                if action_type == "flip":
                    target += 100
                    if state_board[row * BOARD_SIZE + col] != -1:
                        continue
                elif state_board[target] != 0:
                    continue

                flips = record.get("flips_before", {})
                opponent = other(player)

                own_flips = (
                    float(flips.get(player, 0)) / max_flips
                )
                enemy_flips = (
                    float(flips.get(opponent, 0)) / max_flips
                )

                state = state_board + [
                    own_flips,
                    enemy_flips
                ]

                # Vítězné tahy dostanou o něco vyšší váhu.
                # Pokud log vítěze neobsahuje, použijeme neutrální váhu.
                weight = 1.0
                if winner == player:
                    weight = 1.25
                elif winner == opponent:
                    weight = 0.75

                samples.append((state, target, weight))

            except (KeyError, ValueError, TypeError, IndexError):
                continue

        if samples:
            result[key] = {
                "samples": samples,
                "source": "log"
            }
            total_samples += len(samples)

    print(
        f"Z logů načteno partií: {len(result)}, "
        f"tahů pro učení: {total_samples}"
    )
    return result


# ============================================================
# SELF-PLAY: AI HRAJE PROTI AI
# ============================================================

def generate_self_play(model, number_of_games):
    if model is None or number_of_games <= 0:
        return {}

    generated = {}

    print(f"\nGeneruji {number_of_games} self-play partií...")

    for game_number in range(number_of_games):
        board = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        flips = {"R": MAX_FLIPS, "B": MAX_FLIPS}
        move_samples = {"R": [], "B": []}

        # Jiný seed pro každou partii, aby se partie neopakovaly stejně.
        rng = random.Random(SEED + 10000 + game_number)

        winner = None

        for move_number in range(BOARD_SIZE * BOARD_SIZE + 2 * MAX_FLIPS):
            player = "R" if move_number % 2 == 0 else "B"
            opponent = other(player)

            action = choose_action(
                board,
                player,
                flips[player],
                flips[opponent],
                model,
                rng=rng,
                explore=True
            )

            if action is None:
                break

            action_type, row, col = action

            state = encode_state(
                board, player, flips[player], flips[opponent]
            )
            target = row * BOARD_SIZE + col
            if action_type == "flip":
                target += 100
                flips[player] -= 1
            move_samples[player].append((state, target, 1.35))

            board = apply_action(board, player, action)

            if has_five(board, player):
                winner = player
                break

            # I na plné desce mohou zbývat legální FLIP tahy.
            # Remízu proto určíme až tehdy, když už není žádný legální tah.

        if winner is not None:
            # Do tréninku zařadíme především tahy vítězné strany.
            # Prohrávající tahy nebudeme síti vydávat za dobrý příklad.
            winning_samples = move_samples[winner]

            if winning_samples:
                generated[("selfplay", game_number)] = {
                    "samples": winning_samples,
                    "source": "selfplay"
                }

        if (game_number + 1) % 10 == 0:
            print(
                f"  Self-play {game_number + 1}/{number_of_games}"
            )

    sample_count = sum(
        len(game["samples"]) for game in generated.values()
    )

    print(
        f"Self-play hotov: {len(generated)} vítězných partií, "
        f"{sample_count} tahů pro učení."
    )

    return generated


# ============================================================
# ROZDELENI DAT PODLE CELÝCH PARTII
# ============================================================

def split_games(games):
    game_ids = list(games.keys())
    random.shuffle(game_ids)

    count = len(game_ids)

    if count == 0:
        return [], [], []
    if count == 1:
        return game_ids, [], []
    if count == 2:
        return game_ids[:1], game_ids[1:], []
    if count == 3:
        return game_ids[:1], game_ids[1:2], game_ids[2:]

    train_count = max(1, int(count * 0.8))
    val_count = max(1, int(count * 0.1))

    if train_count + val_count >= count:
        train_count = count - 2
        val_count = 1

    return (
        game_ids[:train_count],
        game_ids[train_count:train_count + val_count],
        game_ids[train_count + val_count:]
    )


def collect_samples(games, game_ids):
    samples = []
    for game_id in game_ids:
        samples.extend(games[game_id]["samples"])
    return samples


def make_loader(samples, shuffle):
    states = np.asarray(
        [sample[0] for sample in samples],
        dtype=np.float32
    )
    targets = np.asarray(
        [sample[1] for sample in samples],
        dtype=np.int64
    )
    weights = np.asarray(
        [sample[2] for sample in samples],
        dtype=np.float32
    )

    dataset = TensorDataset(
        torch.tensor(states),
        torch.tensor(targets),
        torch.tensor(weights)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


# ============================================================
# VYHODNOCENI A TRENOVANI
# ============================================================

def mask_illegal_actions(outputs, states):
    """Maska: place je legální na prázdném, flip na soupeřově kameni s flipem."""
    cells = states[:, :100]
    place_illegal = cells != 0
    flip_illegal = (cells != -1) | (states[:, 100:101] <= 0)
    illegal = torch.cat((place_illegal, flip_illegal.expand_as(cells)), dim=1)
    return outputs.masked_fill(illegal, -1e9)


def evaluate(model, loader):
    if loader is None:
        return None, None

    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    correct = 0
    total = 0

    criterion = nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for states, targets, weights in loader:
            states = states.to(DEVICE)
            targets = targets.to(DEVICE)
            weights = weights.to(DEVICE)

            outputs = model(states)
            outputs = mask_illegal_actions(outputs, states)

            losses = criterion(outputs, targets)
            total_loss += (losses * weights).sum().item()
            total_weight += weights.sum().item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += len(targets)

    if total == 0:
        return None, None

    return total_loss / max(total_weight, 1e-8), correct / total * 100


def train_model(model, train_loader, val_loader):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )
    criterion = nn.CrossEntropyLoss(reduction="none")

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    print("\n========== TRENOVANI ==========")
    print("Zařízení:", DEVICE)
    print("Počet epoch:", EPOCHS)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_weight = 0.0

        for states, targets, weights in train_loader:
            states = states.to(DEVICE)
            targets = targets.to(DEVICE)
            weights = weights.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(states)
            outputs = mask_illegal_actions(outputs, states)

            losses = criterion(outputs, targets)
            loss = (losses * weights).sum() / weights.sum().clamp_min(1e-8)

            loss.backward()
            optimizer.step()

            total_loss += (losses.detach() * weights).sum().item()
            total_weight += weights.sum().item()

        train_loss = total_loss / max(total_weight, 1e-8)

        if val_loader is not None:
            val_loss, val_accuracy = evaluate(model, val_loader)
            score = val_loss

            print(
                f"Epoch {epoch + 1:03d}/{EPOCHS} | "
                f"Train: {train_loss:.4f} | "
                f"Val: {val_loss:.4f} | "
                f"Val přesnost: {val_accuracy:.1f}%"
            )
        else:
            score = train_loss
            print(
                f"Epoch {epoch + 1:03d}/{EPOCHS} | "
                f"Train: {train_loss:.4f}"
            )

        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING:
            print("Early stopping: validační výsledek se už nezlepšuje.")
            break

    model.load_state_dict(best_state)
    return model


# ============================================================
# TURNAJ: KANDIDAT PROTI SOUCASNEMU SAMPIONOVI
# Skutečná hra včetně FLIPů.
# ============================================================

def play_tournament_game(old_model, new_model, new_is_red, game_seed):
    board = [["."] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    flips = {"R": MAX_FLIPS, "B": MAX_FLIPS}
    rng = random.Random(game_seed)

    for move_number in range(BOARD_SIZE * BOARD_SIZE + 2 * MAX_FLIPS):
        player = "R" if move_number % 2 == 0 else "B"
        opponent = other(player)

        if player == "R":
            model = new_model if new_is_red else old_model
        else:
            model = old_model if new_is_red else new_model

        action = choose_action(
            board,
            player,
            flips[player],
            flips[opponent],
            model,
            rng=rng,
            explore=False
        )

        if action is None:
            return "draw"

        if action[0] == "flip":
            flips[player] -= 1

        board = apply_action(board, player, action)

        if has_five(board, player):
            if (player == "R") == new_is_red:
                return "new"
            return "old"

        # Na plné desce mohou hráči stále používat zbývající FLIPy.

    return "draw"


def tournament(old_model, new_model):
    results = {"new": 0, "old": 0, "draw": 0}

    print("\n========== TURNAJ OLD vs NEW (FLIP) ==========")

    for game in range(TOURNAMENT_GAMES):
        new_is_red = game % 2 == 0

        result = play_tournament_game(
            old_model,
            new_model,
            new_is_red,
            SEED + 50000 + game
        )
        results[result] += 1

        print(
            f"Partie {game + 1}/{TOURNAMENT_GAMES}: {result} | "
            f"NEW {results['new']} : OLD {results['old']} | "
            f"remízy {results['draw']}"
        )

    score = (
        results["new"] + 0.5 * results["draw"]
    ) / TOURNAMENT_GAMES

    print("\nVýsledek turnaje:")
    print("Nový model:", results["new"])
    print("Starý model:", results["old"])
    print("Remízy:", results["draw"])
    print(f"Skóre kandidáta: {score * 100:.1f}%")

    return score


# ============================================================
# HLAVNI PROGRAM
# ============================================================

def train():
    print("========================================")
    print("       FLIP AI - TRENOVANI")
    print("========================================")

    # 1. Načteme současného šampiona, pokud existuje.
    old_model = None

    if os.path.exists(MODEL_PATH):
        print("\nNačítám současný model:", MODEL_PATH)
        old_model = load_model(MODEL_PATH)
        base_model = FlipNet().to(DEVICE)
        base_model.load_state_dict(old_model.state_dict())
    else:
        print("\nZatím není žádný model. Vytvořím první.")
        base_model = FlipNet().to(DEVICE)

    # 2. Načteme partie člověk vs AI a další dostupné herní logy.
    all_games = load_log_games()

    # 3. Vygenerujeme nové partie AI proti AI.
    # První běh bez modelu začne pouze z logů.
    if old_model is not None and SELF_PLAY_GAMES > 0:
        selfplay_games = generate_self_play(
            old_model,
            SELF_PLAY_GAMES
        )
        all_games.update(selfplay_games)
    else:
        print(
            "\nSelf-play přeskočen: nejdřív potřebujeme "
            "první natrénovaný model."
        )

    total_samples = sum(
        len(game["samples"]) for game in all_games.values()
    )

    print("\n========== DATASET ==========")
    print("Partií celkem:", len(all_games))
    print("Tahů celkem:", total_samples)

    if total_samples == 0:
        print(
            "\nNemám žádná data. Dej do složky 'logs' herní logy "
            "nebo nejdřív odehraj nějaké partie."
        )
        return

    train_ids, val_ids, test_ids = split_games(all_games)

    train_samples = collect_samples(all_games, train_ids)
    val_samples = collect_samples(all_games, val_ids)
    test_samples = collect_samples(all_games, test_ids)

    print("Trénovací tahy:", len(train_samples))
    print("Validační tahy:", len(val_samples))
    print("Testovací tahy:", len(test_samples))

    if not train_samples:
        print("Není dostatek trénovacích dat.")
        return

    train_loader = make_loader(train_samples, True)
    val_loader = make_loader(val_samples, False) if val_samples else None
    test_loader = make_loader(test_samples, False) if test_samples else None

    # 4. Trénování kandidáta.
    candidate = train_model(
        base_model,
        train_loader,
        val_loader
    )

    save_model(candidate, CANDIDATE_PATH)
    print("\nKandidát uložen:", CANDIDATE_PATH)

    # 5. První model se uloží rovnou. Další musí porazit šampiona.
    if old_model is None:
        os.replace(CANDIDATE_PATH, MODEL_PATH)
        print("\nPrvní model uložen jako:", MODEL_PATH)

    else:
        score = tournament(old_model, candidate)

        if score >= REQUIRED_SCORE:
            os.replace(CANDIDATE_PATH, MODEL_PATH)
            print("\nNOVÝ MODEL VYHRÁL. Stává se šampionem!")
        else:
            os.remove(CANDIDATE_PATH)
            print(
                "\nNový model šampiona nepřekonal. "
                "Původní flip_model.pth zůstává zachován."
            )

    # 6. Testovací data jsou oddělená od trénování.
    champion = load_model(MODEL_PATH)

    if test_loader is not None:
        test_loss, test_accuracy = evaluate(champion, test_loader)
        print("\n========== TEST ==========")
        print(f"Test loss: {test_loss:.4f}")
        print(f"Test přesnost: {test_accuracy:.1f}%")

    print("\nHotovo. Aktuální model:", MODEL_PATH)


if __name__ == "__main__":
    train()
