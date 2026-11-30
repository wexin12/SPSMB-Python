import sys
import csv
import html
import json
import math
import time
import importlib.util
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QVariantAnimation, QEasingCurve, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QGridLayout, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox,
    QGroupBox, QRadioButton, QButtonGroup, QTextEdit, QSlider,
    QSpinBox, QCheckBox
)

SIZE = 10
WIN_LENGTH = 5
MAX_FLIPS = 3
EMPTY = "."
RED = "R"
BLUE = "B"

COLORS = {
    RED: dict(bg="#fee2e2", fg="#dc2626", border="#ef4444"),
    BLUE: dict(bg="#dbeafe", fg="#2563eb", border="#3b82f6"),
}
EMPTY_BG = "#e9edf2"
EMPTY_BORDER = "#9aa4b2"
LAST_BORDER = "#f59e0b"   # zvýraznění posledního tahu
WIN_BORDER = "#16a34a"    # zvýraznění vítězné pětice


# ----------------------------------------------------------------- pomocné funkce
def other(color):
    return BLUE if color == RED else RED


def find_five(board, color):
    """Vrátí seznam 5 políček vítězné řady, nebo None."""
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] != color:
                continue
            for dr, dc in directions:
                end_r = r + (WIN_LENGTH - 1) * dr
                end_c = c + (WIN_LENGTH - 1) * dc
                if not (0 <= end_r < SIZE and 0 <= end_c < SIZE):
                    continue
                if all(board[r + i * dr][c + i * dc] == color
                       for i in range(WIN_LENGTH)):
                    return [(r + i * dr, c + i * dc) for i in range(WIN_LENGTH)]
    return None


def has_five(board, color):
    return find_five(board, color) is not None


def board_to_rows(board):
    return ["".join(row) for row in board]


def mix(c1, c2, t):
    a, b = QColor(c1), QColor(c2)
    t = max(0.0, min(1.0, float(t)))
    return QColor(
        int(a.red() + (b.red() - a.red()) * t),
        int(a.green() + (b.green() - a.green()) * t),
        int(a.blue() + (b.blue() - a.blue()) * t),
    ).name()


# ----------------------------------------------------------------- hlavní okno
class FlipWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FLIP AI Arena")
        self.resize(1200, 820)

        # --- stav aplikace
        self.slots = {
            1: dict(module=None, path=None, name=None),
            2: dict(module=None, path=None, name=None),
        }
        self.mode = "hva"                 # "hva" = člověk vs AI, "ava" = AI vs AI
        self.human_color = RED
        self.controller = {RED: "human", BLUE: 1}   # barva -> "human" / slot 1 / slot 2
        self.current_player = RED
        self.board = []
        self.flips = {RED: MAX_FLIPS, BLUE: MAX_FLIPS}
        self.game_over = False
        self.flip_mode = False
        self.last_move = None
        self.win_cells = set()
        self.result_text = ""
        self.move_no = 0

        # animace
        self.anims = {}
        self.win_anim = None

        # řízení simulace
        self.running = False
        self.turn_serial = 0              # zneplatní zpožděné časovače
        self.series_total = 0
        self.series_done = 0
        self.score = {1: 0, 2: 0, "draw": 0}

        # logování
        self.session_dir = None
        self.game_counter = 0
        self.game_id = 0
        self.game_records = []
        self.game_start_record = None
        self.game_t0 = time.time()

        self._build_ui()
        self.new_game(manual=True)

    # ------------------------------------------------------------- UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        board_panel = QWidget()
        board_layout = QVBoxLayout(board_panel)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 17px; font-weight: 600;")
        board_layout.addWidget(self.status_label)

        self.grid = QGridLayout()
        self.grid.setSpacing(3)
        self.cells = []
        for r in range(SIZE):
            row = []
            for c in range(SIZE):
                btn = QPushButton("")
                btn.setFixedSize(48, 48)
                btn.clicked.connect(
                    lambda checked=False, rr=r, cc=c: self.cell_clicked(rr, cc))
                self.grid.addWidget(btn, r, c)
                row.append(btn)
            self.cells.append(row)
        board_layout.addLayout(self.grid)
        board_layout.addStretch(1)
        root.addWidget(board_panel)

        side = QVBoxLayout()
        root.addLayout(side)

        # --- Hra
        game_box = QGroupBox("Hra")
        game_layout = QVBoxLayout(game_box)
        self.hva_radio = QRadioButton("Člověk vs AI")
        self.ava_radio = QRadioButton("AI vs AI (simulace)")
        self.hva_radio.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.hva_radio)
        self.mode_group.addButton(self.ava_radio)
        game_layout.addWidget(self.hva_radio)
        game_layout.addWidget(self.ava_radio)

        self.new_game_btn = QPushButton("Nová hra")
        game_layout.addWidget(self.new_game_btn)
        self.flip_btn = QPushButton("Použít FLIP")
        game_layout.addWidget(self.flip_btn)
        self.red_flips_label = QLabel()
        self.blue_flips_label = QLabel()
        game_layout.addWidget(self.red_flips_label)
        game_layout.addWidget(self.blue_flips_label)
        side.addWidget(game_box)

        # --- Barva člověka
        self.color_box = QGroupBox("Barva člověka")
        color_layout = QHBoxLayout(self.color_box)
        self.color_group = QButtonGroup(self)
        self.red_radio = QRadioButton("Červená")
        self.blue_radio = QRadioButton("Modrá")
        self.red_radio.setChecked(True)
        self.color_group.addButton(self.red_radio)
        self.color_group.addButton(self.blue_radio)
        color_layout.addWidget(self.red_radio)
        color_layout.addWidget(self.blue_radio)
        side.addWidget(self.color_box)

        # --- AI moduly
        ai_box = QGroupBox("AI moduly")
        ai_layout = QVBoxLayout(ai_box)
        self.ai_labels = {}
        self.ai_btns = {}
        for slot in (1, 2):
            lbl = QLabel()
            lbl.setWordWrap(True)
            btn = QPushButton(f"Nahrát AI {slot}…")
            btn.clicked.connect(lambda checked=False, s=slot: self.load_ai(s))
            ai_layout.addWidget(lbl)
            ai_layout.addWidget(btn)
            self.ai_labels[slot] = lbl
            self.ai_btns[slot] = btn
        side.addWidget(ai_box)

        # --- Simulace
        self.sim_box = QGroupBox("Simulace AI vs AI")
        sim_layout = QVBoxLayout(self.sim_box)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("▶ Start")
        self.step_btn = QPushButton("⏭ Krok")
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.step_btn)
        sim_layout.addLayout(btn_row)

        self.speed_label = QLabel()
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(100, 2000)
        self.speed_slider.setValue(700)
        self.speed_slider.setSingleStep(50)
        sim_layout.addWidget(self.speed_label)
        sim_layout.addWidget(self.speed_slider)

        count_row = QHBoxLayout()
        count_row.addWidget(QLabel("Počet partií:"))
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 1000)
        self.count_spin.setValue(1)
        count_row.addWidget(self.count_spin)
        sim_layout.addLayout(count_row)

        self.swap_check = QCheckBox("Střídat barvy mezi partiemi")
        self.swap_check.setChecked(True)
        sim_layout.addWidget(self.swap_check)

        self.score_label = QLabel()
        self.score_label.setWordWrap(True)
        sim_layout.addWidget(self.score_label)

        self.open_logs_btn = QPushButton("Otevřít složku s logy")
        sim_layout.addWidget(self.open_logs_btn)
        side.addWidget(self.sim_box)

        side.addWidget(QLabel("Průběh partie"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumWidth(300)
        side.addWidget(self.log, 1)

        # --- signály (až po vytvoření všech widgetů)
        self.new_game_btn.clicked.connect(lambda checked=False: self.new_game(manual=True))
        self.flip_btn.clicked.connect(self.toggle_flip_mode)
        self.ava_radio.toggled.connect(self.change_mode)
        self.red_radio.toggled.connect(self.change_human_color)
        self.start_btn.clicked.connect(self.start_pause)
        self.step_btn.clicked.connect(self.step_once)
        self.speed_slider.valueChanged.connect(self.update_speed_label)
        self.open_logs_btn.clicked.connect(self.open_logs)
        self.update_speed_label()

    def update_speed_label(self, *_):
        self.speed_label.setText(f"Prodleva mezi tahy: {self.speed_slider.value()} ms")

    def delay_ms(self):
        return self.speed_slider.value()

    def update_mode_ui(self):
        hva = self.mode == "hva"
        self.color_box.setEnabled(hva)
        self.sim_box.setEnabled(not hva)

    # ------------------------------------------------------------- logování (okno)
    def log_line(self, text, color=None, bold=False):
        style = ""
        if color in COLORS:
            style += f"color:{COLORS[color]['fg']};"
        if bold:
            style += "font-weight:600;"
        self.log.append(f'<span style="{style}">{html.escape(text)}</span>')

    # ------------------------------------------------------------- jména
    @staticmethod
    def name(color):
        return "Červený" if color == RED else "Modrý"

    def agent_id(self, color):
        ctrl = self.controller.get(color)
        if ctrl == "human":
            return "human"
        return self.slots[ctrl]["name"] or f"ai{ctrl}"

    def agent_name(self, color):
        ctrl = self.controller.get(color)
        if ctrl == "human":
            return "Člověk"
        return f"AI {ctrl}: {self.slots[ctrl]['name'] or 'nenahráno'}"

    def controller_label(self, color):
        ctrl = self.controller.get(color)
        return "human" if ctrl == "human" else f"ai{ctrl}"

    # ------------------------------------------------------------- nová hra
    def setup_players(self):
        if self.mode == "hva":
            self.controller = {self.human_color: "human", other(self.human_color): 1}
        else:
            swap = self.swap_check.isChecked() and self.series_done % 2 == 1
            r_slot, b_slot = (2, 1) if swap else (1, 2)
            self.controller = {RED: r_slot, BLUE: b_slot}

    def new_game(self, manual=True):
        # předchozí nedohranou partii uložíme jako "aborted"
        if not self.game_over and self.game_records:
            self.finalize_game_log(None, "aborted")

        self.turn_serial += 1
        for anim in list(self.anims.values()):
            anim.stop()
        self.anims.clear()
        if self.win_anim is not None:
            self.win_anim.stop()
            self.win_anim = None

        if manual:
            self.running = False
            self.series_total = 0
            self.series_done = 0
            self.start_btn.setText("▶ Start")

        self.setup_players()
        self.board = [[EMPTY for _ in range(SIZE)] for _ in range(SIZE)]
        self.flips = {RED: MAX_FLIPS, BLUE: MAX_FLIPS}
        self.current_player = RED
        self.game_over = False
        self.flip_mode = False
        self.flip_btn.setText("Použít FLIP")
        self.last_move = None
        self.win_cells = set()
        self.result_text = ""
        self.move_no = 0
        self.log.clear()

        self.game_counter += 1
        self.game_id = self.game_counter
        self.game_records = []
        self.game_t0 = time.time()
        self.game_start_record = {
            "type": "game_start",
            "game_id": self.game_id,
            "mode": self.mode,
            "board_size": SIZE,
            "win_length": WIN_LENGTH,
            "max_flips": MAX_FLIPS,
            "first_player": RED,
            "agents": {RED: self.agent_id(RED), BLUE: self.agent_id(BLUE)},
            "controllers": {RED: self.controller_label(RED), BLUE: self.controller_label(BLUE)},
            "ts": datetime.now().isoformat(timespec="milliseconds"),
        }

        self.log_line(f"Nová partie #{self.game_id}. Červený začíná.", bold=True)
        self.log_line(f"Červený: {self.agent_name(RED)}", RED)
        self.log_line(f"Modrý: {self.agent_name(BLUE)}", BLUE)

        for color in (RED, BLUE):
            slot = self.controller[color]
            if slot != "human":
                self.call_hook(slot, "on_game_start", color)

        self.update_mode_ui()
        self.update_ai_labels()
        self.refresh()
        self.schedule_next()

    def change_mode(self, ava_checked):
        self.mode = "ava" if ava_checked else "hva"
        self.new_game(manual=True)

    def change_human_color(self, *_):
        self.human_color = RED if self.red_radio.isChecked() else BLUE
        self.new_game(manual=True)

    # ------------------------------------------------------------- AI moduly
    def load_ai(self, slot):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Vyber AI modul {slot}", "", "Python soubory (*.py)"
        )
        if not path:
            return
        try:
            spec = importlib.util.spec_from_file_location(f"flip_user_ai_{slot}", path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Soubor se nepodařilo načíst.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not callable(getattr(module, "next_move", None)):
                raise ValueError("Modul musí obsahovat funkci next_move(...).")
            p = Path(path)
            self.slots[slot] = dict(
                module=module, path=p, name=str(getattr(module, "NAME", p.stem))
            )
            self.log_line(f"Načten AI {slot}: {self.slots[slot]['name']} ({p.name})")
            self.update_ai_labels()
            if self.game_over or self.move_no == 0:
                # jméno agenta se promítne do hlavičky další partie
                pass
            if self.game_start_record and self.move_no == 0:
                self.game_start_record["agents"] = {
                    RED: self.agent_id(RED), BLUE: self.agent_id(BLUE)}
            self.refresh()
            self.schedule_next()
        except Exception as exc:
            QMessageBox.critical(self, "Chyba AI modulu", f"{exc}\n\n{traceback.format_exc()}")

    def update_ai_labels(self):
        for slot in (1, 2):
            info = self.slots[slot]
            name = info["name"] or "nenahráno"
            color = next((c for c in (RED, BLUE) if self.controller.get(c) == slot), None)
            role = f" · hraje: {self.name(color)}" if color else " · (nepoužito)"
            self.ai_labels[slot].setText(f"AI {slot}: {name}{role}")
        self.update_score_label()

    def update_score_label(self):
        n1 = self.slots[1]["name"] or "AI 1"
        n2 = self.slots[2]["name"] or "AI 2"
        self.score_label.setText(
            f"Skóre – {n1}: {self.score[1]} · {n2}: {self.score[2]} · "
            f"remízy: {self.score['draw']}\n"
            f"Série: {self.series_done}/{self.series_total}"
        )

    def both_ai_loaded(self):
        return all(self.slots[s]["module"] is not None for s in (1, 2))

    def call_hook(self, slot, hook, *args):
        """Volitelné funkce v AI modulu: on_game_start(color), on_game_end(result)."""
        module = self.slots[slot]["module"]
        fn = getattr(module, hook, None) if module else None
        if callable(fn):
            try:
                fn(*args)
            except Exception as exc:
                self.log_line(f"Varování: {hook} v AI {slot} selhal: {exc}")

    # ------------------------------------------------------------- řízení simulace
    def start_pause(self):
        if self.mode != "ava":
            return
        if self.running:
            self.running = False
            self.turn_serial += 1
            self.start_btn.setText("▶ Pokračovat")
            self.refresh()
            return
        if not self.both_ai_loaded():
            QMessageBox.information(self, "Simulace", "Nahraj oba AI moduly (AI 1 i AI 2).")
            return
        if self.game_over or self.series_done >= self.series_total:
            # nová série
            self.series_total = self.count_spin.value()
            self.series_done = 0
            self.score = {1: 0, 2: 0, "draw": 0}
            if self.game_over or self.move_no > 0:
                self.running = True
                self.new_game(manual=False)
                self.start_btn.setText("⏸ Pauza")
                return
        self.running = True
        self.start_btn.setText("⏸ Pauza")
        self.update_score_label()
        self.refresh()
        self.schedule_next()

    def step_once(self):
        if self.mode != "ava" or self.running or self.game_over:
            return
        if not self.both_ai_loaded():
            QMessageBox.information(self, "Simulace", "Nahraj oba AI moduly (AI 1 i AI 2).")
            return
        self.make_ai_move()

    def next_series_game(self, serial):
        if serial != self.turn_serial or not self.running:
            return
        self.new_game(manual=False)

    def schedule_next(self):
        """Naplánuje tah AI (se zpožděním kvůli animaci), pokud je řada na AI."""
        if self.game_over:
            return
        ctrl = self.controller[self.current_player]
        if ctrl == "human":
            return
        if self.slots[ctrl]["module"] is None:
            self.status_label.setText(f"Nahraj AI modul {ctrl} (.py), aby mohla hrát.")
            return
        if self.mode == "ava" and not self.running:
            return
        self.turn_serial += 1
        serial = self.turn_serial
        self.status_label.setText(
            f"{self.agent_name(self.current_player)} ({self.name(self.current_player)}) přemýšlí…")
        QTimer.singleShot(self.delay_ms(), lambda: self.run_ai_turn(serial))

    def run_ai_turn(self, serial):
        if serial != self.turn_serial or self.game_over:
            return
        if self.mode == "ava" and not self.running:
            return
        self.make_ai_move()

    # ------------------------------------------------------------- tahy
    def toggle_flip_mode(self):
        if self.game_over or self.controller[self.current_player] != "human":
            return
        if self.flips[self.human_color] <= 0:
            QMessageBox.information(self, "FLIP", "Už nemáš žádný FLIP.")
            return
        self.flip_mode = not self.flip_mode
        self.flip_btn.setText("Zrušit FLIP" if self.flip_mode else "Použít FLIP")
        self.status_label.setText(
            "Vyber soupeřův kámen, který chceš převrátit." if self.flip_mode
            else self.status_text()
        )

    def cell_clicked(self, r, c):
        if self.game_over or self.controller[self.current_player] != "human":
            return
        action = "flip" if self.flip_mode else "place"
        try:
            self.apply_move(self.current_player, action, r, c)
        except ValueError as exc:
            self.log_line(f"Neplatný tah: {exc}")

    def validate_move(self, color, action, r, c):
        if not (0 <= r < SIZE and 0 <= c < SIZE):
            raise ValueError("Souřadnice tahu jsou mimo desku.")
        if action == "place":
            if self.board[r][c] != EMPTY:
                raise ValueError("Pole je už obsazené.")
        elif action == "flip":
            if self.flips[color] <= 0:
                raise ValueError("Žádné zbývající FLIPy.")
            if self.board[r][c] != other(color):
                raise ValueError("FLIP lze použít pouze na soupeřův kámen.")
        else:
            raise ValueError("Akce musí být 'place' nebo 'flip'.")

    def apply_move(self, color, action, r, c, think_ms=None):
        """Zvaliduje, provede a zaloguje tah. Při neplatném tahu vyhodí ValueError."""
        self.validate_move(color, action, r, c)

        before = board_to_rows(self.board)
        flips_before = dict(self.flips)
        legal_places = sum(cell == EMPTY for row in self.board for cell in row)
        legal_flips = (sum(cell == other(color) for row in self.board for cell in row)
                       if self.flips[color] > 0 else 0)
        prev_move = list(self.last_move) if self.last_move else None

        self.board[r][c] = color
        if action == "flip":
            self.flips[color] -= 1
        self.move_no += 1
        self.last_move = (r, c)

        rec = {
            "type": "move",
            "game_id": self.game_id,
            "move_no": self.move_no,
            "player": color,
            "controller": self.controller_label(color),
            "agent": self.agent_id(color),
            "action": action,
            "row": r,                      # 0-based
            "col": c,                      # 0-based
            "prev_move": prev_move,
            "board_before": before,
            "board_after": board_to_rows(self.board),
            "flips_before": flips_before,
            "flips_after": dict(self.flips),
            "legal_places": legal_places,
            "legal_flips": legal_flips,
            "think_ms": round(think_ms, 3) if think_ms is not None else None,
            "illegal": False,
            "wins": find_five(self.board, color) is not None,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
        }
        self.game_records.append(rec)

        verb = "položil kámen na" if action == "place" else "použil FLIP na"
        t = f" · {think_ms:.1f} ms" if think_ms is not None else ""
        self.log_line(
            f"#{self.move_no} {self.agent_name(color)} ({self.name(color)}) {verb} "
            f"({r + 1}, {c + 1}){t} · FLIPy: {self.flips[color]}/{MAX_FLIPS}",
            color,
        )

        self.animate_cell(r, c, action, color)
        self.finish_turn()

    def make_ai_move(self):
        self.turn_serial += 1       # zneplatní případné čekající časovače
        if self.game_over:
            return
        color = self.current_player
        slot = self.controller[color]
        if slot == "human":
            return
        module = self.slots[slot]["module"]
        if module is None:
            self.status_label.setText(f"Nahraj AI modul {slot} (.py), aby mohla hrát.")
            return

        board_copy = [row[:] for row in self.board]     # AI dostane kopii
        raw = None
        t0 = time.perf_counter()
        think_ms = None
        try:
            raw = module.next_move(
                board_copy, color, self.flips[color], self.flips[other(color)])
            think_ms = (time.perf_counter() - t0) * 1000
            action, r, c = self.parse_move(raw)
            self.validate_move(color, action, r, c)
        except Exception as exc:
            if think_ms is None:
                think_ms = (time.perf_counter() - t0) * 1000
            self.handle_ai_failure(color, raw, think_ms, exc, traceback.format_exc())
            return
        self.apply_move(color, action, r, c, think_ms=think_ms)

    def handle_ai_failure(self, color, raw, think_ms, exc, tb):
        agent = self.agent_name(color)
        self.log_line(f"CHYBA {agent}: {exc}", color, bold=True)
        before = board_to_rows(self.board)
        self.game_records.append({
            "type": "move",
            "game_id": self.game_id,
            "move_no": self.move_no + 1,
            "player": color,
            "controller": self.controller_label(color),
            "agent": self.agent_id(color),
            "action": None, "row": None, "col": None,
            "prev_move": list(self.last_move) if self.last_move else None,
            "board_before": before,
            "board_after": before,
            "flips_before": dict(self.flips),
            "flips_after": dict(self.flips),
            "legal_places": sum(cell == EMPTY for row in self.board for cell in row),
            "legal_flips": 0,
            "think_ms": round(think_ms, 3) if think_ms is not None else None,
            "illegal": True,
            "raw_move": repr(raw),
            "error": str(exc),
            "traceback": tb[-2000:],
            "wins": False,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
        })
        self.end_game(other(color), "illegal_move", error=str(exc), culprit=color)
        if self.mode == "hva":
            QMessageBox.critical(
                self, "Chyba tahu AI",
                f"AI modul vrátil neplatný tah nebo způsobil chybu:\n{exc}\n\n"
                "Partie byla ukončena. Zkontroluj next_move().")

    @staticmethod
    def parse_move(move):
        if isinstance(move, dict):
            return str(move["action"]), int(move["row"]), int(move["col"])
        if isinstance(move, (tuple, list)) and len(move) == 3:
            return str(move[0]), int(move[1]), int(move[2])
        raise ValueError(
            "next_move musí vrátit dict {'action': 'place'/'flip', 'row': řádek, 'col': sloupec} "
            "nebo tuple ('place'/'flip', řádek, sloupec)."
        )

    def finish_turn(self):
        mover = self.current_player
        self.flip_mode = False
        self.flip_btn.setText("Použít FLIP")
        line = find_five(self.board, mover)
        if line:
            self.end_game(mover, "five", line)
            return
        if all(cell != EMPTY for row in self.board for cell in row):
            self.end_game(None, "draw")
            return
        self.current_player = other(mover)
        self.refresh()
        self.schedule_next()

    # ------------------------------------------------------------- konec partie
    def end_game(self, winner, reason, line=None, error=None, culprit=None):
        if self.game_over:
            return
        self.game_over = True
        self.turn_serial += 1
        self.win_cells = set(line) if line else set()

        if reason == "five":
            text = f"Vítězí {self.name(winner)} ({self.agent_name(winner)})!"
        elif reason == "draw":
            text = "Remíza – deska je plná."
        else:
            text = (f"{self.agent_name(culprit)} zahrála neplatný tah → "
                    f"vítězí {self.name(winner)} kontumačně.")
        self.result_text = text
        self.log_line(text, winner, bold=True)

        self.finalize_game_log(winner, reason, line, error)

        for color in (RED, BLUE):
            slot = self.controller[color]
            if slot != "human":
                res = "draw" if winner is None else ("win" if winner == color else "loss")
                self.call_hook(slot, "on_game_end", res)

        if self.mode == "ava":
            key = "draw" if winner is None else self.controller[winner]
            self.score[key] += 1
            self.series_done += 1
            self.update_score_label()
            if self.running and self.series_done < self.series_total:
                serial = self.turn_serial
                QTimer.singleShot(1800, lambda: self.next_series_game(serial))
            else:
                self.running = False
                self.start_btn.setText("▶ Start")

        self.refresh()
        if line:
            self.start_win_animation(winner)
        if self.mode == "hva" and reason == "five":
            QTimer.singleShot(700, lambda: QMessageBox.information(self, "Konec hry", text))

    # ------------------------------------------------------------- logy do souborů
    def ensure_session_dir(self):
        if self.session_dir is None:
            base = Path(__file__).resolve().parent / "logs"
            self.session_dir = base / datetime.now().strftime("session_%Y%m%d_%H%M%S")
            self.session_dir.mkdir(parents=True, exist_ok=True)
        return self.session_dir

    def finalize_game_log(self, winner, reason, line=None, error=None):
        if reason == "aborted" and not self.game_records:
            return
        duration = time.time() - self.game_t0
        for rec in self.game_records:
            # výsledek z pohledu hráče, který tah udělal: +1 výhra, -1 prohra, 0 remíza
            rec["outcome"] = 0 if winner is None else (1 if rec["player"] == winner else -1)

        end = {
            "type": "game_end",
            "game_id": self.game_id,
            "winner": winner,
            "winner_agent": self.agent_id(winner) if winner else None,
            "reason": reason,
            "error": error,
            "winning_line": [list(p) for p in line] if line else None,
            "total_moves": len([r for r in self.game_records if not r.get("illegal")]),
            "duration_s": round(duration, 3),
            "final_board": board_to_rows(self.board),
            "flips_left": dict(self.flips),
            "ts": datetime.now().isoformat(timespec="milliseconds"),
        }
        try:
            d = self.ensure_session_dir()
            game_file = d / f"game_{self.game_id:04d}.jsonl"
            with open(game_file, "w", encoding="utf-8") as f:
                for rec in [self.game_start_record, *self.game_records, end]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # jeden velký soubor všech tahů s výsledkem – ideální pro trénink
            with open(d / "moves.jsonl", "a", encoding="utf-8") as f:
                for rec in self.game_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # souhrn partií
            csv_path = d / "games.csv"
            new_file = not csv_path.exists()
            with open(csv_path, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "game_id", "mode", "red_agent", "blue_agent", "winner",
                    "winner_agent", "reason", "moves", "duration_s", "file"])
                if new_file:
                    w.writeheader()
                w.writerow({
                    "game_id": self.game_id,
                    "mode": self.mode,
                    "red_agent": self.agent_id(RED),
                    "blue_agent": self.agent_id(BLUE),
                    "winner": winner or "",
                    "winner_agent": end["winner_agent"] or "",
                    "reason": reason,
                    "moves": end["total_moves"],
                    "duration_s": end["duration_s"],
                    "file": game_file.name,
                })
        except OSError as exc:
            self.log_line(f"Log se nepodařilo uložit: {exc}")
        self.game_records = []

    def open_logs(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.ensure_session_dir())))

    def closeEvent(self, event):
        if not self.game_over and self.game_records:
            self.finalize_game_log(None, "aborted")
        super().closeEvent(event)

    # ------------------------------------------------------------- vykreslení
    def set_cell_style(self, r, c, text, bg, fg, border, bw, font_px, hover=False):
        btn = self.cells[r][c]
        if btn.text() != text:
            btn.setText(text)
        css = (f"QPushButton {{ background: {bg}; color: {fg}; "
               f"border: {bw}px solid {border}; border-radius: 5px; "
               f"font-size: {int(font_px)}px; }}")
        if hover:
            css += "QPushButton:enabled:hover { background: #d6e2f0; }"
        btn.setStyleSheet(css)

    def render_cell(self, r, c):
        v = self.board[r][c]
        if (r, c) in self.win_cells:
            border, bw = WIN_BORDER, 3
        elif (r, c) == self.last_move:
            border, bw = LAST_BORDER, 3
        else:
            border, bw = None, 1
        if v == EMPTY:
            self.set_cell_style(r, c, "", EMPTY_BG, "#000",
                                border or EMPTY_BORDER, bw, 27, hover=True)
        else:
            p = COLORS[v]
            self.set_cell_style(r, c, "●", p["bg"], p["fg"],
                                border or p["border"], bw, 27)

    def animate_cell(self, r, c, action, color):
        old = self.anims.pop((r, c), None)
        if old is not None:
            old.stop()
        new = COLORS[color]
        dur = max(180, min(500, int(self.delay_ms() * 0.6)))

        anim = QVariantAnimation(self)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)

        if action == "place":
            anim.setDuration(dur)
            anim.setEasingCurve(QEasingCurve.Type.OutBack)   # kámen "vyskočí"

            def on_val(v):
                v = float(v)
                self.set_cell_style(r, c, "●", mix(EMPTY_BG, new["bg"], v), new["fg"],
                                    LAST_BORDER, 3, 6 + 21 * max(v, 0.0))
        else:
            old_p = COLORS[other(color)]
            anim.setDuration(int(dur * 1.5))
            anim.setEasingCurve(QEasingCurve.Type.InOutQuad)  # plynulé přebarvení + pulz

            def on_val(v):
                v = float(v)
                self.set_cell_style(
                    r, c, "●",
                    mix(old_p["bg"], new["bg"], v), mix(old_p["fg"], new["fg"], v),
                    LAST_BORDER, 3, 27 + 9 * math.sin(math.pi * v))

        anim.valueChanged.connect(on_val)
        anim.finished.connect(lambda a=anim: self.anim_done(r, c, a))
        self.anims[(r, c)] = anim
        anim.start()

    def anim_done(self, r, c, anim):
        if self.anims.get((r, c)) is anim:
            del self.anims[(r, c)]
            self.render_cell(r, c)
        anim.deleteLater()

    def start_win_animation(self, winner):
        if self.win_anim is not None:
            self.win_anim.stop()
        pal = COLORS[winner]
        anim = QVariantAnimation(self)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setDuration(450)
        anim.setLoopCount(5)

        def on_val(v):
            t = math.sin(math.pi * float(v))
            for (r, c) in self.win_cells:
                if (r, c) in self.anims:
                    continue
                self.set_cell_style(r, c, "●", mix(pal["bg"], "#86efac", t), pal["fg"],
                                    WIN_BORDER, 3, 27 + 5 * t)

        anim.valueChanged.connect(on_val)
        anim.finished.connect(self.refresh)
        self.win_anim = anim
        anim.start()

    def status_text(self):
        if self.game_over:
            return self.result_text or "Partie skončila."
        color = self.current_player
        who = self.agent_name(color)
        if self.mode == "ava" and not self.running:
            return f"Připraveno – na tahu {who} ({self.name(color)}). Stiskni Start nebo Krok."
        return f"Na tahu: {who} ({self.name(color)})"

    def refresh(self):
        human_turn = (not self.game_over
                      and self.controller.get(self.current_player) == "human")
        for r in range(SIZE):
            for c in range(SIZE):
                if (r, c) not in self.anims:
                    self.render_cell(r, c)
                self.cells[r][c].setEnabled(human_turn)
        self.flip_btn.setEnabled(human_turn)
        self.red_flips_label.setText(f"Červené FLIPy: {self.flips[RED]}/{MAX_FLIPS}")
        self.blue_flips_label.setText(f"Modré FLIPy: {self.flips[BLUE]}/{MAX_FLIPS}")
        if not self.flip_mode:
            self.status_label.setText(self.status_text())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FlipWindow()
    window.show()
    sys.exit(app.exec())