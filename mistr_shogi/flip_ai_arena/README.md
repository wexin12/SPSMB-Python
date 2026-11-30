# FLIP AI Arena

Jednoduchá desktopová aplikace pro hraní FLIP proti vlastní AI v Pythonu.

## Instalace

Doporučený Python: 3.10 nebo novější.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

## Načtení vlastní AI

V aplikaci klikni na **Nahrát Python modul…** a vyber svůj `.py` soubor.
Soubor musí obsahovat funkci:

```python
def next_move(board, my_color, my_flips, opponent_flips):
    # vypočítej tah
    return ("place", row, col)
    # nebo:
    # return ("flip", row, col)
```

### Vstupní parametry

- `board`: kopie desky 10×10; hodnoty `"R"` (červený), `"B"` (modrý), `"."` (prázdné).
- `my_color`: barva AI, `"R"` nebo `"B"`.
- `my_flips`: počet zbývajících FLIPů AI.
- `opponent_flips`: počet zbývajících FLIPů soupeře.
- `row`, `col`: indexy od 0 do 9.

Můžeš vrátit tuple/list `("place", row, col)` nebo slovník:
```python
{"action": "place", "row": row, "col": col}
```

Aplikace kontroluje legálnost tahu. Neplatný tah zastaví partii a zobrazí chybu.

## Pravidla v této startovní verzi

- Deska 10×10.
- Pět kamenů v řadě vyhrává.
- Tah je buď položení kamene na prázdné pole, nebo FLIP soupeřova kamene.
- Každý hráč má 3 FLIPy za celou partii.
- Plná deska bez vítěze znamená remízu.

## Důležité bezpečnostní upozornění

Nahraný Python modul se spouští přímo na tvém počítači se stejnými oprávněními jako aplikace. Načítej pouze vlastní nebo důvěryhodné soubory.
