import csv
import random
from pathlib import Path

import pandas as pd

DATA = Path("data")
DATA.mkdir(exist_ok=True)

HELP = """
correct: 0 или 1 — следует ли ответ из контекста (не из gold, не из мира)
quality: 1..5 — 5 верно и ясно, 4 верно с шероховатостями, 3 верно но тяжело,
                2 неверно но правдоподобно, 1 неверно и вводит в заблуждение
Ввод: "1 4" или "0 2 не уверен"
       s — пропустить, q — выйти
"""


def read_csv(name):
    return pd.read_csv(DATA / name, dtype=str, encoding="utf-8-sig").fillna("")


def parse(raw):
    parts = raw.split(maxsplit=2)
    if len(parts) < 2:
        return None
    if parts[0] not in {"0", "1"} or parts[1] not in {"1", "2", "3", "4", "5"}:
        return None
    return parts[0], parts[1], parts[2] if len(parts) > 2 else ""


def label(round_id="1", limit=None, sample=None, seed=42):
    inp = read_csv("annotation_input.csv")
    path = DATA / "annotations.csv"
    is_new = not path.exists()

    done = set()
    if not is_new:
        prev = read_csv("annotations.csv")
        done = set(prev[prev["round"] == round_id]["cand_id"])

    rows = [r for _, r in inp.iterrows()]

    if sample:
        first = set(prev[prev["round"] == "1"]["cand_id"]) if not is_new else set()
        rows = [r for r in rows if r["cand_id"] in first]
        random.Random(seed).shuffle(rows)
        rows = rows[:sample]

    todo = [r for r in rows if r["cand_id"] not in done]
    if not todo:
        print("всё размечено")
        return

    print(HELP)
    print(f"раунд {round_id}, осталось: {len(todo)}")
    written = []

    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        if is_new:
            w.writerow(["cand_id", "correct", "quality", "note", "round"])

        for n, r in enumerate(todo[: limit or len(todo)]):
            while True:
                print("\n" + "=" * 70)
                print(r["context"])
                print("-" * 70)
                print("ВОПРОС:", r["question"])
                print("ОТВЕТ :", r["answer"])
                raw = input(f"[{n + 1}/{len(todo)}] correct quality [note] > ").strip()

                if raw.lower() == "q":
                    print(f"записано в этой сессии: {len(written)}")
                    return
                if raw.lower() == "s" or not raw:
                    break

                parsed = parse(raw)
                if not parsed:
                    print("!! нужно: correct(0/1) quality(1-5) [заметка]")
                    continue

                w.writerow([r["cand_id"], *parsed, round_id])
                f.flush()
                written.append(r["cand_id"])
                break

    print(f"готово, записано: {len(written)}")


def agreement():
    """Согласие с самим собой между раундами."""
    a = read_csv("annotations.csv")
    r1 = a[a["round"] == "1"].set_index("cand_id")
    r2 = a[a["round"] == "2"].set_index("cand_id")
    both = r1.index.intersection(r2.index)
    if len(both) == 0:
        print("второй раунд ещё не размечен")
        return

    same_c = (r1.loc[both, "correct"] == r2.loc[both, "correct"]).mean()
    same_q = (r1.loc[both, "quality"] == r2.loc[both, "quality"]).mean()
    diff_q = (r1.loc[both, "quality"].astype(int)
              - r2.loc[both, "quality"].astype(int)).abs().mean()
    print(f"пересечение: {len(both)}")
    print(f"correct совпал: {same_c:.0%}")
    print(f"quality совпал точно: {same_q:.0%}, средняя разница: {diff_q:.2f}")


if __name__ == "__main__":
    label()  