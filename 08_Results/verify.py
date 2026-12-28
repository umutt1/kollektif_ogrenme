"""Check archived final predictions using Python's standard library."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parent / "IP13_2"


def rows(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check(condition, label):
    if not condition:
        raise ValueError(label)


answers = {}
for group in ("harf", "hibrit"):
    data = rows(f"{group}/test/tahminler.csv")
    answers[group] = {row["uid"]: row for row in data}
    check(len(data) == len(answers[group]) == 500, group)
a, b = answers.values()
check(a.keys() == b.keys() and all(a[k]["gold"] == b[k]["gold"] for k in a), "uid/gold")


def correct(group, model):
    return {k for k, row in answers[group].items() if row[model] == row["gold"]}


for row in rows("test.csv"):
    g, m = row["grup"], row["model"]
    n = len(correct(g, m))
    check(n == int(row["dogru"]) and n / 5 == float(row["yuzde"]), (g, m))
    print(g, m, n, "/ 500")
for row in rows("etki.csv"):
    m = row["model"]
    x, y = (correct(g, m) for g in answers)
    check(len(y-x) == int(row["duzelen"]) and len(x-y) == int(row["bozulan"]), m)
    check((len(y)-len(x))/5 == float(row["fark_puan"]), m)
