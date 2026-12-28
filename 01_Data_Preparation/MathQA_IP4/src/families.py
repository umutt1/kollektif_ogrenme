"""Soru ailelerini şık ve cevaplardan bağımsız kur. Etiketleri yeniden tahmin etme."""
from collections import Counter, defaultdict
import re

import numpy as np
from rapidfuzz import fuzz, process

from mathqa import QUOTAS, SEED, LETTERS, digest, norm, number, question_key

WORD_LIMIT = 82
CHAR_LIMIT = 85
RAW_LIMIT = 85


def skeleton(question):
    text = re.sub(r"\d+(?:[.,]\d+)*", " # ", norm(question))
    text = re.sub(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", "#", text)
    text = re.sub(r"\b(?:percentage|percent)\b", "%", text)
    text = re.sub(r"\b(?:meters?|metres?|m)\b", "meter", text)
    text = re.sub(r"\b(?:[b-z])\b", "@", text)
    text = re.sub(r"\b(?:hours?|hrs?)\b", "hr", text)
    text = re.sub(r"\b(?:minutes?|mins?)\b", "min", text)
    return " ".join(re.findall(r"[a-z]+|[@#%$+=/<>\-]", text))


def similar_pairs(templates):
    """Benzersiz sayı maskelerini bloklarla karşılaştır. Sözcük sırası korunur."""
    vocabulary = {}
    coded = ["".join(chr(vocabulary.setdefault(w, len(vocabulary))) for w in s.split())
             for s in templates]
    # Her sözcük tek karaktere kodlanır. Uzun özel isimler ağırlığı değiştirmez.
    for start in range(0, len(templates), 256):
        end = start + 256
        word_scores = process.cdist(coded[start:end], coded[start:], scorer=fuzz.ratio,
                                    score_cutoff=WORD_LIMIT, workers=2)
        char_scores = process.cdist(templates[start:end], templates[start:], scorer=fuzz.ratio,
                                    score_cutoff=CHAR_LIMIT, workers=2)
        for i, j in zip(*np.nonzero(np.triu((word_scores > 0) | (char_scores > 0), k=1))):
            yield start + int(i), start + int(j)


def assign_groups(rows):
    templates = sorted({skeleton(row["question"]) for row in rows})
    parent = list(range(len(templates)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in similar_pairs(templates):
        left, right = root(i), root(j)
        parent[max(left, right)] = min(left, right)
    # Maskeden sonra eşiğin altında kalan çok benzer özgün metinleri de birleştir.
    texts = [norm(r["question"]) for r in rows]
    indices = {s: i for i, s in enumerate(templates)}
    ids = [indices[skeleton(r["question"])] for r in rows]
    for start in range(0, len(texts), 256):
        scores = process.cdist(texts[start:start+256], texts[start:], scorer=fuzz.ratio,
                               score_cutoff=RAW_LIMIT, workers=3)
        for i, j in zip(*np.nonzero(np.triu(scores, k=1))):
            left, right = root(ids[start+i]), root(ids[start+j])
            parent[max(left, right)] = min(left, right)
    group_for = {s: digest(templates[root(i)])[:20] for i, s in enumerate(templates)}
    for row in rows:
        row["group"] = group_for[skeleton(row["question"])]


def rank(value):
    return digest(f"{SEED}:{value}")


def select(rows):
    """Testte aile başına bir, doğrulamada en çok dört farklı soru. Konum değişmez."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda r: rank(r["id"])):
        groups[row["split"], row["topic"]][row["group"]].append(row)
    cost = Counter(r["group"] for r in rows if r["split"] == "train")
    owners = {}
    selected = set()
    for split, quota in QUOTAS.items():
        for topic in ("gain", "physics"):
            key = split, topic
            available = groups[key]
            pool = sorted(set(available) - owners.keys(), key=rank)
            chosen = []
            if split == "train":
                # Aileleri sırayla dolaşarak az sayıdaki büyük kalıbın baskınlığını azalt.
                for position in range(max((len(available[g]) for g in pool), default=0)):
                    chosen.extend(available[g][position] for g in pool if position < len(available[g]))
                    if len(chosen) >= quota:
                        break
            else:
                cap = 1 if split == "test" else 4
                # Yalnızca soru adetleri kullanılır. Eşit maliyetler seed ile sıralıdır.
                pool.sort(key=lambda g: cost[g] / min(cap, len(available[g])))
                for group in pool:
                    chosen.extend(available[group][:cap])
                    if len(chosen) >= quota:
                        break
            if len(chosen) < quota:
                raise ValueError(f"Kota sağlanamadı: {key} {len(chosen)}/{quota}")
            for row in chosen[:quota]:
                selected.add(row["id"])
                owners[row["group"]] = key
    for r in rows:
        owner = owners.get(r["group"])
        if r["id"] in selected:
            r["decision"] = "selected"
        elif owner and owner != (r["split"], r["topic"]):
            r["decision"] = "family_overlap"
        else:
            r["decision"] = "reserve"
    return sorted((r for r in rows if r["id"] in selected), key=lambda r: rank(r["id"]))


def deduplicate(rows):
    """Şık sırasından bağımsız cevap içeriğine bak. Uyuşmazlıkta tüm grubu ayır."""
    groups = defaultdict(list)
    for row in rows:
        groups[question_key(row["question"])].append(row)
    kept = []
    for items in groups.values():
        answers = set()
        for item in items:
            value = item["choices"][LETTERS.index(item["key"])]
            numeric = number(value)
            answers.add(numeric[0] if numeric else norm(value))
        if len(answers) > 1:
            for item in items:
                item["decision"] = "key_conflict"
            continue
        items.sort(key=lambda r: (list(QUOTAS).index(r["split"]), rank(r["id"])))
        kept.append(items[0])
        for copy in items[1:]:
            copy["decision"] = "exact_copy"
    return kept
