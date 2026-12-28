"""İP4 giriş noktası. Python 3.11+ ile proje kökünde: python src/prepare_data.py"""
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean
import tempfile

from families import CHAR_LIMIT, RAW_LIMIT, WORD_LIMIT, assign_groups, deduplicate, select
from mathqa import (
    COUNTS, DATA_HASH, LETTERS, MODEL, MODEL_REV, QUOTAS, REPO, REV, ROOT, SEED, TOKEN_HASH,
    TOPICS, VERSION, digest, get_tokenizer, inspect, prompt, question_key, raw_rows, sha,
)

# Örneklem denetiminde doğrulanmış sorunlar. Veri sürümüne bağlanmış dışlamalar.
# Genişlik 5 × 0,9 = 4,5 cm. İşçi sorusunda 30 × x + 18 × 40 = 30 × 40, x = 16.
# 1 saniye = 1/3600 saat. Orantıda 6 dakika = 360 saniye, aynı birimde sonuç 900.
REVIEWED_ERRORS = {"mq-train-00019", "mq-train-00068", "mq-train-15365", "mq-test-01212"}
GENERATION_LIMIT = 64
LOCK = ROOT / "configs/ip4_lock.json"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_candidates():
    audit, candidates = [], []
    for uid, split, index, raw in raw_rows():
        question, choices, key, check, issues = inspect(raw)
        topic = raw["category"]
        if uid in REVIEWED_ERRORS:
            issues.append("manual_math")
        record = {
            "id": uid, "split": split, "row": index, "topic": topic,
            "question_sha256": digest(question_key(question)), "formula": check,
            "flags": "+".join(issues), "has_rationale": int(bool((raw["Rationale"] or "").strip())),
        }
        audit.append(record)
        if topic not in TOPICS:
            record["decision"] = "out_of_scope"
        elif issues:
            record["decision"] = issues[0]
        else:
            target = f"{key} | {choices[LETTERS.index(key)]}"
            record.update(question=question, choices=choices, key=key, target=target,
                          rationale=raw["Rationale"] or "", prompt=prompt(question, choices))
            candidates.append(record)
    return audit, candidates


def measure_tokens(rows):
    """Resmî, araçsız Qwen şablonu. Girdi tam dizinin öneki mi ayrıca kontrol edilir."""
    tokenizer, context = get_tokenizer()
    for start in range(0, len(rows), 256):
        batch = rows[start:start+256]
        prompts = [r["prompt"] for r in batch]
        dialogs = [r["prompt"] + [{"role": "assistant", "content": r["target"]}] for r in batch]
        prefixes = tokenizer.apply_chat_template(prompts, add_generation_prompt=True)
        sequences = tokenizer.apply_chat_template(dialogs, add_generation_prompt=False)
        for field in ("question", "target", "rationale"):
            encoded = tokenizer([r[field] for r in batch], add_special_tokens=False)
            for row, ids in zip(batch, encoded["input_ids"], strict=True):
                row[field + "_tokens"] = len(ids)
        for r, prefix, full in zip(batch, prefixes, sequences, strict=True):
            if full[:len(prefix)] != prefix or tokenizer.eos_token_id not in full[len(prefix):]:
                raise ValueError(f"Sohbet şablonu hizasız: {r['id']}")
            r.update(prompt_tokens=len(prefix), sft_tokens=len(full),
                     completion_tokens=len(full)-len(prefix))
            if max(len(full), len(prefix)+GENERATION_LIMIT) > context:
                r["decision"] = "context_overflow"
            elif r["completion_tokens"] > GENERATION_LIMIT:
                r["decision"] = "target_overflow"
    return context


def format_files(folder, rows):
    training = [r for r in rows if r["split"] == "train"]
    full, opd = [], []
    for r in training:
        shared = {k: r[k] for k in ("id", "topic", "group", "question", "choices", "prompt")}
        shared["source"] = {"dataset": REPO, "split": "train", "row": r["row"]}
        full.append(dict(shared, answer=r["key"], rationale=r["rationale"],
                         completion=[{"role": "assistant", "content": r["target"]}]))
        opd.append(dict(shared, teacher_id=r["topic"]))
    for topic in TOPICS:
        write_jsonl(folder / f"sft_{topic}.jsonl", (r for r in full if r["topic"] == topic))
    write_jsonl(folder / "sft_general.jsonl", full)
    write_jsonl(folder / "opd.jsonl", opd)
    for split in ("validation", "test"):
        data = [r for r in rows if r["split"] == split]
        # Eğitim koduna cevap dosyalarını veya kaynak açıklamalarını aktarma.
        write_jsonl(folder / f"{split}.jsonl", (
            {k: r[k] for k in ("id", "topic", "group", "question", "choices", "prompt")}
            for r in data))
        write_jsonl(folder / "keys" / f"{split}.jsonl", (
            {"id": r["id"], "answer": r["key"], "target": r["target"]} for r in data))


def statistics(path, rows):
    stats = []
    for split in (*COUNTS, "all", "opd"):
        data = [r for r in rows if split == "all" or r["split"] == split
                or (split == "opd" and r["split"] == "train")]
        for topic in (*TOPICS, "all"):
            items = [r for r in data if topic in ("all", r["topic"])]
            counts = Counter(r["key"] for r in items)
            stats_row = {"split": split, "topic": topic, "n": len(items),
                         "families": len({r["group"] for r in items}),
                         **{letter: counts[letter] for letter in LETTERS}}
            for status in ("agree", "approximate", "unsupported", "inconclusive"):
                stats_row[status] = sum(r["formula"] == status for r in items)
            for field in ("question", "target", "rationale"):
                for r in items:
                    r[field + "_chars"] = len(r[field])
            for field in ("question_chars", "target_chars", "rationale_chars", "question_tokens",
                          "target_tokens", "rationale_tokens", "prompt_tokens", "completion_tokens",
                          "sft_tokens"):
                values = sorted(r[field] for r in items)
                stats_row[field + "_mean"] = round(mean(values), 2)
                stats_row[field + "_p95"] = values[math.ceil(.95*len(values))-1]
                stats_row[field + "_max"] = max(values)
            stats.append(stats_row)
    write_csv(path, stats, list(stats[0]))


def build(dest):
    audit, candidates = load_candidates()
    context = measure_tokens(candidates)
    pool = deduplicate([r for r in candidates if "decision" not in r])
    assign_groups(pool)
    rows = select(pool)
    format_files(dest / "data/processed", rows)
    splits = dest / "data/splits"
    write_csv(splits / "decisions.csv", audit,
              ["id", "split", "row", "topic", "question_sha256", "formula", "has_rationale",
               "flags", "decision", "group"])
    fields = ["id", "split", "row", "topic", "question_sha256", "group", "formula",
              "question_tokens", "prompt_tokens", "target_tokens", "completion_tokens",
              "sft_tokens", "rationale_tokens"]
    write_csv(splits / "selection.csv", rows, fields)
    statistics(dest / "reports/DATASET_STATISTICS.csv", rows)
    hashes = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    manifest = {
        "version": VERSION, "seed": SEED, "ranking": "SHA256(42:<id or group>)",
        "dataset": REPO, "revision": REV, "license": "Apache-2.0",
        "source_url": f"https://huggingface.co/datasets/{REPO}/tree/{REV}/data",
        "raw_sha256": DATA_HASH, "model": MODEL, "model_revision": MODEL_REV,
        "tokenizer_sha256": TOKEN_HASH, "model_context": context,
        "max_new_tokens": GENERATION_LIMIT, "source_rows": COUNTS,
        "raw_categories": {s: Counter(r["topic"] for r in audit if r["split"] == s) for s in COUNTS},
        "id_format": "mq-{original_split}-{zero_based_row:05d}",
        "quota_per_topic": QUOTAS, "topics": TOPICS,
        "similarity_cutoff": {"word": WORD_LIMIT, "characters": CHAR_LIMIT, "raw": RAW_LIMIT},
        "decisions": Counter(r["decision"] for r in audit), "eligible_before_group_split": len(pool),
        "candidates_measured": len(candidates), "max_candidate_sft": max(r["sft_tokens"] for r in candidates),
        "file_sha256": hashes,
    }
    path = splits / "manifest.json"
    path.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode())
    return manifest


def check_lock(folder):
    if not LOCK.exists():
        raise FileNotFoundError("İP4 kilit dosyası eksik. Sabitlenmiş sürümü kullanın.")
    locks = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, expected in locks.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Sabitlenmiş veriyle uyuşmuyor: {name}")


def main():
    # Tam üretim ve kilit kontrolü bittiğinde yalnız eksik çıktıları kur.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp)
        result = build(dest)
        check_lock(dest)
        files = [p for p in dest.rglob("*") if p.is_file()]
        for p in files:
            target = ROOT / p.relative_to(dest)
            if target.exists() and sha(target) != sha(p):
                raise ValueError(f"Mevcut çıktı farklı, korundu: {target}")
        for p in files:
            target = ROOT / p.relative_to(dest)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(p, target)
    print("Yeniden üretim ve SHA-256 karşılaştırması geçti.", result["decisions"])


if __name__ == "__main__":
    main()
