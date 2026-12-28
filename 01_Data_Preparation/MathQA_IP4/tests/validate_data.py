"""İP4. Yayımlanan dosyaları oku, doğrudan denetle ve boş dizinde tekrar üret."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from families import assign_groups, skeleton
from mathqa import (
    COUNTS, LETTERS, REPO, REV, ROOT, SEED, TOPICS, digest, norm, options,
    question_key, raw_rows, sha, spaces,
)
from prepare_data import build, check_lock

DATA = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
CHECKS = []


def check(title, ok):
    status = "PASS" if ok else "FAIL"
    CHECKS.append((title, status))
    print(f"{status}  {title}", flush=True)


def read_jsonl(name):
    with (DATA / (name+".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def by_id(data):
    return {r["id"]: r for r in data}


def clean_prompt(r):
    # Beklenen metni eğitim dönüşümünden bağımsız kur. Doğru şık doğal olarak seçeneklerde var.
    expected = ["Choose one option. Reply with its letter, a vertical bar, and the option text.",
                r["question"]]
    expected.extend(f"{key}) {text}" for key, text in zip("ABCDE", r["choices"], strict=True))
    return r["prompt"] == [{"role": "user", "content": "\n".join(expected)}]


def reference_ok(r, source, labels, selected):
    split, index, raw = source[r["id"]]
    meta = selected[r["id"]]
    gold = labels[r["id"]]
    return (r["id"] == f"mq-{split}-{index:05d}" and meta["split"] == split
            and int(meta["row"]) == index and r["topic"] == raw["category"] == meta["topic"]
            and r["group"] == meta["group"] and r["question"] == spaces(raw["Problem"])
            and r["choices"] == options(raw["options"])
            and gold["answer"] == raw["correct"].strip().upper()
            and meta["question_sha256"] == digest(question_key(r["question"])))


def intersection(left, right):
    checks = [lambda r: r["id"], lambda r: question_key(r["question"]),
              lambda r: digest(question_key(r["question"])),
              lambda r: skeleton(r["question"]), lambda r: r["group"]]
    return [len({fn(r) for r in left} & {fn(r) for r in right}) for fn in checks]


def main():
    manifest = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    index = read_csv(SPLITS / "selection.csv")
    decisions = read_csv(SPLITS / "decisions.csv")
    stats = read_csv(ROOT / "reports/DATASET_STATISTICS.csv")
    train = read_jsonl("sft_general")
    physics, gain = read_jsonl("sft_physics"), read_jsonl("sft_gain")
    opd = read_jsonl("opd")
    val, test = read_jsonl("validation"), read_jsonl("test")
    val_labels, test_labels = read_jsonl("keys/validation"), read_jsonl("keys/test")
    records = train + val + test
    selected = by_id(index)
    labels = by_id(train + val_labels + test_labels)
    check("Sekiz JSONL dosyası, üç CSV ve manifest okunuyor", len(stats) == 15 and len(index) == 4900)
    check("Kaynak sürümü, tohum ve dosya özetleri", manifest["revision"] == REV
          and SEED == manifest["seed"] == 42 and len(manifest["file_sha256"]) == 11
          and all(sha(ROOT / path) == value for path, value in manifest["file_sha256"].items()))
    check_lock(ROOT)
    check("Kilitli manifest, test girdileri ve cevap anahtarı", True)
    source = {uid: (s, i, r) for uid, s, i, r in raw_rows()}
    check("Kaynak ve eleme günlüğü 37.297 benzersiz kimlikle eşleşiyor",
          len(decisions) == len(source) == sum(COUNTS.values()) == 37297
          and by_id(decisions).keys() == source.keys()
          and Counter(r["decision"] for r in decisions) == manifest["decisions"]
          and {r["id"] for r in decisions if r["decision"] == "selected"} == set(selected))
    check("Uzmanlar 2.000'er, genel eğitim 4.000", len(physics) == len(gain) == 2000 and len(train) == 4000)
    check("Doğrulama 400 ve test 500, konu kotaları dengeli",
          all(Counter(r["topic"] for r in part) == {t: n for t in TOPICS}
              for part, n in ((val, 200), (test, 250))))
    check("4.900 benzersiz kimlik, normalleştirilmiş kök ve SHA-256",
          len(records) == len(by_id(records)) == len(selected) == 4900
          and len({question_key(r["question"]) for r in records}) == 4900
          and len({r["question_sha256"] for r in index}) == 4900)
    check("Boş soru yok ve beş ayrı seçenek var",
          all(r["question"].strip() and len(r["choices"]) == 5 and all(r["choices"])
              and len(set(map(norm, r["choices"]))) == 5 for r in records))
    check("Cevaplar dolu ve A–E aralığında, anahtarlar bire bir",
          all(v["answer"] in set(LETTERS) for v in labels.values())
          and len(labels) == len(records)
          and all(len(answers) == len(part) and set(by_id(answers)) == set(by_id(part))
                  for part, answers in ((test, test_labels), (val, val_labels))))
    check("Özgün bölüm, satır, konu, şıklar ve anahtarlar korunmuş",
          all(reference_ok(r, source, labels, selected) for r in records)
          and all(source[r["id"]][0] == name for name, part in
                  (("train", train), ("validation", val), ("test", test)) for r in part))
    check("Uzmanlar doğru konuya sahip",
          all(r["topic"] == topic for topic, data in zip(TOPICS, [physics, gain]) for r in data))
    check("Genel SFT iki uzmanın satır düzeyinde tam birleşimi",
          by_id(train) == by_id(physics + gain) and len(by_id(physics + gain)) == 4000)
    for title, left, right in (("Eğitim ve doğrulama", train, val), ("Eğitim ve test", train, test),
                               ("Doğrulama ve test", val, test), ("İki uzman", physics, gain),
                               ("OPD ve test", opd, test), ("OPD ve doğrulama", opd, val)):
        counts = intersection(left, right)
        check(f"{title} · kimlik, kök, özet, kalıp, aile kesişimleri {counts}", not any(counts))
    check("Her nihai test sorusunun ailesi ayrı", len({r["group"] for r in test}) == 500)
    # Kaydedilmiş grup kimliklerine güvenmeden seçilmiş metinlerden aileleri tekrar çıkar.
    grouped = [dict(r) for r in records]
    assign_groups(grouped)
    owners = {}
    for r in grouped:
        part = selected[r["id"]]["split"], r["topic"]
        owners.setdefault(r["group"], set()).add(part)
    check("Metinlerden yeniden hesaplanan yakın aileler bölümler ve konular arasında ayrık",
          all(len(v) == 1 for v in owners.values())
          and len({r["group"] for r in grouped if selected[r["id"]]["split"] == "test"}) == 500)
    check("İstemlerde yalnız sabit yönerge, soru ve beş şık var", all(map(clean_prompt, records + opd)))
    input_keys = {"id", "topic", "group", "question", "choices", "prompt"}
    check("Test ve doğrulama girdilerinde çözüm veya etiket alanı yok",
          all(set(r) == input_keys for r in val+test))
    check("OPD aynı 4.000 soruyu ilgili öğretmene yönlendiriyor",
          len(opd) == 4000 and all(q["id"] == r["id"] and q["topic"] == r["teacher_id"]
          and all(q[k] == r[k] for k in input_keys | {"source"}) for q, r in zip(train, opd, strict=True)))
    check("OPD girdilerinde hazır cevap ve çözüm yok",
          all(set(r) == input_keys | {"teacher_id", "source"} for r in opd))
    targets_ok = True
    for r in records:
        key = labels[r["id"]]["answer"]
        target = f"{key} | {r['choices'][LETTERS.index(key)]}"
        if "completion" in r:
            targets_ok &= r["completion"] == [{"role": "assistant", "content": target}]
            targets_ok &= r["rationale"] == source[r["id"]][2]["Rationale"]
            targets_ok &= r["source"] == {"dataset": REPO, "split": "train", "row": source[r["id"]][1]}
        else:
            targets_ok &= labels[r["id"]]["target"] == target
    check("SFT asistan hedefleri, kaynak bilgileri ve değerlendirme metinleri eşleşiyor", targets_ok)
    check("Sohbet şablonu, yanıt sınırı ve bağlam uzunlukları",
          all(0 < int(r["completion_tokens"]) == int(r["sft_tokens"])-int(r["prompt_tokens"]) <= 64
              and int(r["prompt_tokens"])+64 <= 384 <= manifest["model_context"] for r in index))
    check("Ayrıştırma, virgüllü sayı ve eksik şık denemeleri",
          options("a ) 1,500 , b ) 2 , c ) 3 , d ) 4 , e ) 5")[0] == "1,500"
          and options("['a ) 1','b ) 2','c ) 3','d ) 4','e ) 5']") == list("12345")
          and not options("a ) 1 , c ) 3 , d ) 4 , e ) 5"))
    print("Boş dizinde kaynaktan tekrar üretim başladı.", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        replay = build(fresh)
        check("Aynı kaynak ve tohumla tüm ayrımlar ve token sayımları bire bir tekrarlanıyor",
              replay["file_sha256"] == manifest["file_sha256"]
              and sha(fresh / "data/splits/manifest.json") == sha(SPLITS / "manifest.json"))
    failed = [name for name, status in CHECKS if status != "PASS"]
    print(f"{len(CHECKS)-len(failed)} PASS, {len(failed)} FAIL, 0 NOT RUN")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("FAIL  Denetim kesildi. Sonraki kontroller NOT RUN.", file=sys.stderr)
        raise
