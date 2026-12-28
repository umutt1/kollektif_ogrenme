"""İP4 için sabit kaynaklar, ortak soru biçimi ve kalite denetimleri."""
import ast
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import unicodedata
import urllib.request

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TOPICS = ("physics", "gain")
QUOTAS = {"test": 250, "validation": 200, "train": 2000}
COUNTS = {"train": 29837, "validation": 4475, "test": 2985}
LETTERS = "ABCDE"
SEED = 42
VERSION = "mathqa-ip4-v1"
REPO = "regisss/math_qa"
REV = "6c6c4f5ba5e2ea5ea85ce52317f92479c8795a7f"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_HASH = {
    "train": "8146b523b449005644a9b2ec35806483f47fb4a10dcc4db2606b736d8135a9cb",
    "validation": "0a454ab2c9471bd7b3da4db03435d62e9d757f8fe6fed6dc267b0444e82ac855",
    "test": "ef414607c139c755658244f86c069ec624e64107fd3b010d8f80817506936ff7",
}
TOKEN_HASH = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
}
INSTRUCTION = "Choose one option. Reply with its letter, a vertical bar, and the option text."


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def download(url, path, checksum):
    """Doğrulanmış yerel kopyayı koru. Yarım dosyayı sonraki koşuda kullanma."""
    if path.exists():
        if sha(path) != checksum:
            raise ValueError(f"Beklenmeyen yerel dosya özeti: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if sha(tmp) != checksum:
                raise ValueError(f"İndirilen dosyanın SHA-256 değeri farklı: {path.name}")
            os.replace(tmp, path)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            tmp.unlink(missing_ok=True)


def raw_rows():
    for split, count in COUNTS.items():
        name = f"{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{name}"
        download(url, RAW / name, DATA_HASH[split])
        table = pq.read_table(RAW / name)
        if len(table) != count:
            raise ValueError(f"Beklenmeyen kayıt sayısı: {split}")
        for index, row in enumerate(table.to_pylist()):
            yield f"mq-{split}-{index:05d}", split, index, row


def get_tokenizer():
    from transformers import AutoTokenizer

    folder = RAW / "qwen"
    for name, checksum in TOKEN_HASH.items():
        url = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REV}/{name}"
        download(url, folder / name, checksum)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    context = json.loads((folder / "config.json").read_text())["max_position_embeddings"]
    return tokenizer, context


def spaces(value):
    return " ".join((value or "").split())


def norm(value):
    return spaces(unicodedata.normalize("NFKC", value).casefold())


def question_key(text):
    # Yalnız karşılaştırma anahtarı. Özgün metin ve ondalık sayılar korunur.
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3}\b)", "", norm(text))
    text = re.sub(r"(?<=[a-z])\s*-\s*(?=[a-z])", " ", text)
    text = re.sub(r"\b(?:percent|percentage)\b", "%", text)
    parts = re.findall(r"\d+(?:\.\d+)?|[a-z]+|[+*/=<>%$−-]", text)
    return "".join(parts)


def options(field):
    """Virgüllü sayıları koru. Kaynaktaki metin ve liste gösterimlerini ayrıştır."""
    text = spaces(field)
    if text.startswith("["):
        try:
            values = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return []
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            return []
        text = " , ".join(values)
    parts = re.split(r"(?:^|,\s*)([a-e])\s*\)\s*", text, flags=re.I)
    if parts[0] or "".join(parts[1::2]).upper() != LETTERS:
        return []
    values = []
    for label, part in zip(LETTERS, parts[2::2], strict=True):
        repeated = re.match(r"^([a-e])\s*\)\s*", part, re.I)
        if repeated:
            if repeated[1].upper() != label:
                return []
            part = part[repeated.end():]
        values.append(spaces(part))
    return values


def prompt(question, choices):
    items = [f"{letter}) {text}" for letter, text in zip(LETTERS, choices, strict=True)]
    return [{"role": "user", "content": "\n".join([INSTRUCTION, question, *items])}]


# Yalnızca veri kaynağının sınırlı aritmetik gösterimini çöz. Python kodu çalıştırılmaz.
OPS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
       "divide": operator.truediv, "inverse": lambda x: 1 / x, "sqrt": math.sqrt}


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and re.fullmatch(r"const_\d+(?:_\d+)?", node.id):
        return float(node.id[6:].replace("_", "."))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        return OPS[node.func.id](*(arithmetic(arg) for arg in node.args))
    raise ValueError("Desteklenmeyen formül")


def number(choice):
    # Türkçeye çeviri veya otomatik birim dönüşümü yok.
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm(choice))
    match = re.fullmatch(
        r"(?:rs\s*\.?|\$)?\s*(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?\s*"
        r"(%|kmph|km\s*/\s*hr|km|m|miles?|meters?|metres?|cm|kg|mph|mps|days?|hours?|"
        r"hrs?|mins?|minutes?|seconds?|secs?|years?|litres?|liters?|rupees?)?\.?", text)
    if not match or match[2] == "0":
        return None
    divisor = int(match[2] or 1)
    if not divisor:
        return None
    return float(match[1]) / divisor, match[3] or ""


def formula_check(formula, choices, correct):
    """Formül ile şıkların uyumu, problemin bağımsız matematiksel kanıtı değildir."""
    try:
        tree = ast.parse(re.sub(r"const_(\d+)\.(\d+)", r"const_\1_\2", formula), mode="eval")
        result = arithmetic(tree.body)
    except (SyntaxError, KeyError, TypeError, ValueError, ArithmeticError):
        return "unsupported"
    values = [number(x) for x in choices]
    if not math.isfinite(result) or len({v[1] for v in values if v}) != 1:
        return "unsupported"
    matches = [i for i, value in enumerate(values)
               if value and math.isclose(result, value[0], rel_tol=0.001, abs_tol=0.005)]
    if len(matches) == 1:
        return "agree" if matches[0] == correct else "other_choice"
    if not matches and all(values):
        # Yaklaşık verilmiş bir sonucu kesin uyumdan ayrı say.
        approx = [i for i, value in enumerate(values)
                  if math.isclose(result, value[0], rel_tol=0.005, abs_tol=0.05)]
        if approx == [correct]:
            return "approximate"
        return "no_match"
    return "inconclusive"


TOPIC_CLUES = {
    "physics": re.compile(
        r"\b(?:hours?|minutes?|seconds?|days?|speed\w*|work\w*|job|trains?|pipes?|km\w*|"
        r"miles?|[kh]rs?|mph|mps|rate|travel\w*|weeks?|clock|tank|boat|flow\w*|"
        r"distance|walk\w*|swim\w*|cycl\w*|running|car|bus|driv\w*|tap|stream|"
        r"sec|min|journey|cistern|pump\w*|water|efficiency|motion|pacing|velocity)\b"),
    "gain": re.compile(
        r"%|\$|\b(?:profit\w*|loss\w*|gain\w*|percent\w*|interest|discount\w*|price\w*|"
        r"sell\w*|sold|cost\w*|bought|money|rs|rupees|income\w*|dollars?|salary|pay\w*|"
        r"sales|invest\w*|purchased?|revenue|retail|commission|savings?)\b"),
}
ANSWER_HINT = re.compile(r"\b(?:ans(?:wer)?|option|choice)\s*(?:(?:is|option)\b\s*)?[:=(.\s]*([a-e])\b")
BAD_TEXT = re.compile(r"�|<\||\|>|\x00|â€|Ã©|\b(?:answer\s*key|correct answer\s*:)")
VALID_TOPICS = {"gain", "geometry", "general", "physics", "probability", "other"}


def inspect(row):
    """Tüm kusurları işaretle. Birincil eleme nedeni listedeki ilk bulgudur."""
    question = spaces(row["Problem"])
    topic = row["category"]
    key = spaces(row["correct"]).upper()
    choices = options(row["options"])
    problems = []
    if not question:
        problems.append("empty_question")
    if not key:
        problems.append("empty_key")
    elif key not in set(LETTERS):
        problems.append("invalid_key")
    if topic not in VALID_TOPICS:
        problems.append("unknown_topic")
    if len(choices) != 5 or not all(choices):
        problems.append("bad_options")
    elif len({number(x) or norm(x) for x in choices}) < 5:
        problems.append("duplicate_options")
    combined = " ".join([question, *choices])
    if (len(question.split()) < 4 or BAD_TEXT.search(combined)
            or ANSWER_HINT.search(norm(question)) or "|" in combined):
        problems.append("malformed")
    if "1623 % stock" in question and "16 2 / 3 %" in (row["Rationale"] or ""):
        problems.append("malformed")
    if topic in TOPICS and not TOPIC_CLUES[topic].search(norm(question)):
        problems.append("unclear_topic")
    hints = ANSWER_HINT.findall(norm(row["Rationale"] or ""))
    if hints and hints[-1].upper() != key:
        problems.append("rationale_key")
    status = "unparsed"
    if len(choices) == 5 and key in set(LETTERS):
        status = formula_check(row["annotated_formula"] or "", choices, LETTERS.index(key))
        if status == "other_choice":
            problems.append("formula_conflict")
        elif status == "no_match":
            problems.append("formula_no_match")
    return question, choices, key, status, problems
