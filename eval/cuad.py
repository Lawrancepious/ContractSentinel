"""Download and parse CUAD v1 (The Atticus Project, CC BY 4.0).

CUAD is distributed in SQuAD format: one context per contract and one question
per clause category, whose answers are the expert-highlighted spans.
"""

from __future__ import annotations

import json
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

DATA_URL = "https://github.com/The-Atticus-Project/cuad/raw/main/data.zip"
SPLIT_FILES = {"test": "test.json", "all": "CUADv1.json"}
_CATEGORY = re.compile(r'related to "(.+?)" that should be reviewed')


@dataclass
class GoldSpan:
    start: int
    end: int
    text: str


@dataclass
class CuadContract:
    title: str
    text: str
    gold: dict[str, list[GoldSpan]] = field(default_factory=dict)


def ensure_data(data_dir: Path) -> Path:
    """Download and unzip CUAD into ``data_dir/cuad`` if it is not there yet."""
    target = data_dir / "cuad"
    if all((target / f).exists() for f in SPLIT_FILES.values()):
        return target
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "data.zip"
    if not archive.exists():
        print(f"Downloading CUAD from {DATA_URL} ...")
        with urllib.request.urlopen(DATA_URL, timeout=120) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
    with zipfile.ZipFile(archive) as z:
        for name in SPLIT_FILES.values():
            z.extract(name, target)
    return target


def load_cuad(data_dir: Path, split: str = "test") -> list[CuadContract]:
    path = ensure_data(data_dir) / SPLIT_FILES[split]
    raw = json.loads(path.read_text(encoding="utf-8"))
    contracts: list[CuadContract] = []
    for doc in raw["data"]:
        para = doc["paragraphs"][0]
        text = para["context"]
        gold: dict[str, list[GoldSpan]] = {}
        for qa in para["qas"]:
            m = _CATEGORY.search(qa["question"])
            if not m:
                continue
            spans = [
                GoldSpan(a["answer_start"], a["answer_start"] + len(a["text"]), a["text"])
                for a in qa["answers"]
            ]
            gold[m.group(1)] = spans
        contracts.append(CuadContract(title=doc["title"], text=text, gold=gold))
    return contracts
