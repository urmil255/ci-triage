"""JSONL dataset helpers.

One record per failed job:
    id, repo, run_id, attempt, job_id, job_name, workflow, head_sha, event, job_url,
    rerun_outcome   "success" | "failure" | null   (what happened when the same commit was rerun)
    label           "flaky" | "real" | "infra"
    label_source    "rerun" (silver, from rerun outcome) | "rules" (regex guess) | "human" | "ai" (practice labels, never used for results)
    split           "train" | "eval" | "repeat" | "dev"   (by run, so one run never lands in both)
    log_path        path relative to the dataset file, or an inline "log" field
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON ({exc.msg})") from exc
    return records


def write_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_for(repo: str, run_id: int | str, eval_pct: int = 20) -> str:
    bucket = int(hashlib.sha1(f"{repo}#{run_id}".encode()).hexdigest(), 16) % 100
    return "eval" if bucket < eval_pct else "train"


def read_log(record: dict, base_dir: str | Path) -> str:
    if "log" in record:
        return record["log"]
    return (Path(base_dir) / record["log_path"]).read_text(encoding="utf-8", errors="replace")
