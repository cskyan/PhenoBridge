"""Portable text formats and file provenance."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(path):
    return {"file": Path(path).name, "sha256": sha256_file(path)}


def read_table(path, required=(), delimiter="\t"):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"{path}: required columns are {list(required)}")
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line}: malformed table row")
            yield {key: value.strip() for key, value in row.items()}


def write_table(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hpo_id(term):
    term = term.strip().upper()
    if not re.fullmatch(r"HP:\d{7}", term):
        raise ValueError(f"Invalid HPO identifier: {term!r}; expected HP:0000000")
    return term


def gene_id(symbol):
    symbol = symbol.strip()
    if symbol.upper().startswith("GENE:"):
        symbol = symbol[5:]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", symbol):
        raise ValueError(f"Invalid gene symbol: {symbol!r}; use a standardized symbol")
    return "GENE:" + symbol.upper()


def split_values(text):
    return tuple(dict.fromkeys(v for v in re.split(r"[,;\s]+", text.strip()) if v))


@dataclass(frozen=True)
class Case:
    case_id: str
    hpo_terms: tuple[str, ...]
    causal_genes: tuple[str, ...]


def read_cases(path):
    """Read PhenoBridge case tables with canonical or ID/Gene/Phenotype headers."""
    cases, seen = [], set()
    for row in read_table(path):
        if {"case_id", "hpo_terms", "causal_genes"} <= row.keys():
            cid, terms, genes = row["case_id"], row["hpo_terms"], row["causal_genes"]
        elif {"ID", "Gene", "Phenotype"} <= row.keys():
            cid, terms, genes = row["ID"], row["Phenotype"], row["Gene"]
        else:
            raise ValueError(
                "Cases need case_id/hpo_terms/causal_genes or ID/Phenotype/Gene columns"
            )
        if not cid or cid in seen:
            raise ValueError(f"Empty or duplicate case_id: {cid!r}")
        seen.add(cid)
        cases.append(
            Case(
                cid,
                tuple(hpo_id(t) for t in split_values(terms)),
                tuple(gene_id(g) for g in split_values(genes)),
            )
        )
    if not cases:
        raise ValueError("Case table is empty")
    return cases


def read_candidates(path):
    if path is None:
        return None
    result = tuple(
        dict.fromkeys(
            gene_id(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()
        )
    )
    if not result:
        raise ValueError("Candidate gene file is empty")
    return result
