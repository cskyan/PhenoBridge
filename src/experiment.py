"""Prepare supplied cohorts and execute a shared-graph, held-out experiment."""

import csv
import json
import logging
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import Config
from .evaluation import (
    apply_selection,
    cohort_qc,
    evaluate,
    save_cases,
    save_evaluation,
    select_alpha,
)
from .graph import KnowledgeGraph
from .importers import import_graphml
from .io import hpo_id, provenance, read_cases, sha256_file, write_json, write_table
from .scoring import Ranker

LOGGER = logging.getLogger(__name__)


def _empty_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory must be empty: {path}")
    return path


def _cohort_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"Invalid cohort name: {name!r}")
    return name


def _profile(case):
    return tuple(sorted(case.hpo_terms)), tuple(sorted(case.causal_genes))


def _grouped_split(cases, fraction, seed):
    """Keep identical phenotype/label profiles together during validation selection."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be in (0, 1)")
    groups = defaultdict(list)
    for case in cases:
        groups[_profile(case)].append(case)
    if len(groups) < 2:
        raise ValueError("Validation split requires at least two distinct case profiles")
    groups = list(groups.values())
    order = np.random.default_rng(seed).permutation(len(groups))
    target = max(1, min(len(cases) - 1, round(len(cases) * fraction)))
    chosen, count = set(), 0
    for i in order[:-1]:
        if count >= target:
            break
        chosen.add(int(i))
        count += len(groups[i])
    validation = [c for i, group in enumerate(groups) if i in chosen for c in group]
    test = [c for i, group in enumerate(groups) if i not in chosen for c in group]
    return validation, test


def _reference_audit(source_dir, graph, output):
    """Audit optional resource tables; derive scoring IC from the masked graph."""
    reference_path = source_dir / "global_HPO.csv"
    probability_path = source_dir / "hpo_probability_custom.csv"
    reference, probabilities, sources = set(), {}, []
    if reference_path.exists():
        with reference_path.open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.reader(stream), 1):
                if not row or not any(row):
                    continue
                if len(row) != 1:
                    raise ValueError(f"HPO reference line {line} needs exactly one column")
                if line == 1 and row[0].strip().lower() in {"hpo", "hpo_id", "hpo_terms"}:
                    continue
                term = hpo_id(row[0])
                if term in reference:
                    raise ValueError(f"Duplicate reference HPO: {term}")
                reference.add(term)
        sources.append(provenance(reference_path))
    if probability_path.exists():
        from .io import read_table

        for row in read_table(probability_path, ["HPO", "PROBABILITY"], delimiter=","):
            term, value = hpo_id(row["HPO"]), float(row["PROBABILITY"])
            if not np.isfinite(value) or not 0 <= value <= 1 or term in probabilities:
                raise ValueError(f"Invalid or duplicate probability for {term}")
            probabilities[term] = value
        sources.append(provenance(probability_path))
    neighbors = {h: set() for h in graph.phenotypes}
    for edge in graph.edges:
        for h, g in ((edge.source, edge.target), (edge.target, edge.source)):
            if h in neighbors and graph.nodes[g] == "gene":
                neighbors[h].add(g)
    rows, mismatches = [], 0
    for term in sorted(set(neighbors) | reference | set(probabilities)):
        degree = len(neighbors.get(term, ()))
        p = degree / len(graph.genes) if term in neighbors else None
        supplied = probabilities.get(term)
        if (
            p is not None
            and supplied is not None
            and not np.isclose(p, supplied, rtol=1e-9, atol=1e-12)
        ):
            mismatches += 1
        rows.append(
            {
                "hpo_id": term,
                "in_graph": term in neighbors,
                "in_reference": term in reference,
                "gene_degree": degree if term in neighbors else "",
                "graph_probability": p if p is not None else "",
                "supplied_probability": supplied if supplied is not None else "",
            }
        )
    write_table(
        output / "hpo_statistics.tsv",
        rows,
        [
            "hpo_id",
            "in_graph",
            "in_reference",
            "gene_degree",
            "graph_probability",
            "supplied_probability",
        ],
    )
    return {
        "sources": sources,
        "reference_hpo_count": len(reference),
        "probability_hpo_count": len(probabilities),
        "reference_absent_from_graph": sorted(reference - set(neighbors)),
        "graph_absent_from_reference": sorted(set(neighbors) - reference) if reference else [],
        "probability_differences_from_source_graph": mismatches,
        "scoring_policy": "IC is recomputed from the fixed masked graph; supplied probabilities are audited only",
    }


def prepare_data(
    source_dir,
    output_dir,
    graphml=None,
    cohort_paths=None,
    validation_cohort="DDD",
    validation_fraction=0.2,
    seed=42,
    validation_path=None,
):
    source_dir, output = Path(source_dir), _empty_output(output_dir)
    if graphml is None:
        choices = sorted(source_dir.glob("*.graphml"))
        if len(choices) != 1:
            raise ValueError(
                "Provide --graphml when the source directory does not contain exactly one GraphML file"
            )
        graphml = choices[0]
    paths = (
        {
            _cohort_name(p.name.removesuffix(".dataset.tsv")): p
            for p in sorted(source_dir.glob("*.dataset.tsv"))
        }
        if cohort_paths is None
        else {_cohort_name(n): Path(p) for n, p in cohort_paths.items()}
    )
    if not paths:
        raise ValueError("No cohorts found; provide *.dataset.tsv tables or --cohort NAME=PATH")
    LOGGER.info("Importing supplied GraphML")
    graph = import_graphml(graphml)
    cohorts, original, excluded, qc = {}, [], {}, []
    source_info = {"graph": provenance(graphml), "cohorts": {}}
    for name, path in paths.items():
        raw = read_cases(path)
        cases = [replace(c, case_id=f"{name}:{c.case_id}") for c in raw]
        original.extend(cases)
        retained, removed = cohort_qc(cases, graph)
        cohorts[name], excluded[name] = retained, removed
        source_info["cohorts"][name] = provenance(path)
        reasons = {r["case_id"]: r["reason"] for r in removed}
        for case in cases:
            qc.append(
                {
                    "cohort": name,
                    "case_id": case.case_id,
                    "status": reasons.get(case.case_id, "retained"),
                    "split": "excluded",
                    "hpo_count": len(case.hpo_terms),
                    "known_hpo_count": sum(h in graph.nodes for h in case.hpo_terms),
                    "unknown_hpo": ",".join(h for h in case.hpo_terms if h not in graph.nodes),
                    "absent_causal_genes": ",".join(
                        g[5:] for g in case.causal_genes if g not in graph.nodes
                    ),
                }
            )
        LOGGER.info(
            "%s: %d supplied, %d retained, %d excluded",
            name,
            len(cases),
            len(retained),
            len(removed),
        )
    if validation_path:
        if "validation" in paths:
            raise ValueError(
                "Cohort name 'validation' is reserved when using a separate validation table"
            )
        validation_raw = [
            replace(c, case_id=f"validation:{c.case_id}") for c in read_cases(validation_path)
        ]
        validation, validation_excluded = cohort_qc(validation_raw, graph)
        original.extend(validation_raw)
        source_info["validation"] = provenance(validation_path)
        validation_policy = "separately supplied validation cohort"
        held_out = cohorts
    else:
        if validation_cohort not in cohorts:
            raise ValueError(
                f"Validation cohort {validation_cohort!r} is absent; provide --validation-cohort or --validation"
            )
        validation, test = _grouped_split(cohorts[validation_cohort], validation_fraction, seed)
        held_out = {**cohorts, validation_cohort: test}
        validation_excluded = []
        validation_policy = (
            f"seeded profile-group split of {validation_cohort}; fraction={validation_fraction}"
        )
    # Identical profiles in another cohort must not leak into alpha selection.
    test_profiles = {_profile(c) for cases in held_out.values() for c in cases}
    overlap = [c for c in validation if _profile(c) in test_profiles]
    if overlap:
        if validation_path:
            raise ValueError("Supplied validation profiles overlap test cohorts")
        overlap_ids = {c.case_id for c in overlap}
        validation = [c for c in validation if c.case_id not in overlap_ids]
        held_out[validation_cohort] += overlap
        if not validation:
            raise ValueError("No independent validation profiles remain")
    validation_ids = {c.case_id for c in validation}
    test_ids = {c.case_id for cases in held_out.values() for c in cases}
    for row in qc:
        if row["case_id"] in validation_ids:
            row["split"] = "validation"
        elif row["case_id"] in test_ids:
            row["split"] = "test"
    audit = _reference_audit(source_dir, graph, output)
    masked = graph.mask_cases(original)
    masked.metadata["masking"]["cohort_sources"] = list(source_info["cohorts"].values())
    if validation_path:
        masked.metadata["masking"]["cohort_sources"].append(source_info["validation"])
    masked.save(output / "graph")
    save_cases(output / "validation.tsv", validation)
    for name, cases in cohorts.items():
        save_cases(output / "cohorts" / f"{name}.tsv", cases)
    for name, cases in held_out.items():
        save_cases(output / "test" / f"{name}.tsv", cases)
    write_table(
        output / "qc.tsv",
        qc,
        [
            "cohort",
            "case_id",
            "status",
            "split",
            "hpo_count",
            "known_hpo_count",
            "unknown_hpo",
            "absent_causal_genes",
        ],
    )
    files = [p for p in output.rglob("*") if p.is_file()]
    manifest = {
        "format_version": 1,
        "sources": source_info,
        "source_graph": graph.summary(),
        "graph": masked.summary(),
        "missing_node_types": sorted(
            {"gene", "phenotype", "disease", "pathway", "go"} - set(graph.nodes.values())
        ),
        "masking": masked.metadata["masking"],
        "hpo_resources": audit,
        "validation": {
            "path": "validation.tsv",
            "n_cases": len(validation),
            "policy": validation_policy,
            "seed": seed,
            "excluded_cases": validation_excluded,
        },
        "cohorts": {
            n: {
                "supplied_cases": len(cohorts[n]) + len(excluded[n]),
                "retained_cases": len(cohorts[n]),
                "excluded_cases": excluded[n],
                "test_cases": len(held_out[n]),
                "test_path": f"test/{n}.tsv",
            }
            for n in cohorts
        },
        "file_sha256": {p.relative_to(output).as_posix(): sha256_file(p) for p in files},
    }
    write_json(output / "preparation.json", manifest)
    return manifest


def load_prepared(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "preparation.json").read_text(encoding="utf-8"))
    for name, expected in manifest["file_sha256"].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or sha256_file(path) != expected:
            raise ValueError(f"Prepared data changed: {name}; prepare a new directory")
    graph = KnowledgeGraph.load(directory / "graph")
    if graph.fingerprint() != manifest["graph"]["sha256"]:
        raise ValueError("Prepared graph fingerprint differs")
    validation = read_cases(directory / manifest["validation"]["path"])
    cohorts = {
        name: read_cases(directory / info["test_path"])
        for name, info in manifest["cohorts"].items()
    }
    return graph, validation, cohorts, manifest


def run_experiment(
    prepared_dir,
    output_dir,
    config=None,
    resume=False,
    alphas=(0, 0.25, 0.5, 0.75, 1),
    thresholds=(1, 5, 10, 20, 30),
):
    from .training import train

    config = config or Config()
    output = Path(output_dir) if resume else _empty_output(output_dir)
    graph, validation, cohorts, prepared = load_prepared(prepared_dir)
    if any(not 0 <= a <= 1 for a in alphas) or not alphas:
        raise ValueError("Alpha grid must be nonempty with values in [0, 1]")
    if not thresholds or any(type(k) is not int or k < 1 for k in thresholds):
        raise ValueError("Top-k thresholds must be positive integers")
    output.mkdir(parents=True, exist_ok=True)
    specification = {
        "prepared_sha256": sha256_file(Path(prepared_dir) / "preparation.json"),
        "config": config.to_dict(),
        "alphas": list(alphas),
        "top_k": list(thresholds),
    }
    spec_path = output / "experiment.json"
    if resume:
        if (
            not spec_path.exists()
            or json.loads(spec_path.read_text(encoding="utf-8")) != specification
        ):
            raise ValueError("Resume experiment inputs or settings differ")
    else:
        write_json(spec_path, specification)
    model_dir = output / "model"
    if resume and (model_dir / "manifest.json").exists():
        saved = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        if saved["config"] != config.to_dict() or saved["graph_sha256"] != graph.fingerprint():
            raise ValueError("Existing model belongs to a different experiment")
        LOGGER.info("Using completed training artifact")
    else:
        train(
            graph, config, model_dir, resume=resume and (model_dir / "training_state.pt").exists()
        )
    ranker = Ranker.from_run(graph, model_dir)
    path_cache = model_dir / "path_cache.npz"
    if not path_cache.exists():
        all_cases = validation + [c for cases in cohorts.values() for c in cases]
        terms = {h for c in all_cases for h in c.hpo_terms if graph.nodes.get(h) == "phenotype"}
        ranker.paths.precompute(terms, path_cache)
    LOGGER.info("Selecting alpha using %d independent validation cases", len(validation))
    selection = select_alpha(ranker, validation, alphas=alphas)
    write_json(output / "alpha.json", selection)
    apply_selection(ranker, output / "alpha.json")
    summaries, reports = [], {}
    for name, cases in cohorts.items():
        LOGGER.info("Evaluating %s (%d held-out cases)", name, len(cases))
        report, records = evaluate(ranker, cases, thresholds=thresholds)
        report["cohort"] = name
        report["preparation"] = prepared["cohorts"][name]
        report["excluded_cases"] = [
            *prepared["cohorts"][name]["excluded_cases"],
            *report["excluded_cases"],
        ]
        report["supplied_cases"] = prepared["cohorts"][name]["supplied_cases"]
        report["validation_cases_from_cohort"] = prepared["cohorts"][name]["retained_cases"] - len(
            cases
        )
        report["model_embeddings_sha256"] = ranker.manifest["embeddings_sha256"]
        save_evaluation(output / "evaluation" / name, report, records)
        reports[name] = report
        for method, values in report["methods"].items():
            summaries.append(
                {
                    "cohort": name,
                    "method": method,
                    "n_cases": values["n_cases"],
                    "mrr": values["mrr"],
                    **{f"top_{k}": values["top_k"][str(k)]["percent"] for k in thresholds},
                }
            )
    write_table(
        output / "summary.tsv",
        summaries,
        ["cohort", "method", "n_cases", "mrr", *[f"top_{k}" for k in thresholds]],
    )
    result = {
        "graph_sha256": graph.fingerprint(),
        "alpha": selection["alpha"],
        "validation_cases": len(validation),
        "cohorts": reports,
        "summary": "summary.tsv",
    }
    write_json(output / "results.json", result)
    return result
