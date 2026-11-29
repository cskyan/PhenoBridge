"""Shared cohort QC, honest failure denominators, alpha selection, and ablations."""

import hashlib
import json
import logging
from dataclasses import asdict, replace

import numpy as np

from .config import ScoringConfig
from .io import gene_id, read_table, write_json, write_table
from .scoring import NoKnownPhenotypes


def candidate_fingerprint(genes):
    return hashlib.sha256("\n".join(sorted(set(genes))).encode()).hexdigest()


def normalize_candidates(graph, candidates):
    genes = sorted(set(gene_id(g) for g in candidates)) if candidates is not None else graph.genes
    if not genes:
        raise ValueError("Candidate gene set is empty")
    missing = set(genes) - set(graph.genes)
    if missing:
        raise ValueError(f"Candidate genes absent from graph: {sorted(missing)[:10]}")
    return genes


def cohort_qc(cases, graph):
    retained, excluded = [], []
    genes = set(graph.genes)
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs in evaluation cohort")
    for case in cases:
        reason = ""
        if not case.hpo_terms:
            reason = "missing_phenotype_annotations"
        elif not case.causal_genes:
            reason = "missing_causal_gene"
        elif not genes.intersection(case.causal_genes):
            reason = "causal_gene_absent_from_graph"
        if reason:
            excluded.append({"case_id": case.case_id, "reason": reason})
        else:
            retained.append(case)
    if not retained:
        raise ValueError("No evaluable cases remain after cohort QC")
    return retained, excluded


def best_rank(rows, causal_genes):
    hits = [r["rank"] for r in rows if r["node_id"] in causal_genes]
    return min(hits) if hits else None


def best_array_rank(genes, scores, causal_genes):
    """Rank causal genes under the same score/symbol ordering as full output."""
    positions = [i for i, gene in enumerate(genes) if gene in causal_genes]
    if not positions:
        return None
    best = min(positions, key=lambda i: (-scores[i], genes[i]))
    # genes are already in ascending canonical order, including the shared GENE: prefix.
    return int(
        1
        + np.count_nonzero(scores > scores[best])
        + np.count_nonzero(scores[:best] == scores[best])
    )


def component_scores(arrays, alpha, variant="full"):
    if variant == "similarity_only":
        return arrays["similarity_normalized"]
    if variant not in {"full", "no_ic"}:
        raise ValueError(f"Unknown ablation variant: {variant}")
    graph = arrays["graph_normalized" if variant == "full" else "graph_no_ic_normalized"]
    return alpha * arrays["similarity_normalized"] + (1 - alpha) * graph


def metrics(ranks, thresholds=(1, 5, 10, 20, 30)):
    if not ranks:
        raise ValueError("Cannot evaluate an empty cohort")
    if any(type(k) is not int or k < 1 for k in thresholds):
        raise ValueError("Top-k thresholds must be positive integers")
    n = len(ranks)
    return {
        "n_cases": n,
        "n_ranked": sum(r is not None for r in ranks),
        "mrr": sum(1 / r for r in ranks if r is not None) / n,
        "top_k": {
            str(k): {
                "recovered": sum(r is not None and r <= k for r in ranks),
                "fraction": sum(r is not None and r <= k for r in ranks) / n,
                "percent": 100 * sum(r is not None and r <= k for r in ranks) / n,
            }
            for k in sorted(set(thresholds))
        },
    }


def assert_masked(graph, cases):
    remaining = graph.direct_label_edges(cases)
    if remaining:
        raise ValueError(
            f"Found {len(remaining)} direct evaluation-label edges. Mask ALL validation/test "
            "cohorts together before training, then retrain and evaluate on that same graph."
        )


def load_baseline(path, candidates, case_ids):
    output = {}
    allowed = set(candidates)
    for row in read_table(path, ["case_id", "gene", "rank"]):
        cid, gene = row["case_id"], gene_id(row["gene"])
        if cid not in case_ids:
            raise ValueError(f"Baseline has an unknown case_id: {cid}")
        if gene not in allowed:
            raise ValueError(f"Baseline gene {gene} is outside the shared candidate set")
        try:
            rank = int(row["rank"])
        except ValueError as exc:
            raise ValueError("Baseline ranks must be positive integers") from exc
        if rank < 1:
            raise ValueError("Baseline ranks must be positive integers")
        output.setdefault(cid, []).append({"node_id": gene, "rank": rank})
    for cid, rows in output.items():
        ranks = sorted(r["rank"] for r in rows)
        if ranks != list(range(1, len(rows) + 1)) or len({r["node_id"] for r in rows}) != len(rows):
            raise ValueError(
                f"Baseline case {cid}: use unique genes and consecutive ranks starting at 1"
            )
    return output


def evaluate(
    ranker,
    cases,
    candidates=None,
    variants=("full", "similarity_only", "no_ic"),
    thresholds=(1, 5, 10, 20, 30),
    baselines=None,
):
    overlap = ranker.validation_case_ids.intersection(c.case_id for c in cases)
    if overlap:
        raise ValueError(
            f"Test cases overlap alpha-selection validation cases: {sorted(overlap)[:5]}"
        )
    assert_masked(ranker.graph, cases)
    retained, excluded = cohort_qc(cases, ranker.graph)
    candidates = normalize_candidates(ranker.graph, candidates)
    methods, records = {}, []
    if len(set(variants)) != len(variants) or not variants:
        raise ValueError("Provide one or more distinct evaluation variants")
    if set(variants) - {"full", "similarity_only", "no_ic"}:
        raise ValueError("Unknown evaluation variant")
    ranks_by_variant = {variant: [] for variant in variants}
    for i, case in enumerate(retained):
        try:
            arrays, info = ranker.component_arrays(
                case.hpo_terms, candidates, include_graph=set(variants) != {"similarity_only"}
            )
        except NoKnownPhenotypes:
            arrays, info = None, {"unknown_hpo": list(case.hpo_terms)}
        for variant in variants:
            if arrays is not None:
                rank = best_array_rank(
                    arrays["genes"],
                    component_scores(arrays, ranker.config.alpha, variant),
                    case.causal_genes,
                )
                status = "ranked" if rank is not None else "causal_gene_not_ranked"
            else:
                rank, status = None, "no_known_hpo"
            ranks_by_variant[variant].append(rank)
            records.append(
                {
                    "method": variant,
                    "case_id": case.case_id,
                    "causal_rank": rank if rank is not None else "",
                    "status": status,
                    "unknown_hpo": ",".join(info["unknown_hpo"]),
                }
            )
        if (i + 1) % 100 == 0 or i + 1 == len(retained):
            logging.info("Evaluated %d/%d cases", i + 1, len(retained))
    for variant in variants:
        methods[variant] = metrics(ranks_by_variant[variant], thresholds)
    for name, path in (baselines or {}).items():
        if name in methods:
            raise ValueError(f"Duplicate method name: {name}")
        output = load_baseline(path, candidates, {c.case_id for c in cases})
        ranks = []
        for case in retained:
            rank = best_rank(output.get(case.case_id, []), case.causal_genes)
            ranks.append(rank)
            records.append(
                {
                    "method": name,
                    "case_id": case.case_id,
                    "causal_rank": rank if rank is not None else "",
                    "status": "ranked" if rank is not None else "causal_gene_not_ranked",
                    "unknown_hpo": "",
                }
            )
        methods[name] = metrics(ranks, thresholds)
    report = {
        "input_cases": len(cases),
        "retained_cases": len(retained),
        "excluded_cases": excluded,
        "candidate_count": len(candidates),
        "candidate_sha256": candidate_fingerprint(candidates),
        "graph_sha256": ranker.graph_sha256,
        "scoring": asdict(ranker.config),
        "alpha_source": "validation_selection"
        if ranker.validation_case_ids
        else "configured_not_selected_in_this_run",
        "tie_policy": "score descending, gene symbol ascending",
        "failure_policy": "method failures remain in the common retained-case denominator",
        "methods": methods,
    }
    return report, records


def save_evaluation(directory, report, records):
    from pathlib import Path

    directory = Path(directory)
    write_json(directory / "metrics.json", report)
    write_table(
        directory / "case_ranks.tsv",
        records,
        ["method", "case_id", "causal_rank", "status", "unknown_hpo"],
    )
    write_table(directory / "excluded_cases.tsv", report["excluded_cases"], ["case_id", "reason"])
    summary = []
    for method, values in report["methods"].items():
        for k, value in values["top_k"].items():
            summary.append(
                {
                    "method": method,
                    "k": k,
                    "recovered": value["recovered"],
                    "n_cases": values["n_cases"],
                    "percent": value["percent"],
                    "mrr": values["mrr"],
                }
            )
    write_table(
        directory / "summary.tsv",
        summary,
        ["method", "k", "recovered", "n_cases", "percent", "mrr"],
    )


def select_alpha(ranker, validation_cases, candidates=None, alphas=(0, 0.25, 0.5, 0.75, 1)):
    assert_masked(ranker.graph, validation_cases)
    retained, excluded = cohort_qc(validation_cases, ranker.graph)
    candidates = normalize_candidates(ranker.graph, candidates)
    alphas = sorted(set(alphas))
    if not alphas or any(not 0 <= a <= 1 for a in alphas):
        raise ValueError("Alpha grid must be nonempty with values in [0, 1]")
    trial_ranks = {alpha: [] for alpha in alphas}
    for case in retained:
        try:
            arrays, _ = ranker.component_arrays(case.hpo_terms, candidates)
        except NoKnownPhenotypes:
            arrays = None
        for alpha in alphas:
            rank = (
                best_array_rank(arrays["genes"], component_scores(arrays, alpha), case.causal_genes)
                if arrays is not None
                else None
            )
            trial_ranks[alpha].append(rank)
    trials = [{"alpha": alpha, **metrics(trial_ranks[alpha])} for alpha in alphas]
    # Deterministic tie break: highest MRR, then smallest alpha.
    selected = max(trials, key=lambda x: (x["mrr"], -x["alpha"]))["alpha"]
    return {
        "alpha": selected,
        "objective": "validation MRR; ties choose smallest alpha",
        "trials": trials,
        "validation_case_ids": sorted(c.case_id for c in validation_cases),
        "excluded_cases": excluded,
        "graph_sha256": ranker.graph_sha256,
        "embeddings_sha256": ranker.manifest["embeddings_sha256"],
        "candidate_sha256": candidate_fingerprint(candidates),
        "scoring": asdict(replace(ranker.config, alpha=selected)),
    }


def apply_selection(ranker, path, candidates=None):
    with open(path, encoding="utf-8") as stream:
        selection = json.load(stream)
    if (
        selection["graph_sha256"] != ranker.graph_sha256
        or selection["embeddings_sha256"] != ranker.manifest["embeddings_sha256"]
    ):
        raise ValueError(
            "Alpha selection belongs to a different graph or trained embedding artifact"
        )
    genes = normalize_candidates(ranker.graph, candidates)
    if selection["candidate_sha256"] != candidate_fingerprint(genes):
        raise ValueError("Candidate set differs from the alpha-selection candidate set")
    desired = ScoringConfig(**selection["scoring"])
    if asdict(replace(ranker.config, alpha=desired.alpha)) != asdict(desired):
        raise ValueError("Scoring settings differ from those used for alpha selection")
    ranker.config = desired
    ranker.validation_case_ids = set(selection["validation_case_ids"])
    return ranker


def split_cases(cases, validation_fraction=0.2, seed=42):
    if len(cases) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("Splitting needs >=2 cases and 0 < validation_fraction < 1")
    order = np.random.default_rng(seed).permutation(len(cases))
    count = max(1, min(len(cases) - 1, round(len(cases) * validation_fraction)))
    selected = set(order[:count].tolist())
    return [c for i, c in enumerate(cases) if i in selected], [
        c for i, c in enumerate(cases) if i not in selected
    ]


def save_cases(path, cases):
    write_table(
        path,
        (
            {
                "case_id": c.case_id,
                "hpo_terms": ",".join(c.hpo_terms),
                "causal_genes": ",".join(g[5:] for g in c.causal_genes),
            }
            for c in cases
        ),
        ["case_id", "hpo_terms", "causal_genes"],
    )
