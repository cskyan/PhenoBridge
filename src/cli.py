"""CLI with explicit graph preparation, training, inference, and held-out evaluation."""

import argparse
import json
import logging
from pathlib import Path

from . import __version__
from .config import Config
from .evaluation import (
    apply_selection,
    evaluate,
    save_cases,
    save_evaluation,
    select_alpha,
    split_cases,
)
from .graph import KnowledgeGraph, merge_graphs
from .importers import import_graphml, import_primekg
from .io import provenance, read_candidates, read_cases, write_json
from .scoring import PathBudgetExceeded, Ranker, save_ranking


def parser():
    root = argparse.ArgumentParser(description="PhenoBridge phenotype-driven gene prioritization")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "prepare", help="Import supplied data, apply QC, split cohorts, and mask labels"
    )
    p.add_argument("--source", default="data/source")
    p.add_argument("--graphml")
    p.add_argument("--cohort", action="append", default=[], metavar="NAME=TSV")
    p.add_argument(
        "--validation", help="Separate validation table; otherwise split the validation cohort"
    )
    p.add_argument("--validation-cohort", default="DDD")
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="data/prepared")
    p = commands.add_parser(
        "experiment", help="Train, select alpha, and evaluate all prepared test cohorts"
    )
    p.add_argument("--prepared", default="data/prepared")
    p.add_argument("--config")
    p.add_argument("--output", default="runs/experiment")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--alphas", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1])
    p.add_argument("--top-k", nargs="+", type=int, default=[1, 5, 10, 20, 30])
    p = commands.add_parser("import-graphml", help="Import a biomedical knowledge graph in GraphML")
    p.add_argument("--graphml", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("import-primekg", help="Filter and harmonize a PrimeKG CSV")
    p.add_argument("--csv", required=True)
    p.add_argument("--node-map", help="Explicit raw_type/raw_id -> node_id/node_type TSV")
    p.add_argument("--output", required=True)
    p = commands.add_parser("merge-graphs", help="Merge canonical graph directories before masking")
    p.add_argument("--graphs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser(
        "mask-graph", help="Remove all direct validation/test HPO-label associations"
    )
    p.add_argument("--graph", required=True)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("inspect", help="Report graph counts and fingerprint")
    p.add_argument("--graph", required=True)
    p = commands.add_parser("split-cases", help="Create disjoint validation/test tables")
    p.add_argument("--cases", required=True)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p = commands.add_parser("train", help="Train GAT and bilinear link prediction from graph only")
    p.add_argument("--graph", required=True)
    p.add_argument("--config")
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    for name, help_text in (
        ("rank", "Rank genes for a patient HPO set"),
        ("evaluate", "Evaluate full model, ablations, and external baseline outputs"),
        ("select-alpha", "Select alpha by MRR on validation cases only"),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--graph", required=True)
        p.add_argument("--model", required=True, help="Training output directory")
        p.add_argument(
            "--config", help="Optional explicit scoring config; otherwise use training manifest"
        )
        p.add_argument("--candidates", help="One gene symbol per line; default is all graph genes")
        p.add_argument("--output", required=True)
        if name != "select-alpha":
            p.add_argument(
                "--selection", help="Frozen alpha.json from the validation-only selector"
            )
        if name == "rank":
            p.add_argument("--hpo", nargs="+", required=True)
            p.add_argument("--top-k", type=int, default=100)
            p.add_argument("--strict-hpo", action="store_true")
            p.add_argument(
                "--variant", choices=["full", "similarity_only", "no_ic"], default="full"
            )
        else:
            p.add_argument("--cases", required=True)
        if name == "evaluate":
            p.add_argument(
                "--variants",
                nargs="+",
                choices=["full", "similarity_only", "no_ic"],
                default=["full", "similarity_only", "no_ic"],
            )
            p.add_argument("--top-k", type=int, nargs="+", default=[1, 5, 10, 20, 30])
            p.add_argument("--baseline", action="append", default=[], metavar="NAME=TSV")
        if name == "select-alpha":
            p.add_argument("--alphas", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1])
    return root


def _new_graph_output(path):
    directory = Path(path)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Graph output directory must be empty: {directory}")


def run(args):
    command = args.command
    if command == "prepare":
        from .experiment import prepare_data

        paths = {}
        for item in args.cohort:
            if "=" not in item:
                raise ValueError("--cohort requires NAME=TSV")
            name, path = item.split("=", 1)
            if not name or not path or name in paths:
                raise ValueError("Each cohort needs a unique name and a nonempty path")
            paths[name] = path
        return prepare_data(
            args.source,
            args.output,
            args.graphml,
            paths or None,
            args.validation_cohort,
            args.validation_fraction,
            args.seed,
            args.validation,
        )
    if command == "experiment":
        from .experiment import run_experiment

        return run_experiment(
            args.prepared,
            args.output,
            Config.load(args.config),
            args.resume,
            args.alphas,
            args.top_k,
        )
    if command in {"import-graphml", "import-primekg", "merge-graphs", "mask-graph"}:
        _new_graph_output(args.output)
        if command == "import-graphml":
            graph = import_graphml(args.graphml)
        elif command == "import-primekg":
            graph = import_primekg(args.csv, args.node_map)
        elif command == "merge-graphs":
            graph = merge_graphs([KnowledgeGraph.load(p) for p in args.graphs])
        else:
            cases = [c for path in args.cases for c in read_cases(path)]
            graph = KnowledgeGraph.load(args.graph).mask_cases(cases)
            graph.metadata["masking"]["cohort_sources"] = [provenance(p) for p in args.cases]
        graph.save(args.output)
        return graph.summary()
    if command == "inspect":
        graph = KnowledgeGraph.load(args.graph)
        return {**graph.summary(), "provenance": graph.metadata}
    if command == "split-cases":
        validation, test = split_cases(read_cases(args.cases), args.validation_fraction, args.seed)
        _new_graph_output(args.output)
        save_cases(Path(args.output) / "validation.tsv", validation)
        save_cases(Path(args.output) / "test.tsv", test)
        split_info = {
            "source": provenance(args.cases),
            "seed": args.seed,
            "validation_cases": len(validation),
            "test_cases": len(test),
        }
        write_json(Path(args.output) / "split.json", split_info)
        return split_info
    if command == "train":
        from .training import train

        return train(
            KnowledgeGraph.load(args.graph), Config.load(args.config), args.output, args.resume
        )
    graph = KnowledgeGraph.load(args.graph)
    candidates = read_candidates(args.candidates)
    if candidates is not None:
        missing = set(candidates) - set(graph.genes)
        if missing:
            raise ValueError(f"Candidate genes absent from graph: {sorted(missing)[:10]}")
    config = Config.load(args.config).scoring if args.config else None
    ranker = Ranker.from_run(graph, args.model, config)
    if getattr(args, "selection", None):
        apply_selection(ranker, args.selection, candidates)
    if command == "rank":
        rows, info = ranker.rank(args.hpo, candidates, args.top_k, args.variant, args.strict_hpo)
        if info["unknown_hpo"]:
            logging.warning("Ignored HPO terms absent from the graph: %s", info["unknown_hpo"])
        save_ranking(args.output, rows, info)
        return {"output": str(args.output), "ranked_genes": len(rows), **info}
    cases = read_cases(args.cases)
    if command == "select-alpha":
        selection = select_alpha(ranker, cases, candidates, args.alphas)
        selection["validation_source"] = provenance(args.cases)
        write_json(args.output, selection)
        return selection
    baselines = {}
    for value in args.baseline:
        if "=" not in value:
            raise ValueError("--baseline must use NAME=TSV")
        name, path = value.split("=", 1)
        if not name or not path or name in baselines:
            raise ValueError("Each baseline needs a distinct nonempty name and file")
        baselines[name] = path
    report, records = evaluate(ranker, cases, candidates, args.variants, args.top_k, baselines)
    report["cohort_source"] = provenance(args.cases)
    report["baseline_sources"] = {n: provenance(p) for n, p in baselines.items()}
    report["model_embeddings_sha256"] = ranker.manifest["embeddings_sha256"]
    save_evaluation(args.output, report, records)
    return report


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            logging.error('Training requires PyTorch. Install with: pip install -e ".[train]"')
            return 2
        raise
    except (ValueError, TypeError, KeyError, OSError, PathBudgetExceeded) as exc:
        logging.error("%s", exc)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0
