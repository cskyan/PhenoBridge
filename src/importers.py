"""PhenoBridge importers for biomedical GraphML and PrimeKG CSV exports."""

import re
from collections import Counter

import networkx as nx

from .graph import Edge, KnowledgeGraph
from .io import gene_id, hpo_id, provenance, read_table


def import_graphml(path):
    """Read node_type and relation attributes, with identifier-based defaults."""
    graph = nx.read_graphml(path)
    node_defaults = graph.graph.get("node_default", {})
    edge_defaults = graph.graph.get("edge_default", {})
    prefixes = {
        "HP:": "phenotype",
        "GO:": "go",
        "GENE:": "gene",
        "DISEASE:": "disease",
        "PATHWAY:": "pathway",
    }
    nodes, canonical = {}, {}
    for raw, attributes in graph.nodes(data=True):
        attributes = {**node_defaults, **attributes}
        kind = attributes.get("node_type")
        if not kind:
            kind = next(
                (value for prefix, value in prefixes.items() if raw.startswith(prefix)), None
            )
        if not kind:
            if ":" in raw:
                raise ValueError(f"GraphML node {raw!r} needs an explicit node_type")
            kind = "gene"
        node = gene_id(raw) if kind == "gene" else hpo_id(raw) if kind == "phenotype" else raw
        if node in canonical:
            raise ValueError(f"GraphML identifiers collide after normalization: {node}")
        nodes[raw] = (node, kind)
        canonical[node] = kind
    edges = []
    for source, target, attributes in graph.edges(data=True):
        (s, st), (t, tt) = nodes[source], nodes[target]
        if not graph.is_directed() and (st, s) > (tt, t):
            s, t, st, tt = t, s, tt, st
        relation = {**edge_defaults, **attributes}.get("relation", f"{st}_{tt}")
        edges.append(Edge(s, str(relation), t))
    return KnowledgeGraph(
        canonical,
        edges,
        {
            "adapter": "PhenoBridge GraphML",
            "sources": [provenance(path)],
            "directed": graph.is_directed(),
            "inference_policy": "Missing types use recognized ID prefixes or bare gene symbols; "
            "missing relations use endpoint types.",
        },
    )


def import_primekg(path, mapping_path=None):
    """Filter PrimeKG; non-HPO phenotype identifiers need an explicit mapping."""
    mapping = {}
    if mapping_path:
        for row in read_table(mapping_path, ["raw_type", "raw_id", "node_id", "node_type"]):
            key = (row["raw_type"], row["raw_id"])
            value = (row["node_id"], row["node_type"])
            if key in mapping and mapping[key] != value:
                raise ValueError(f"Ambiguous node mapping for {key}")
            mapping[key] = value
    go_types = {"biological_process", "molecular_function", "cellular_component"}
    allowed_raw = {"gene/protein", "effect/phenotype", "phenotype", "disease", "pathway"} | go_types

    def endpoint(row, side):
        kind, raw = row[f"{side}_type"], row[f"{side}_id"]
        if kind not in allowed_raw:
            return None
        key = (kind, raw)
        if key in mapping:
            return mapping[key]
        source = row.get(f"{side}_source", "").upper()
        name = row.get(f"{side}_name", "")
        if kind == "gene/protein":
            return gene_id(name), "gene"
        if kind in {"effect/phenotype", "phenotype"}:
            if re.fullmatch(r"HP:\d{7}", raw):
                return hpo_id(raw), "phenotype"
            if source in {"HPO", "HP"} and raw.isdigit() and len(raw) <= 7:
                return hpo_id(f"HP:{int(raw):07d}"), "phenotype"
            return None  # Never relabel a UMLS/MONDO/MeSH phenotype as an HPO term.
        if kind in go_types:
            if re.fullmatch(r"GO:\d{7}", raw):
                return raw, "go"
            if raw.isdigit() and len(raw) <= 7:
                return f"GO:{int(raw):07d}", "go"
            raise ValueError(f"Invalid GO ID: {raw!r}")
        if not raw:
            raise ValueError("PrimeKG endpoint has an empty ID")
        return f"{kind.upper()}:{source or 'PRIMEKG'}:{raw}", kind

    nodes, edges, stats = {}, [], Counter()
    required = ["x_type", "x_id", "y_type", "y_id", "relation"]
    for row in read_table(path, required, delimiter=","):
        stats["input_rows"] += 1
        if row["x_type"] not in allowed_raw or row["y_type"] not in allowed_raw:
            stats["excluded_entity_rows"] += 1
            continue
        source, target = endpoint(row, "x"), endpoint(row, "y")
        if source is None or target is None:
            stats["unmapped_phenotype_rows"] += 1
            continue
        for node, kind in (source, target):
            if node in nodes and nodes[node] != kind:
                raise ValueError(f"Conflicting node type: {node}")
            nodes[node] = kind
        edges.append(Edge(source[0], row["relation"], target[0]))
        stats["retained_rows"] += 1
    sources = [provenance(path)] + ([provenance(mapping_path)] if mapping_path else [])
    return KnowledgeGraph(
        nodes, edges, {"adapter": "PrimeKG CSV", "sources": sources, "import_counts": dict(stats)}
    )
