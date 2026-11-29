"""Typed graph storage shared by the encoder and the undirected HGT scorer."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .io import gene_id, hpo_id, read_table, write_json, write_table

NODE_TYPES = {"gene", "phenotype", "disease", "pathway", "go"}


@dataclass(frozen=True, order=True)
class Edge:
    source: str
    relation: str
    target: str


@dataclass
class KnowledgeGraph:
    nodes: dict[str, str]
    edges: list[Edge]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.nodes:
            raise ValueError("Graph must contain nodes")
        for node, kind in self.nodes.items():
            if kind not in NODE_TYPES or not node or any(c.isspace() for c in node):
                raise ValueError(f"Invalid node/type: {node!r}/{kind!r}")
            if kind == "gene" and gene_id(node) != node:
                raise ValueError(f"Gene IDs must be canonical GENE:SYMBOL: {node}")
            if kind == "phenotype" and hpo_id(node) != node:
                raise ValueError(f"Phenotypes must use HPO IDs: {node}")
            if kind == "go" and (
                not node.startswith("GO:") or len(node) != 10 or not node[3:].isdigit()
            ):
                raise ValueError(f"GO nodes must use GO:0000000 IDs: {node}")
        for edge in self.edges:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError(f"Edge references an unknown node: {edge}")
            if not edge.relation or any(c.isspace() for c in edge.relation):
                raise ValueError(f"Invalid relation: {edge.relation!r}")
        self.nodes = dict(sorted(self.nodes.items()))
        self.edges = sorted(set(self.edges))

    @property
    def genes(self):
        return [n for n, t in self.nodes.items() if t == "gene"]

    @property
    def phenotypes(self):
        return [n for n, t in self.nodes.items() if t == "phenotype"]

    def fingerprint(self):
        h = hashlib.sha256()
        for n, t in self.nodes.items():
            h.update(json.dumps([n, t], separators=(",", ":")).encode())
            h.update(b"\n")
        for e in self.edges:
            h.update(json.dumps([e.source, e.relation, e.target], separators=(",", ":")).encode())
            h.update(b"\n")
        return h.hexdigest()

    def summary(self):
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "node_types": dict(Counter(self.nodes.values())),
            "relations": dict(Counter(e.relation for e in self.edges)),
            "sha256": self.fingerprint(),
        }

    def save(self, directory):
        directory = Path(directory)
        write_table(
            directory / "nodes.tsv",
            ({"node_id": n, "node_type": t} for n, t in self.nodes.items()),
            ["node_id", "node_type"],
        )
        write_table(
            directory / "edges.tsv",
            ({"source": e.source, "relation": e.relation, "target": e.target} for e in self.edges),
            ["source", "relation", "target"],
        )
        write_json(directory / "metadata.json", {**self.metadata, "summary": self.summary()})

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        nodes = {}
        for row in read_table(directory / "nodes.tsv", ["node_id", "node_type"]):
            if row["node_id"] in nodes:
                raise ValueError(f"Duplicate node ID: {row['node_id']}")
            nodes[row["node_id"]] = row["node_type"]
        edges = [
            Edge(r["source"], r["relation"], r["target"])
            for r in read_table(directory / "edges.tsv", ["source", "relation", "target"])
        ]
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        graph = cls(nodes, edges, metadata)
        expected = metadata.get("summary", {}).get("sha256")
        if expected and expected != graph.fingerprint():
            raise ValueError("Graph content differs from metadata fingerprint; re-import it")
        return graph

    def mask_cases(self, cases):
        """Remove the union of direct HPO-label edges, in BOTH directions/all relations."""
        pairs = {frozenset((h, g)) for c in cases for h in c.hpo_terms for g in c.causal_genes}
        edges = [e for e in self.edges if frozenset((e.source, e.target)) not in pairs]
        metadata = {k: v for k, v in self.metadata.items() if k != "summary"}
        metadata["masking"] = {
            "source_graph_sha256": self.fingerprint(),
            "case_count": len(cases),
            "requested_pairs": len(pairs),
            "removed_edges": len(self.edges) - len(edges),
            "policy": "union of all direct phenotype/causal-gene pairs; all relations and orientations",
        }
        return KnowledgeGraph(dict(self.nodes), edges, metadata)

    def direct_label_edges(self, cases):
        pairs = {frozenset((h, g)) for c in cases for h in c.hpo_terms for g in c.causal_genes}
        return [e for e in self.edges if frozenset((e.source, e.target)) in pairs]


def merge_graphs(graphs):
    nodes, edges = {}, []
    for graph in graphs:
        for node, kind in graph.nodes.items():
            if node in nodes and nodes[node] != kind:
                raise ValueError(f"Conflicting node types for {node}")
            nodes[node] = kind
        edges.extend(graph.edges)
    return KnowledgeGraph(
        nodes,
        edges,
        {
            "sources": [g.summary() for g in graphs],
            "operation": "merge; mask AFTER the final merge",
        },
    )
