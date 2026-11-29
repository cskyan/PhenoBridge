"""Paper equations (5)-(14): cosine, specificity, exact simple paths, and fusion."""

import json
import logging
from collections import OrderedDict, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import ScoringConfig
from .io import gene_id, hpo_id, sha256_file, write_json, write_table


class NoKnownPhenotypes(ValueError):
    pass


class PathBudgetExceeded(RuntimeError):
    pass


def minmax(values, epsilon=1e-12):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Min-max scaling requires nonempty finite values")
    return (values - values.min()) / (values.max() - values.min() + epsilon)


def phenotype_specificity(graph, config):
    """Eq. (6)-(7), fixed reference = all graph HPO nodes, distinct gene neighbors."""
    if not graph.genes or not graph.phenotypes:
        raise ValueError("Specificity needs at least one gene and one phenotype")
    linked = {h: set() for h in graph.phenotypes}
    for e in graph.edges:
        for h, g in ((e.source, e.target), (e.target, e.source)):
            if h in linked and graph.nodes[g] == "gene":
                linked[h].add(g)
    degrees = np.array([len(linked[h]) for h in linked], dtype=float)
    raw = -np.log2(np.maximum(degrees, 1) / len(graph.genes))
    if config.zero_degree == "floor_one":
        weights = minmax(raw, config.epsilon)
    else:
        weights = np.zeros_like(raw)
        present = degrees > 0
        if present.any():
            weights[present] = minmax(raw[present], config.epsilon)
        raw[~present] = 0
    return {
        h: {"degree": int(d), "ic": float(i), "weight": float(w)}
        for h, d, i, w in zip(linked, degrees, raw, weights, strict=True)
    }


class PathScorer:
    """Exact simple paths: corrected sparse walks for L <= 3, DFS otherwise."""

    def __init__(self, graph, config):
        self.config = config
        self.gene_ids = graph.genes
        self.genes = set(self.gene_ids)
        self.graph_sha256 = graph.fingerprint()
        unknown = set(config.relation_weights) - {e.relation for e in graph.edges}
        if unknown:
            raise ValueError(f"Relation weights name absent graph relations: {sorted(unknown)}")
        # Distinct relation types are parallel edges; repeated/inverse records of
        # the same type count once. Summing their weights is algebraically exact
        # for the sum over all edge choices on each vertex-simple path.
        pair_weights = defaultdict(float)
        seen = set()
        for e in graph.edges:
            if e.source == e.target:
                continue
            a, b = sorted((e.source, e.target))
            key = (a, e.relation, b)
            if key not in seen:
                seen.add(key)
                pair_weights[(a, b)] += config.relation_weights.get(e.relation, 1.0)
        adj = {n: [] for n in graph.nodes}
        for (a, b), weight in sorted(pair_weights.items()):
            if weight:
                adj[a].append((b, weight))
                adj[b].append((a, weight))
        self.adj = adj
        self.node_ids = list(graph.nodes)
        self.index = {n: i for i, n in enumerate(self.node_ids)}
        self.gene_indices = np.array([self.index[g] for g in self.gene_ids], dtype=np.int64)
        self.gene_index = {g: i for i, g in enumerate(self.gene_ids)}
        self.source = np.array([self.index[a] for a in adj for _ in adj[a]], dtype=np.int64)
        self.target = np.array([self.index[b] for a in adj for b, _ in adj[a]], dtype=np.int64)
        self.weights = np.array([w for a in adj for _, w in adj[a]], dtype=np.float64)
        self.squared_degree = np.bincount(
            self.source, weights=self.weights**2, minlength=len(self.node_ids)
        ).astype(np.float64, copy=False)
        self.cache = OrderedDict()
        self.precomputed = {}

    def evidence(self, hpo):
        scores = self.evidence_vector(hpo)
        return {g: float(v) for g, v in zip(self.gene_ids, scores, strict=True) if v}

    def _multiply(self, vector):
        return np.bincount(
            self.target, weights=self.weights * vector[self.source], minlength=len(self.node_ids)
        ).astype(np.float64, copy=False)

    def evidence_vector(self, hpo):
        if hpo not in self.index:
            raise ValueError(f"Unknown path source: {hpo}")
        if hpo in self.precomputed:
            return self.precomputed[hpo]
        if hpo in self.cache:
            self.cache.move_to_end(hpo)
            return self.cache[hpo]
        if self.config.max_path_length <= 3:
            position = self.index[hpo]
            one = np.zeros(len(self.node_ids))
            for neighbor, weight in self.adj[hpo]:
                one[self.index[neighbor]] = weight
            result = one[self.gene_indices].copy()
            if self.config.max_path_length >= 2:
                two = self._multiply(one)
                result += two[self.gene_indices] / 2
            if self.config.max_path_length == 3:
                three = self._multiply(two)[self.gene_indices]
                direct = one[self.gene_indices]
                # Remove h-a-h-g and h-g-a-g walks; add their shared h-g-h-g walk once.
                three -= direct * (
                    self.squared_degree[position]
                    + self.squared_degree[self.gene_indices]
                    - direct**2
                )
                result += np.maximum(three, 0) / 3
        else:
            result = self._enumerate(hpo)
        result.setflags(write=False)
        self.cache[hpo] = result
        while len(self.cache) > self.config.cache_size:
            self.cache.popitem(last=False)
        return result

    def _enumerate(self, hpo):
        scores = defaultdict(float)
        expansions = 0
        # Iterative DFS avoids a recursion-depth dependency on user-selected L.
        stack = [(hpo, frozenset((hpo,)), 0, 1.0)]
        while stack:
            node, visited, depth, product = stack.pop()
            if depth >= self.config.max_path_length:
                continue
            for neighbor, weight in self.adj[node]:
                if neighbor in visited:
                    continue
                expansions += 1
                if expansions > self.config.max_path_expansions:
                    raise PathBudgetExceeded(
                        f"{hpo}: exceeded {self.config.max_path_expansions} simple-path expansions; "
                        "increase the explicit budget or choose and report a smaller max_path_length. "
                        "No partial ranking was produced."
                    )
                length, evidence = depth + 1, product * weight
                if neighbor in self.genes:
                    scores[neighbor] += evidence / length
                if length < self.config.max_path_length:
                    stack.append((neighbor, visited | {neighbor}, length, evidence))
        return np.array([scores.get(g, 0.0) for g in self.gene_ids])

    def _cache_settings(self):
        return {
            "max_path_length": self.config.max_path_length,
            "relation_weights": self.config.relation_weights,
        }

    def precompute(self, terms, path):
        terms = sorted(set(terms))
        if not terms:
            raise ValueError("No HPO terms to precompute")
        matrix = np.empty((len(terms), len(self.gene_ids)), dtype=np.float64)
        for i, term in enumerate(terms):
            matrix[i] = self.evidence_vector(term)
            if (i + 1) % 250 == 0 or i + 1 == len(terms):
                logging.info("Path evidence %d/%d HPO terms", i + 1, len(terms))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, hpo_terms=np.array(terms), genes=np.array(self.gene_ids), evidence=matrix
        )
        write_json(
            str(path) + ".json",
            {
                "graph_sha256": self.graph_sha256,
                "settings": self._cache_settings(),
                "sha256": sha256_file(path),
                "hpo_count": len(terms),
            },
        )
        self.precomputed = dict(zip(terms, matrix, strict=True))
        self.cache.clear()

    def load_cache(self, path):
        metadata = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
        if (
            metadata["graph_sha256"] != self.graph_sha256
            or metadata["settings"] != self._cache_settings()
            or metadata["sha256"] != sha256_file(path)
        ):
            raise ValueError("Path cache graph, settings, or checksum differs")
        with np.load(path, allow_pickle=False) as data:
            terms = data["hpo_terms"].tolist()
            matrix = data["evidence"]
            if (
                data["genes"].tolist() != self.gene_ids
                or matrix.shape != (len(terms), len(self.gene_ids))
                or len(set(terms)) != len(terms)
                or any(t not in self.index for t in terms)
                or not np.isfinite(matrix).all()
                or (matrix < 0).any()
            ):
                raise ValueError("Invalid path cache contents")
        matrix.setflags(write=False)
        self.precomputed = dict(zip(terms, matrix, strict=True))


class Ranker:
    def __init__(self, graph, node_ids, embeddings, config=None):
        self.graph = graph
        self.graph_sha256 = graph.fingerprint()
        self.config = config or ScoringConfig()
        ids = [str(n) for n in node_ids]
        if len(set(ids)) != len(ids) or set(ids) != set(graph.nodes):
            raise ValueError("Embedding node IDs must match the graph exactly")
        vectors = np.asarray(embeddings, dtype=np.float64)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(ids)
            or vectors.shape[1] < 1
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Embeddings must be a finite [number_of_nodes, dimension] matrix")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        self.index = {n: i for i, n in enumerate(ids)}
        self.gene_ids = graph.genes
        self.gene_indices = np.array([self.index[g] for g in self.gene_ids])
        self.specificity = phenotype_specificity(graph, self.config)
        self.paths = PathScorer(graph, self.config)
        self.validation_case_ids = set()

    @classmethod
    def from_run(cls, graph, run_dir, config=None):
        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["graph_sha256"] != graph.fingerprint():
            raise ValueError("Model and graph fingerprints differ. Retrain on this exact graph.")
        if manifest["embeddings_sha256"] != sha256_file(run_dir / "embeddings.npz"):
            raise ValueError("Embeddings differ from the saved training manifest")
        if config is None:
            config = ScoringConfig(**manifest["config"]["scoring"])
        with np.load(run_dir / "embeddings.npz", allow_pickle=False) as data:
            ranker = cls(graph, data["node_ids"], data["embeddings"], config)
        ranker.manifest = manifest
        cache_path = run_dir / "path_cache.npz"
        if cache_path.exists():
            ranker.paths.load_cache(cache_path)
        return ranker

    def components(
        self, hpo_terms, candidates=None, use_ic=True, similarity_only=False, strict=False
    ):
        arrays, info = self.component_arrays(hpo_terms, candidates, not similarity_only, strict)
        genes = arrays["genes"]
        raw_similarity = arrays["similarity"]
        graph_score = arrays["graph_score" if use_ic else "graph_score_no_ic"]
        rows = [
            {
                "gene": g[5:],
                "node_id": g,
                "similarity": float(r),
                "graph_score": float(s),
                "similarity_normalized": float(rn),
                "graph_normalized": float(sn),
            }
            for g, r, s, rn, sn in zip(
                genes,
                raw_similarity,
                graph_score,
                arrays["similarity_normalized"],
                minmax(graph_score, self.config.epsilon),
                strict=True,
            )
        ]
        info["variant"] = "similarity_only" if similarity_only else "full" if use_ic else "no_ic"
        return rows, info

    def component_arrays(self, hpo_terms, candidates=None, include_graph=True, strict=False):
        terms = list(dict.fromkeys(hpo_id(t) for t in hpo_terms))
        known = [t for t in terms if self.graph.nodes.get(t) == "phenotype"]
        unknown = [t for t in terms if t not in known]
        if strict and unknown:
            raise ValueError(f"Unknown HPO terms: {unknown}")
        if not known:
            raise NoKnownPhenotypes("No known HPO terms remain after validation")
        genes = (
            sorted(set(gene_id(g) for g in candidates)) if candidates is not None else self.gene_ids
        )
        if not genes:
            raise ValueError("Candidate gene set is empty")
        missing = [g for g in genes if self.graph.nodes.get(g) != "gene"]
        if missing:
            raise ValueError(f"Candidate genes absent from graph: {missing[:10]}")
        # Eq. (11): mean of unit phenotype vectors, NOT renormalized after averaging.
        mean_phenotype = self.vectors[[self.index[t] for t in known]].mean(axis=0)
        raw_similarity = self.vectors[[self.index[g] for g in genes]] @ mean_phenotype
        graph_score = np.zeros(len(self.gene_ids))
        no_ic = np.zeros_like(graph_score)
        if include_graph:
            for term in known:
                evidence = self.paths.evidence_vector(term)
                graph_score += self.specificity[term]["weight"] * evidence
                no_ic += evidence
        positions = np.array([self.paths.gene_index[g] for g in genes])
        graph_score, no_ic = graph_score[positions], no_ic[positions]
        arrays = {
            "genes": genes,
            "similarity": raw_similarity,
            "graph_score": graph_score,
            "graph_score_no_ic": no_ic,
            "similarity_normalized": minmax(raw_similarity, self.config.epsilon),
            "graph_normalized": minmax(graph_score, self.config.epsilon),
            "graph_no_ic_normalized": minmax(no_ic, self.config.epsilon),
        }
        info = {
            "known_hpo": known,
            "unknown_hpo": unknown,
            "candidate_count": len(genes),
            "graph_sha256": self.graph_sha256,
            "scoring": asdict(self.config),
            "specificity": {h: self.specificity[h] for h in known},
        }
        return arrays, info

    def rank(self, hpo_terms, candidates=None, top_k=None, variant="full", strict=False):
        if variant not in {"full", "similarity_only", "no_ic"}:
            raise ValueError(f"Unknown ablation variant: {variant}")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        rows, info = self.components(
            hpo_terms, candidates, variant != "no_ic", variant == "similarity_only", strict
        )
        rows = fuse(rows, 1.0 if variant == "similarity_only" else self.config.alpha)
        return rows if top_k is None else rows[:top_k], info


def fuse(components, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    rows = [
        {**r, "score": alpha * r["similarity_normalized"] + (1 - alpha) * r["graph_normalized"]}
        for r in components
    ]
    rows.sort(key=lambda r: (-r["score"], r["gene"]))
    return [{"rank": i, **r} for i, r in enumerate(rows, 1)]


def save_ranking(path, rows, info):
    write_table(
        path,
        rows,
        [
            "rank",
            "gene",
            "node_id",
            "score",
            "similarity",
            "graph_score",
            "similarity_normalized",
            "graph_normalized",
        ],
    )
    write_json(str(path) + ".metadata.json", info)
