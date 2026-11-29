"""Deterministic full-graph GAT training with batched decoder gradients."""

import logging
import platform
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .io import sha256_file, write_json, write_table
from .model import PhenoBridgeModel, margin_ranking_loss

LOGGER = logging.getLogger(__name__)


def graph_tensors(graph):
    node_ids = list(graph.nodes)
    index = {n: i for i, n in enumerate(node_ids)}
    relations = sorted({e.relation for e in graph.edges})
    relation_index = {r: i for i, r in enumerate(relations)}
    triples = np.array(
        [(index[e.source], relation_index[e.relation], index[e.target]) for e in graph.edges],
        dtype=np.int64,
    ).reshape(-1, 3)
    pairs = {(i, i) for i in range(len(node_ids))}
    for e in graph.edges:
        a, b = index[e.source], index[e.target]
        pairs.add((a, b))
        pairs.add((b, a))
    edge_index = torch.tensor(sorted(pairs), dtype=torch.long).T.contiguous()
    return node_ids, relations, triples, edge_index


class NegativeSampler:
    """Corrupt only tails; preserve tail type and reject existing graph triples."""

    def __init__(self, graph, node_ids, triples, seed):
        self.rng = np.random.default_rng(seed)
        pools = defaultdict(list)
        self.types = [graph.nodes[n] for n in node_ids]
        for i, kind in enumerate(self.types):
            pools[kind].append(i)
        self.pools = {k: np.array(v, dtype=np.int64) for k, v in pools.items()}
        self.forbidden = defaultdict(set)
        for source, relation, target in triples:
            self.forbidden[(int(source), int(relation), self.types[target])].add(int(target))
        self.eligible = np.array(
            [
                i
                for i, (s, r, t) in enumerate(triples)
                if len(self._forbidden(s, r, self.types[t])) < len(self.pools[self.types[t]])
            ],
            dtype=np.int64,
        )
        self.fallbacks = {}
        self.node_count = len(node_ids)
        self.relation_count = max(1, int(triples[:, 1].max()) + 1) if len(triples) else 1
        self.known_keys = np.unique(self._keys(triples))
        self.type_array = np.array(self.types)

    def _keys(self, triples):
        return ((triples[:, 0] * self.relation_count) + triples[:, 1]) * self.node_count + triples[
            :, 2
        ]

    def _forbidden(self, source, relation, kind):
        blocked = self.forbidden[(int(source), int(relation), kind)]
        return blocked | {int(source)} if self.types[source] == kind else blocked

    def sample(self, positives, count):
        negatives = np.repeat(positives, count, axis=0).copy()
        kinds = self.type_array[negatives[:, 2]]
        for kind in np.unique(kinds):
            pending = np.flatnonzero(kinds == kind)
            pool = self.pools[kind]
            for _ in range(32):
                negatives[pending, 2] = self.rng.choice(pool, size=len(pending))
                selected = negatives[pending]
                keys = self._keys(selected)
                positions = np.searchsorted(self.known_keys, keys)
                matched = (positions < len(self.known_keys)) & (
                    self.known_keys[np.minimum(positions, len(self.known_keys) - 1)] == keys
                )
                invalid = (selected[:, 0] == selected[:, 2]) | matched
                pending = pending[invalid]
                if not len(pending):
                    break
            for i in pending:
                source, relation, _ = negatives[i]
                blocked = self._forbidden(source, relation, kind)
                if len(blocked) >= len(pool):
                    raise ValueError("This relation has no valid type-compatible negative tail")
                key = (int(source), int(relation), kind)
                if key not in self.fallbacks:
                    self.fallbacks[key] = np.array([p for p in pool if int(p) not in blocked])
                negatives[i, 2] = self.rng.choice(self.fallbacks[key])
        return negatives


def train(graph, config, output_dir, resume=False):
    settings = config.training
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise ValueError(f"Training output directory must be empty: {output_dir}")
    if not graph.genes or not graph.phenotypes or not graph.edges:
        raise ValueError("Training requires genes, HPO nodes, and edges")
    random.seed(settings.seed)
    np.random.seed(settings.seed % (2**32))
    torch.manual_seed(settings.seed)
    torch.set_num_threads(settings.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; select device=cpu")
    node_ids, relations, triples, edge_index = graph_tensors(graph)
    sampler = NegativeSampler(graph, node_ids, triples, settings.seed)
    if not len(sampler.eligible):
        raise ValueError("No edges admit a valid type-compatible negative tail")
    excluded = len(triples) - len(sampler.eligible)
    if excluded:
        LOGGER.warning(
            "Excluded %d saturated edges from loss (still used for GAT propagation)", excluded
        )
    edge_index = edge_index.to(device)
    model = PhenoBridgeModel(len(node_ids), len(relations), config.encoder, settings.activation).to(
        device
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    history = []
    order_rng = np.random.default_rng(settings.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "training_state.pt"
    if resume:
        if not state_path.exists():
            raise ValueError(f"No training checkpoint to resume: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["graph_sha256"] != graph.fingerprint() or state["config"] != config.to_dict():
            raise ValueError("Resume checkpoint graph/config differs from the requested run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        sampler.rng.bit_generator.state = state["sampler_rng"]
        order_rng.bit_generator.state = state["order_rng"]
        LOGGER.info("Resuming after epoch %d", len(history))
    for epoch in range(len(history) + 1, settings.epochs + 1):
        started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        encoded = model.encoder(edge_index)
        # Accumulate decoder and dL/dX in batches, then backpropagate through the
        # encoder ONCE. Parameters remain fixed until every batch is processed.
        leaf = encoded.detach().requires_grad_(True)
        order = order_rng.permutation(sampler.eligible)
        total_loss = 0.0
        for start in range(0, len(order), settings.batch_size):
            batch = triples[order[start : start + settings.batch_size]]
            negatives = sampler.sample(batch, settings.negatives_per_positive)
            pos = model.decoder(leaf, torch.as_tensor(batch, dtype=torch.long, device=device))
            neg = model.decoder(
                leaf, torch.as_tensor(negatives, dtype=torch.long, device=device)
            ).view(len(batch), -1)
            loss = margin_ranking_loss(pos, neg, settings.margin) * (len(batch) / len(order))
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Training loss is nonfinite; inspect the graph and configuration"
                )
            loss.backward()
            total_loss += float(loss.detach())
        encoded.backward(leaf.grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"epoch": epoch, "loss": total_loss, "seconds": time.monotonic() - started})
        write_table(output_dir / "history.tsv", history, ["epoch", "loss", "seconds"])
        LOGGER.info(
            "Epoch %d/%d loss %.6f (%.1fs)",
            epoch,
            settings.epochs,
            total_loss,
            history[-1]["seconds"],
        )
        if epoch == 1 or epoch % settings.checkpoint_every == 0 or epoch == settings.epochs:
            state = {
                "graph_sha256": graph.fingerprint(),
                "config": config.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "sampler_rng": sampler.rng.bit_generator.state,
                "order_rng": order_rng.bit_generator.state,
            }
            temporary = state_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(state_path)
    model.eval()
    with torch.no_grad():
        embeddings = model.encoder(edge_index).cpu().numpy()
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Training produced nonfinite embeddings")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "embeddings.npz", node_ids=np.array(node_ids), embeddings=embeddings
    )
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()}, output_dir / "model.pt"
    )
    manifest = {
        "format_version": 1,
        "implementation": "PhenoBridge",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "graph_sha256": graph.fingerprint(),
        "graph_summary": graph.summary(),
        "graph_provenance": graph.metadata,
        "config": config.to_dict(),
        "relations": relations,
        "training_edges": len(sampler.eligible),
        "saturated_edges_excluded": excluded,
        "embeddings_sha256": sha256_file(output_dir / "embeddings.npz"),
        "checkpoint_sha256": sha256_file(output_dir / "model.pt"),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
