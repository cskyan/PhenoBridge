"""Sparse multi-head GAT (Eq. 1-2) and full bilinear relation decoder (Eq. 3)."""

import torch
from torch import nn
from torch.nn import functional as F


class _ChunkedMessages(torch.autograd.Function):
    """Exact attention aggregation with O(chunk_size * heads * width) temporaries."""

    @staticmethod
    def forward(ctx, projected, attention, source, target, chunk_size):
        ctx.save_for_backward(projected, attention, source, target)
        ctx.chunk_size = chunk_size
        output = torch.zeros_like(projected)
        for start in range(0, len(source), chunk_size):
            end = start + chunk_size
            messages = projected[source[start:end]] * attention[start:end, :, None]
            output.index_add_(0, target[start:end], messages)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        projected, attention, source, target = ctx.saved_tensors
        grad_projected = torch.zeros_like(projected)
        grad_attention = torch.empty_like(attention)
        for start in range(0, len(source), ctx.chunk_size):
            end = start + ctx.chunk_size
            upstream = grad_output[target[start:end]]
            grad_projected.index_add_(
                0, source[start:end], upstream * attention[start:end, :, None]
            )
            grad_attention[start:end] = (upstream * projected[source[start:end]]).sum(-1)
        return grad_projected, grad_attention, None, None, None


class GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        heads=1,
        concatenate=True,
        dropout=0.0,
        negative_slope=0.2,
        edge_chunk_size=16384,
    ):
        super().__init__()
        self.output_dim, self.heads = output_dim, heads
        self.concatenate, self.dropout = concatenate, dropout
        self.negative_slope = negative_slope
        self.edge_chunk_size = edge_chunk_size
        self.projection = nn.Linear(input_dim, heads * output_dim, bias=False)
        self.attn_source = nn.Parameter(torch.empty(heads, output_dim))
        self.attn_target = nn.Parameter(torch.empty(heads, output_dim))
        self.bias = nn.Parameter(torch.zeros(heads * output_dim if concatenate else output_dim))
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attn_source)
        nn.init.xavier_uniform_(self.attn_target)

    def forward(self, features, edge_index):
        """edge_index is [2, E], source -> destination, with one self-loop per node."""
        count = features.shape[0]
        projected = self.projection(features).view(count, self.heads, self.output_dim)
        source, target = edge_index
        logits = F.leaky_relu(
            (projected * self.attn_source).sum(-1)[source]
            + (projected * self.attn_target).sum(-1)[target],
            self.negative_slope,
        )
        target_heads = target[:, None].expand(-1, self.heads)
        maxima = torch.full(
            (count, self.heads), -torch.inf, device=features.device, dtype=features.dtype
        )
        maxima.scatter_reduce_(0, target_heads, logits.detach(), reduce="amax", include_self=True)
        numerator = (logits - maxima[target]).exp()
        denominator = torch.zeros_like(maxima).scatter_add_(0, target_heads, numerator)
        attention = numerator / denominator[target].clamp_min(torch.finfo(features.dtype).tiny)
        attention = F.dropout(attention, self.dropout, training=self.training)
        aggregate = _ChunkedMessages.apply(
            projected, attention, source, target, self.edge_chunk_size
        )
        output = aggregate.flatten(1) if self.concatenate else aggregate.mean(1)
        return output + self.bias


class GraphEncoder(nn.Module):
    def __init__(self, node_count, config):
        super().__init__()
        self.config = config
        # The paper supplies no node feature recipe. Trainable node features are
        # an explicit transductive implementation choice; cohort labels are absent.
        self.features = nn.Embedding(node_count, config.input_dim)
        # Scale per feature dimension, not per graph size: Xavier on an N x D
        # embedding table would drive large-graph initial vectors toward zero.
        nn.init.normal_(self.features.weight, std=config.input_dim**-0.5)
        layers, width = [], config.input_dim
        for _ in range(config.layers - 1):
            layers.append(
                GraphAttentionLayer(
                    width,
                    config.hidden_dim,
                    config.heads,
                    True,
                    config.dropout,
                    config.negative_slope,
                    config.edge_chunk_size,
                )
            )
            width = config.hidden_dim * config.heads
        layers.append(
            GraphAttentionLayer(
                width,
                config.embedding_dim,
                config.heads,
                False,
                config.dropout,
                config.negative_slope,
                config.edge_chunk_size,
            )
        )
        self.layers = nn.ModuleList(layers)

    def forward(self, edge_index):
        x = self.features.weight
        for i, layer in enumerate(self.layers):
            x = layer(F.dropout(x, self.config.dropout, training=self.training), edge_index)
            if i != len(self.layers) - 1:
                x = F.elu(x)
        return x  # Linear final output, retaining signed cosine geometry.


class BilinearDecoder(nn.Module):
    def __init__(self, relation_count, dimension, activation="sigmoid"):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(relation_count, dimension, dimension))
        self.activation = activation
        for matrix in self.weights:
            nn.init.xavier_uniform_(matrix)

    def forward(self, embeddings, triples):
        source, relation, target = triples.unbind(1)
        # Group by relation, avoiding a [batch, dim, dim] expanded parameter tensor.
        scores = torch.zeros(len(triples), device=embeddings.device, dtype=embeddings.dtype)
        for rel in relation.unique():
            mask = relation == rel
            values = (
                (embeddings[source[mask]] @ self.weights[rel]) * embeddings[target[mask]]
            ).sum(-1)
            scores = scores.index_copy(0, mask.nonzero(as_tuple=True)[0], values)
        if self.activation == "sigmoid":
            return scores.sigmoid()
        if self.activation == "tanh":
            return scores.tanh()
        return scores


class PhenoBridgeModel(nn.Module):
    def __init__(self, node_count, relation_count, encoder_config, activation="sigmoid"):
        super().__init__()
        self.encoder = GraphEncoder(node_count, encoder_config)
        self.decoder = BilinearDecoder(relation_count, encoder_config.embedding_dim, activation)


def margin_ranking_loss(positive, negative, margin):
    """Eq. (4), also averaging over multiple negatives per observed edge."""
    return (margin - positive[:, None] + negative).clamp_min(0).mean()
