"""Portable binary TabR adaptation; external OHE and blocked exact Torch search.

Adapted from yandex-research/tabular-dl-tabr, bin/tabr.py Model,
commit 17baa9082506f8e7a0f8d11bb1e08212926a1507. Optional numerical
embeddings are disabled. Preserve E/R/P residual, key-difference correction
and label-attention equations; replace Faiss with stable blocked L2 search.
Memory-efficient selected-context re-encoding keeps gradients through keys.
This is a separately identified recipe, not a replay of published scores.

Copyright (c) 2023 Authors of "TabR: Unlocking the Power of Retrieval-Augmented Tabular Deep Learning"

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def neighbors(query, memory, query_ids, memory_ids, k, block=4096):
    """Squared L2; exact self-ID exclusion; equal distances prefer earlier memory."""
    import torch
    if (k < 1 or block < 1 or memory.ndim != 2 or query.ndim != 2
            or memory.shape[1] != query.shape[1] or len(memory) <= k
            or len(query_ids) != len(query) or len(memory_ids) != len(memory)
            or memory_ids.unique().numel() != len(memory_ids)):
        raise ValueError('Invalid unique memory/context dimensions')
    with torch.no_grad():
        best_d = query.new_empty((len(query), 0))
        best_i = torch.empty((len(query), 0), dtype=torch.long, device=query.device)
        q = query.detach()
        for start in range(0, len(memory), block):
            m = memory[start:start+block].detach()
            d = (q.square().sum(1, keepdim=True) - 2*q@m.T + m.square().sum(1)[None]).clamp_min(0)
            d.masked_fill_(query_ids[:, None] == memory_ids[None, start:start+block], torch.inf)
            indices = torch.arange(start, start+len(m), device=query.device).expand(len(q), -1)
            d, indices = torch.cat([best_d, d], 1), torch.cat([best_i, indices], 1)
            order = torch.argsort(d, dim=1, stable=True)[:, :k]
            best_d, best_i = d.gather(1, order), indices.gather(1, order)
        if not torch.isfinite(best_d).all() or (memory_ids[best_i] == query_ids[:, None]).any():
            raise ValueError('No finite self-excluded context')
    return best_i


def make_model(n_features, recipe):
    # Lazy import keeps notebook generation and non-Torch CI available.
    import torch
    from torch import nn

    class TabR(nn.Module):
        def __init__(self):
            super().__init__()
            d = recipe['d_main']; width = 2*d
            def block(prenorm):
                return nn.Sequential(*([nn.LayerNorm(d)] if prenorm else []),
                    nn.Linear(d, width), nn.ReLU(), nn.Dropout(recipe['dropout']),
                    nn.Linear(width, d), nn.Dropout(0.))
            self.linear = nn.Linear(n_features, d)
            self.blocks0 = nn.ModuleList([block(False)])
            self.normalization = nn.LayerNorm(d)
            self.K = nn.Linear(d, d)
            self.label_encoder = nn.Embedding(2, d)
            nn.init.uniform_(self.label_encoder.weight, -1., 1.)
            self.T = nn.Sequential(nn.Linear(d, width), nn.ReLU(),
                nn.Dropout(recipe['dropout']), nn.Linear(width, d, bias=False))
            self.dropout = nn.Dropout(recipe['context_dropout'])
            self.blocks1 = nn.ModuleList([block(True)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

        def encode(self, x):
            x = self.linear(x)
            for layer in self.blocks0:
                x = x + layer(x)
            return x, self.K(self.normalization(x))

        def memory_keys(self, memory):
            with torch.no_grad():
                return torch.cat([self.encode(x)[1] for x in memory.split(recipe['encoding_batch_size'])])

        def forward(self, query, memory, memory_y, query_ids, memory_ids, cached_keys=None):
            if memory_y.shape != (len(memory),) or ((memory_y < 0) | (memory_y > 1)).any():
                raise ValueError('Binary fitting-memory labels required')
            if self.training and cached_keys is not None:
                raise ValueError('Training cannot reuse stale memory keys')
            x, key = self.encode(query)
            keys = self.memory_keys(memory) if cached_keys is None else cached_keys
            idx = neighbors(key, keys, query_ids, memory_ids, recipe['context_size'], recipe['search_block'])
            if self.training:
                context = self.encode(memory[idx].flatten(0, 1))[1].reshape(len(query), recipe['context_size'], -1)
            else:
                context = keys[idx]
            similarities = (-key.square().sum(-1, keepdim=True)
                + 2*(key[:, None]*context).sum(-1) - context.square().sum(-1))
            probs = self.dropout(torch.softmax(similarities, -1))
            values = self.label_encoder(memory_y[idx]) + self.T(key[:, None]-context)
            x = x + (probs[:, :, None]*values).sum(1)
            for layer in self.blocks1:
                x = x + layer(x)
            return self.head(x).squeeze(-1)

    return TabR()
