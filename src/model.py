import math
import torch
import torch.nn as nn


class GrokTransformer(nn.Module):
    """One-layer, decoder-only transformer for modular addition.
    ReLU MLP, learned positional embeddings, untied embed/unembed,
    no LayerNorm, no biases. Input tokens [a, b, =], output logits over p
    residues, read from the last position."""

    def __init__(self, p=113, d_model=128, n_heads=4, d_head=32,
                 d_mlp=512, n_ctx=3, init_std=None):
        super().__init__()
        self.p, self.n_heads, self.d_head = p, n_heads, d_head
        # TransformerLens-style default; verify against Nanda's code in Step 5
        std = init_std if init_std is not None else 0.8 / math.sqrt(d_model)

        def w(*shape):
            return nn.Parameter(torch.randn(*shape) * std)

        self.W_E = w(p + 1, d_model)            # p numbers + '=' token
        self.W_pos = w(n_ctx, d_model)
        self.W_Q = w(n_heads, d_model, d_head)
        self.W_K = w(n_heads, d_model, d_head)
        self.W_V = w(n_heads, d_model, d_head)
        self.W_O = w(n_heads, d_head, d_model)
        self.W_in = w(d_model, d_mlp)
        self.W_out = w(d_mlp, d_model)
        self.W_U = w(d_model, p)                # untied from W_E
        mask = torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, tokens):                  # tokens: (B, 3)
        n = tokens.shape[1]
        x = self.W_E[tokens] + self.W_pos[:n]   # (B, n, d_model)
        q = torch.einsum("bnd,hde->bhne", x, self.W_Q)
        k = torch.einsum("bnd,hde->bhne", x, self.W_K)
        v = torch.einsum("bnd,hde->bhne", x, self.W_V)
        scores = torch.einsum("bhne,bhme->bhnm", q, k) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.mask[:n, :n], float("-inf"))
        pattern = scores.softmax(dim=-1)
        z = torch.einsum("bhnm,bhme->bhne", pattern, v)
        x = x + torch.einsum("bhne,hed->bnd", z, self.W_O)
        x = x + torch.relu(x @ self.W_in) @ self.W_out
        return x[:, -1] @ self.W_U              # (B, p)