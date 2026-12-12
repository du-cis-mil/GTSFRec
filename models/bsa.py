import torch
import torch.nn as nn


class BSAAttention(nn.Module):

    def __init__(self, d_model, n_heads, max_shift, dropout, max_seq_len):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_seq_len = max_seq_len

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        idxs = torch.arange(max_seq_len)
        window_mask = (idxs.unsqueeze(0) - idxs.unsqueeze(1)).abs() > max_shift  # True = blocked
        self.register_buffer("base_attn_mask", window_mask, persistent=False)

    def forward(self, x, key_padding_mask=None):
        B, L, _ = x.shape
        if L > self.max_seq_len:
            raise ValueError(f"L={L} exceeds max_seq_len={self.max_seq_len}")

        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, Dh]
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)  # [B, H, L, L]
        local_mask = self.base_attn_mask[:L, :L].to(device=x.device)
        scores = scores.masked_fill(local_mask.view(1, 1, L, L), float("-inf"))

        if key_padding_mask is not None:
            key_block = key_padding_mask.view(B, 1, 1, L).expand(B, self.n_heads, L, L)
            valid_query = (~key_padding_mask).view(B, 1, L, 1).expand(B, self.n_heads, L, L)
            scores = scores.masked_fill(key_block & valid_query, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.out_proj(out)
        if key_padding_mask is not None:
            out = out.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return out


class BSABlock(nn.Module):

    def __init__(self, d_model, n_heads, max_shift, dropout, max_seq_len):
        super().__init__()
        self.attn = BSAAttention(d_model, n_heads, max_shift, dropout, max_seq_len)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        x = x + self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        x = x + self.ffn(self.norm2(x))
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class BSABranch(nn.Module):
    def __init__(self, num_items, embedding_dim, max_seq_len, n_heads, n_layers,
                 max_shift, dropout, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx

        self.item_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=padding_idx)
        self.pos_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.layers = nn.ModuleList([
            BSABlock(embedding_dim, n_heads, max_shift, dropout, max_seq_len)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.normal_(self.pos_embedding.weight, std=0.01)
        with torch.no_grad():
            self.item_embedding.weight[padding_idx].zero_()

    def forward(self, item_seq, seq_len):
        B, L = item_seq.size()
        device = item_seq.device

        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.dropout(self.item_embedding(item_seq) + self.pos_embedding(pos_ids))

        key_padding_mask = item_seq == self.padding_idx
        x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        last_idx = (seq_len - 1).clamp(min=0, max=L - 1)
        return x[torch.arange(B, device=device), last_idx]  # [B, d]
