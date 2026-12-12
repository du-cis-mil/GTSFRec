import torch
import torch.nn as nn
import torch.nn.functional as F

from .bsa import BSABranch
from .fusion import ScoreFusion


class LightGCNBranch(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, num_layers, norm_adj):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers
        self.register_buffer("norm_adj", norm_adj)  # sparse [U+I, U+I]

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self):
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        embs = [all_emb]
        for _ in range(self.num_layers):
            all_emb = torch.sparse.mm(self.norm_adj, all_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=0).mean(dim=0)
        return torch.split(embs, [self.num_users, self.num_items], dim=0)  # [U, d], [I, d]


class GTSFRec(nn.Module):
    def __init__(self, config, num_users, num_items, norm_adj):
        super().__init__()
        d = config.embedding_dim
        self.num_users = num_users
        self.num_items = num_items
        self.lambda_graph_bpr = config.lambda_graph_bpr
        self.lambda_time_bpr = config.lambda_time_bpr

        self.graph_branch = LightGCNBranch(num_users, num_items, d, config.gcn_layers, norm_adj)
        self.tsf_branch = BSABranch(
            num_items=num_items,
            embedding_dim=d,
            max_seq_len=config.max_seq_len,
            n_heads=config.tsf_heads,
            n_layers=config.tsf_layers,
            max_shift=config.max_shift,
            dropout=config.dropout,
            padding_idx=0,
        )
        self.fusion = ScoreFusion(lambda_view_cl=config.lambda_view_cl)

    def forward(self, batch):
        device = self.graph_branch.user_embedding.weight.device
        users = batch["user"].to(device)
        item_seq = batch["item_seq"].to(device)
        seq_len = batch["seq_len"].to(device)
        pos_items = batch["pos_item"].to(device)
        neg_items = batch["neg_item"].to(device)  # [B, K]

        user_emb, item_emb = self.graph_branch()
        u_graph = user_emb[users]                        # [B, d]
        u_seq = self.tsf_branch(item_seq, seq_len)       # [B, d]
        pos_emb = item_emb[pos_items]                    # [B, d]
        neg_emb = item_emb[neg_items]                    # [B, K, d]

        out = {
            "score_graph_pos": (u_graph * pos_emb).sum(-1),                 # [B]
            "score_seq_pos": (u_seq * pos_emb).sum(-1),                     # [B]
            "score_graph_neg": (u_graph.unsqueeze(1) * neg_emb).sum(-1),    # [B, K]
            "score_seq_neg": (u_seq.unsqueeze(1) * neg_emb).sum(-1),        # [B, K]
        }
        out["scores_pos"] = self.fusion(out["score_seq_pos"], out["score_graph_pos"])  # [B, 1]
        out["scores_neg"] = self.fusion(out["score_seq_neg"], out["score_graph_neg"])  # [B, K]
        return out

    @staticmethod
    def _bpr_loss(pos_scores, neg_scores):

        if neg_scores.dim() == 2:
            pos_scores = pos_scores.unsqueeze(1)
        return F.softplus(-(pos_scores - neg_scores)).mean()

    def compute_loss(self, batch):
        out = self.forward(batch)
        loss = self._bpr_loss(out["scores_pos"], out["scores_neg"])
        if self.lambda_graph_bpr > 0:
            loss = loss + self.lambda_graph_bpr * self._bpr_loss(out["score_graph_pos"], out["score_graph_neg"])
        if self.lambda_time_bpr > 0:
            loss = loss + self.lambda_time_bpr * self._bpr_loss(out["score_seq_pos"], out["score_seq_neg"])

        # view-level consistency over the candidate set {i+, i-_1..K}
        logits_seq = torch.cat([out["score_seq_pos"].unsqueeze(1), out["score_seq_neg"]], dim=1)
        logits_graph = torch.cat([out["score_graph_pos"].unsqueeze(1), out["score_graph_neg"]], dim=1)
        return loss + self.fusion.view_consistency_loss(logits_seq, logits_graph)

    def predict_scores(self, batch):
        """Fused scores over the full catalog, [B, num_items]."""
        device = self.graph_branch.user_embedding.weight.device
        users = batch["user"].to(device)
        item_seq = batch["item_seq"].to(device)
        seq_len = batch["seq_len"].to(device)

        user_emb, item_emb = self.graph_branch()
        score_graph = user_emb[users] @ item_emb.t()                    # [B, I]
        score_seq = self.tsf_branch(item_seq, seq_len) @ item_emb.t()   # [B, I]
        B, I = score_graph.shape
        return self.fusion(score_seq.reshape(-1), score_graph.reshape(-1)).view(B, I)
