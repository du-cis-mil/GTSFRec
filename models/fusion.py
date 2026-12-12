import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoreFusion(nn.Module):
    def __init__(self, hidden_dim=64, out_dim=64, dropout=0.1, lambda_view_cl=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.scorer = nn.Linear(out_dim, 1)
        self.lambda_view_cl = lambda_view_cl

    def forward(self, score_seq, score_graph):
        if score_seq.dim() == 1:
            score_seq = score_seq.unsqueeze(-1)
        if score_graph.dim() == 1:
            score_graph = score_graph.unsqueeze(-1)
        v = torch.stack([score_seq, score_graph], dim=-1)  # [..., 2]
        return self.scorer(self.mlp(v)).squeeze(-1)

    def view_consistency_loss(self, logits_seq, logits_graph):
        log_p = F.log_softmax(logits_seq, dim=-1)
        log_q = F.log_softmax(logits_graph, dim=-1)
        kl_pq = F.kl_div(log_p, log_q.exp(), reduction="batchmean")
        kl_qp = F.kl_div(log_q, log_p.exp(), reduction="batchmean")
        return self.lambda_view_cl * 0.5 * (kl_pq + kl_qp)
