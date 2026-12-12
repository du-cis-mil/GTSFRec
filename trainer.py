import json
import math
import os
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def mask_seen(scores, histories, targets, value=-1e9):
    num_items = scores.size(1)
    rows, cols = [], []
    for row, (hist, target) in enumerate(zip(histories, targets.tolist())):
        items = np.unique(np.asarray(hist, dtype=np.int64))
        items = items[(items > 0) & (items < num_items) & (items != target)]
        if items.size:
            rows.append(np.full(items.size, row, dtype=np.int64))
            cols.append(items)
    if rows:
        scores[torch.from_numpy(np.concatenate(rows)).to(scores.device),
               torch.from_numpy(np.concatenate(cols)).to(scores.device)] = value
    return scores


class Trainer:
    def __init__(self, config, model, train_dataset, val_dataset, test_dataset):
        self.config = config
        self.model = model.to(config.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=train_dataset.collate_fn,
            generator=torch.Generator().manual_seed(config.seed),
        )
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset

    def train_one_epoch(self, epoch):
        self.model.train()
        total = 0.0
        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch}"):
            self.optimizer.zero_grad()
            loss = self.model.compute_loss(batch)
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self, dataset, k_list=(1, 5, 10, 20, 40, 50), topN=50):
        self.model.eval()
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=dataset.collate_fn,
        )
        ks = sorted(k_list)
        num_items = self.model.num_items
        topN = min(max(topN, max(ks)), num_items)
        sums = {f"{m}@{k}": 0.0 for m in ("Recall", "MRR", "NDCG", "Precision") for k in ks}
        mrr_sum, total, start = 0.0, 0, 0

        for batch in tqdm(loader, desc="Evaluating"):
            scores = self.model.predict_scores(batch)  # [B, I]
            scores[:, 0] = -1e9                        # padding item
            B = scores.size(0)
            users = batch["user"].tolist()
            samples = dataset.samples[start:start + B]  # shuffle=False -> same order
            if users != [s[0] for s in samples]:
                raise RuntimeError("Evaluation batch does not match dataset.samples order")
            # mask every item seen before this evaluation point (untruncated history)
            mask_seen(scores, [s[1] for s in samples], batch["pos_item"])
            start += B

            pos = batch["pos_item"].to(scores.device).long()
            top_items = torch.topk(scores, k=topN, dim=1).indices
            match = top_items == pos.unsqueeze(1)
            found = match.any(dim=1).tolist()
            first_hit = match.int().argmax(dim=1).tolist()
            for i in range(B):
                total += 1
                if not found[i]:
                    continue
                rank = first_hit[i] + 1
                mrr_sum += 1.0 / rank
                for k in ks:
                    if rank <= k:
                        sums[f"Recall@{k}"] += 1.0
                        sums[f"Precision@{k}"] += 1.0 / k
                        sums[f"NDCG@{k}"] += 1.0 / math.log2(rank + 1)
                        sums[f"MRR@{k}"] += 1.0 / rank

        total = max(total, 1)
        metrics = {"MRR": mrr_sum / total}
        metrics.update({k: v / total for k, v in sums.items()})
        return metrics

    def fit(self):
        best_recall20, best_epoch, best_state = -1.0, -1, None
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_one_epoch(epoch)
            print(f"[Epoch {epoch}] train_loss = {train_loss:.4f}")

            recall20 = self.evaluate(self.val_dataset, k_list=(20,))["Recall@20"]
            print(f"[Epoch {epoch}] Valid Recall@20 = {recall20:.4f}")
            if recall20 > best_recall20:
                best_recall20, best_epoch = recall20, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            elif epoch - best_epoch >= self.config.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {self.config.patience} epochs).")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"Loaded best model from epoch {best_epoch} with Recall@20={best_recall20:.4f}")
        self.best_epoch, self.best_recall20 = best_epoch, best_recall20
        return best_epoch, best_recall20

    def test_and_save(self, result_json):
        k_list = (1, 5, 10, 20, 40, 50)
        metrics = self.evaluate(self.test_dataset, k_list=k_list)
        print(f"Test MRR: {metrics['MRR']:.4f}")
        for k in k_list:
            print(f"Test Recall@{k}: {metrics[f'Recall@{k}']:.4f}   MRR@{k}: {metrics[f'MRR@{k}']:.4f}   "
                  f"NDCG@{k}: {metrics[f'NDCG@{k}']:.4f}   Precision@{k}: {metrics[f'Precision@{k}']:.4f}")
        print(f"best valid Recall@20 = {self.best_recall20:.4f} at epoch {self.best_epoch}")

        payload = {
            "status": "complete",
            "dataset": self.config.dataset,
            "model": "GTSFRec",
            "seed": self.config.seed,
            "best_epoch": self.best_epoch,
            "best_valid_recall_at_20": self.best_recall20,
            "metrics": metrics,
            "config": vars(self.config),
            "finished_at": datetime.now().astimezone().isoformat(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(result_json)), exist_ok=True)
        with open(result_json + ".tmp", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        os.replace(result_json + ".tmp", result_json)
        print(f"Saved json results to {result_json}")
        return metrics
