import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SeqDataset(Dataset):
    def __init__(self, samples, user_pos_items, num_items, max_seq_len, num_neg):
        self.samples = samples
        self.user_pos_items = user_pos_items
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.num_neg = num_neg

        pairs = []
        for u, seq, pos in samples:
            pairs.extend((u, it) for it in seq if it != 0)
            if pos != 0:
                pairs.append((u, pos))
        self.user_item_pairs = list(set(pairs))  # graph edges (train split only)

    def __len__(self):
        return len(self.samples)

    def _neg_sample(self, user, pos_item):
        while True:
            neg = np.random.randint(1, self.num_items)
            if neg != pos_item and neg not in self.user_pos_items[user]:
                return int(neg)

    def __getitem__(self, idx):
        user, seq, pos_item = self.samples[idx]
        seq = seq[-self.max_seq_len:]
        if self.num_neg == 0:  # valid/test: full ranking, no negatives
            return {"user": user, "item_seq": seq, "pos_item": pos_item, "neg_item": []}

    
        for target in seq[1:] + [pos_item]:
            self._neg_sample(user, target)

        negs = set()
        while len(negs) < self.num_neg:
            negs.add(self._neg_sample(user, pos_item))

        return {"user": user, "item_seq": seq, "pos_item": pos_item, "neg_item": list(negs)}

    def collate_fn(self, batch):
        L = self.max_seq_len
        return {
            "user": torch.tensor([b["user"] for b in batch], dtype=torch.long),
            "item_seq": torch.tensor([b["item_seq"] + [0] * (L - len(b["item_seq"])) for b in batch],
                                     dtype=torch.long),
            "seq_len": torch.tensor([len(b["item_seq"]) for b in batch], dtype=torch.long),
            "pos_item": torch.tensor([b["pos_item"] for b in batch], dtype=torch.long),
            "neg_item": torch.tensor([b["neg_item"] for b in batch], dtype=torch.long),
        }


def _load_interactions(data_dir, dataset):
    """data.csv or RecBole .inter -> DataFrame[uid, sid, timestamp]."""
    csv_path = os.path.join(data_dir, dataset, "data.csv")
    inter_path = os.path.join(data_dir, dataset, f"{dataset}.inter")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    elif os.path.exists(inter_path):
        df = pd.read_csv(inter_path, sep="\t").rename(columns={
            "user_id:token": "uid", "item_id:token": "sid", "timestamp:float": "timestamp",
        })
    else:
        raise FileNotFoundError(f"Cannot find data file:\n{csv_path}\n{inter_path}")
    df = df[["uid", "sid", "timestamp"]].copy()
    df["timestamp"] = (df["timestamp"] - df["timestamp"].min()) / (10 * 3600)  # as in paper_v1
    return df


def build_datasets(data_dir, dataset, max_seq_len, num_neg, neg_exclude="all"):
    if neg_exclude not in ("all", "train"):
        raise ValueError("neg_exclude must be 'all' or 'train'")
    df = _load_interactions(data_dir, dataset)

    # users 0..U-1, items 1..I-1 (0 = padding)
    df["uid"], user_index = pd.factorize(df["uid"])
    df["sid"], _ = pd.factorize(df["sid"])
    df["sid"] = df["sid"] + 1
    num_users = len(user_index)
    num_items = int(df["sid"].max()) + 1

    user2seq = defaultdict(list)
    df = df.sort_values(["uid", "timestamp"])  # same sort as paper_v1
    for uid, sid in zip(df["uid"].values, df["sid"].values):
        user2seq[int(uid)].append(int(sid))

    train_samples, val_samples, test_samples = [], [], []
    user_pos_items = defaultdict(set)   # train + valid + test items (evaluation)
    train_items = defaultdict(set)      # train items only
    for uid, sids in user2seq.items():
        if len(sids) < 3:
            continue
        train_sids, val_item, test_item = sids[:-2], sids[-2], sids[-1]
        for idx in range(1, len(train_sids)):
            train_samples.append((uid, train_sids[:idx], train_sids[idx]))
        val_samples.append((uid, train_sids, val_item))
        test_samples.append((uid, train_sids + [val_item], test_item))
        train_items[uid].update(train_sids)
        user_pos_items[uid].update(train_sids)
        user_pos_items[uid].update((val_item, test_item))

    train_exclude = user_pos_items if neg_exclude == "all" else train_items
    train = SeqDataset(train_samples, train_exclude, num_items, max_seq_len, num_neg)
    val = SeqDataset(val_samples, user_pos_items, num_items, max_seq_len, 0)
    test = SeqDataset(test_samples, user_pos_items, num_items, max_seq_len, 0)
    return train, val, test, num_users, num_items


def build_norm_adj(user_item_pairs, num_users, num_items):
    """Symmetric-normalized user-item adjacency D^-1/2 A D^-1/2 (LightGCN)."""
    num_nodes = num_users + num_items
    pairs = np.asarray(user_item_pairs, dtype=np.int64)
    u, i = pairs[:, 0], pairs[:, 1] + num_users
    # same edge order as paper_v1: (u, i), (i, u) per pair
    rows = np.stack([u, i], axis=1).reshape(-1)
    cols = np.stack([i, u], axis=1).reshape(-1)
    indices = torch.from_numpy(np.stack([rows, cols]))
    values = torch.ones(indices.size(1), dtype=torch.float32)

    adj = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes))
    deg = torch.sparse.sum(adj, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    norm_values = deg_inv_sqrt[indices[0]] * values * deg_inv_sqrt[indices[1]]
    return torch.sparse_coo_tensor(indices, norm_values, (num_nodes, num_nodes))
