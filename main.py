import argparse
import random

import numpy as np
import torch

from dataloader import build_datasets, build_norm_adj
from models import GTSFRec
from trainer import Trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description="GTSFRec (paper_v1 setting as defaults)")
    p.add_argument("--dataset", type=str, required=True,
                   help="ml-1m, amazon-2014/beauty, amazon-2014/toys, amazon-2014/video")
    p.add_argument("--data_dir", type=str, default="data/")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--result_json", type=str, required=True)

    # training
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20, help="early stopping on valid Recall@20")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_neg", type=int, default=30)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--neg_exclude", type=str, default="all", choices=["all", "train"],
                   help="items never sampled as training negatives: all = train+valid+test , train = train items only")

    # model
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--max_seq_len", type=int, default=100)
    p.add_argument("--gcn_layers", type=int, default=2)
    p.add_argument("--tsf_heads", type=int, default=4)
    p.add_argument("--tsf_layers", type=int, default=2)
    p.add_argument("--max_shift", type=int, default=4, help="BSA window half-width")
    p.add_argument("--dropout", type=float, default=0.3)

    # loss weights
    p.add_argument("--lambda_time_bpr", type=float, default=0.05)
    p.add_argument("--lambda_graph_bpr", type=float, default=0.0)
    p.add_argument("--lambda_view_cl", type=float, default=0.1)
    return p.parse_args()


def main():
    config = parse_args()
    set_seed(config.seed)
    config.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Dataset: {config.dataset}, Model: GTSFRec")

    train_ds, val_ds, test_ds, num_users, num_items = build_datasets(
        config.data_dir, config.dataset, config.max_seq_len, config.num_neg,
        neg_exclude=config.neg_exclude,
    )
    print(f"num_users: {num_users} num_items: {num_items} graph edges: {len(train_ds.user_item_pairs)}")
    norm_adj = build_norm_adj(train_ds.user_item_pairs, num_users, num_items)

    model = GTSFRec(config, num_users, num_items, norm_adj)
    trainer = Trainer(config, model, train_ds, val_ds, test_ds)
    trainer.fit()
    trainer.test_and_save(config.result_json)


if __name__ == "__main__":
    main()
