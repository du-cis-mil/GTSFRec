# GTSFRec

Research code for **GTSFRec: Score-Level Fusion of Graph and Temporal Signals in Sequential Recommendation**.

GTSFRec combines collaborative signals from a user–item graph with temporal patterns in each
user's interaction sequence, and fuses the two at the score level for next-item recommendation.
The model has three components:

- **Graph branch.** LightGCN on the user–item interaction graph builds the user and item embeddings.
- **Temporal branch.** A transformer encoder with Bounded-Shift Attention (BSA) encodes the
  interaction sequence; each position attends only to positions within a window of ±Δ.
- **Score fusion.** An MLP maps the pair (sequential score, graph score) to the final score.
  Training uses a multi-negative BPR loss on the fused score, an auxiliary BPR loss on the
  temporal branch, and a view-level consistency loss between the two branches.

## Installation

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch          # choose the CUDA build for your system
python -m pip install -r requirements.txt
```

The experiments were run with Python 3.12, PyTorch 2.6, NumPy 1.26 and pandas 2.2 on a single GPU.

## Data

The experiments use MovieLens-1M and four Amazon 2014 categories (Beauty, Sports and Outdoors,
Toys and Games, Video Games). The source datasets are distributed by their respective providers.
Place one interaction file per dataset under `data/`:

```
data/
└── amazon-2014/
    ├── beauty/data.csv
    ├── toys/data.csv
    └── video/data.csv
```

Each `data.csv` has the columns `uid,sid,timestamp`, one row per interaction. Users and items are
re-indexed when the data are loaded. For each user, the last item is the test target, the second
last is the validation target, and the rest form the training sequence; users with fewer than
three interactions are dropped.

## Run the experiments

From the repository root, train and evaluate GTSFRec for each dataset and seed:

```bash
python main.py --dataset "amazon-2014/${ds}" --seed "$seed" --weight_decay 1e-4 --result_json "results/seed${seed}/amazon-2014/${ds}.json"
```

## Code structure

| File | Content |
|---|---|
| `main.py` | Arguments and entry point |
| `dataloader.py` | Data split, negative sampling, LightGCN adjacency matrix |
| `models/graph_tsf.py` | GTSFRec model, losses and full-catalog scoring |
| `models/bsa.py` | Temporal branch with Bounded-Shift Attention |
| `models/fusion.py` | Score fusion MLP and view-level consistency loss |
| `trainer.py` | Training, early stopping and evaluation |

## Citation and license

See `CITATION.cff` for citation details and `LICENSE` for the license terms.


