import gzip
import json
import pandas as pd
from pathlib import Path

def load_amazon_gz(path: str):
    """
    reviews_xxx_5.json.gz → DataFrame(uid, sid, timestamp)
    """
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            uid = j["reviewerID"]
            sid = j["asin"]
            ts = int(j["unixReviewTime"])
            rows.append((uid, sid, ts))

    df = pd.DataFrame(rows, columns=["uid", "sid", "timestamp"])
    return df


def reindex_ids(df: pd.DataFrame):

    df = df.sort_values(["uid", "timestamp"]).reset_index(drop=True)

    unique_users = df["uid"].unique()
    unique_items = df["sid"].unique()

    user2new = {u: i + 1 for i, u in enumerate(unique_users)}
    item2new = {s: i + 1 for i, s in enumerate(unique_items)}

    df["uid"] = df["uid"].map(user2new)
    df["sid"] = df["sid"].map(item2new)

    user_map = pd.DataFrame(
        [(u, new_u) for u, new_u in user2new.items()],
        columns=["orig_uid", "new_uid"]
    )
    item_map = pd.DataFrame(
        [(s, new_s) for s, new_s in item2new.items()],
        columns=["orig_sid", "new_sid"]
    )

    return df, user_map, item_map

def process_amazon_dataset(input_path: str, output_dir: str, name: str):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {input_path} ...")
    df = load_amazon_gz(input_path)

    df = df.drop_duplicates(subset=["uid", "sid", "timestamp"])

    df, user_map, item_map = reindex_ids(df)

    df.to_csv(output_dir / f"{name}.csv", index=False)
    user_map.to_csv(output_dir / f"{name}_user_map.csv", index=False)
    item_map.to_csv(output_dir / f"{name}_item_map.csv", index=False)

    print(f"[{name}] interactions: {len(df)}")
    print(f"[{name}] users: {user_map.shape[0]}, items: {item_map.shape[0]}")
    print(f"Saved to: {output_dir / f'{name}.csv'}")

if __name__ == "__main__":

    process_amazon_dataset("amazon-2014/All_Beauty_5.json.gz", "amazon-2014", "beauty")
    process_amazon_dataset("amazon-2014/Toys_and_Games_5.json.gz", "amazon-2014", "toys")
    process_amazon_dataset("amazon-2014/Video_Games_5.json.gz", "amazon-2014", "video")
