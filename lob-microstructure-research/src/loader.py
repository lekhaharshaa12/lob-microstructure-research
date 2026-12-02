from pathlib import Path
import numpy as np
import pandas as pd

MSG_COLS = ["time", "event_type", "order_id", "size", "price", "direction"]
SENTINEL_THRESHOLD = 999_999_999


def make_orderbook_columns(levels: int) -> list[str]:
    """Generate LOBSTER orderbook column names for N price levels."""
    cols = []
    for i in range(1, levels + 1):
        cols.extend([f"ask_p{i}", f"ask_v{i}", f"bid_p{i}", f"bid_v{i}"])
    return cols


def load_and_clean_lobster(
    msg_path: Path,
    book_path: Path,
    levels: int = 10,
) -> pd.DataFrame:
    """Load, align, filter, and clean paired LOBSTER message and orderbook CSVs."""
    # 1. Load both headerless CSV files
    msg_df = pd.read_csv(msg_path, header=None, names=MSG_COLS)
    book_df = pd.read_csv(book_path, header=None, names=make_orderbook_columns(levels))

    if len(msg_df) != len(book_df):
        raise ValueError(
            f"Row mismatch: message file has {len(msg_df)} rows, "
            f"orderbook file has {len(book_df)} rows."
        )

    # 2. Merge side-by-side
    df = pd.concat([msg_df, book_df], axis=1)
    print(f"Raw rows loaded: {len(df):,}")

    # 3. Filter regular trading hours (09:35:00 to 15:55:00) and remove trading halts (event_type == 7)
    session_mask = (
        (df["time"] >= 34500.0)
        & (df["time"] <= 57300.0)
        & (df["event_type"] != 7)
    )
    df = df[session_mask].copy()
    print(f"After session & halt filter: {len(df):,}")

    # 4. Drop rows with invalid, crossed, or empty Level-1 (top-of-book) quotes
    l1_mask = (
        (df["ask_p1"] > df["bid_p1"])
        & (df["ask_v1"] > 0)
        & (df["bid_v1"] > 0)
        & (df["ask_p1"].abs() < SENTINEL_THRESHOLD)
        & (df["bid_p1"].abs() < SENTINEL_THRESHOLD)
    )
    df = df[l1_mask].copy()
    print(f"After Level-1 sanity filter: {len(df):,}")

    # 5. Replace dummy sentinel prices (+/- 9999999999) in deeper levels with NaN
    price_cols = (
        [f"ask_p{i}" for i in range(1, levels + 1)]
        + [f"bid_p{i}" for i in range(1, levels + 1)]
    )
    for col in price_cols:
        sentinel_mask = df[col].abs() >= SENTINEL_THRESHOLD
        if sentinel_mask.any():
            df[col] = df[col].astype(float)
            df.loc[sentinel_mask, col] = np.nan

    # 6. Add baseline helper columns
    df["mid_price"] = (df["ask_p1"] + df["bid_p1"]) / 2.0
    df["spread_ticks"] = df["ask_p1"] - df["bid_p1"]

    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    data_dir = Path("data")

    # Update these filenames to match the files in your data/ folder
    msg_file = data_dir / "AAPL_2012-06-21_34200000_57600000_message_10.csv"
    book_file = data_dir / "AAPL_2012-06-21_34200000_57600000_orderbook_10.csv"
    out_file = data_dir / "clean_amzn.parquet"

    clean_df = load_and_clean_lobster(msg_file, book_file, levels=10)

    print("\nSummary statistics:")
    print(clean_df[["time", "mid_price", "spread_ticks"]].describe())

    clean_df.to_parquet(out_file, index=False)
    print(f"\nSaved {len(clean_df):,} clean rows to {out_file}")
