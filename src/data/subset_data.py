"""
src/data/subset_data.py  (v2)
────────────────────────────────────────────────────────────────
Script thu hẹp dữ liệu M5 Forecasting về ~60 MB để train model.

Chiến lược:
  - Giữ nguyên : 10 stores (CA_1..4, TX_1..3, WI_1..3)
  - Giữ nguyên : 3 categories (FOODS, HOBBIES, HOUSEHOLD)
  - Số ngày    : 730 ngày gần nhất (~2 năm, d_1184 → d_1913)
  - Items      : 45% random sample per dept (stratified)
                 → 1.370 unique items × 10 stores = 13.700 rows

Kết quả thực tế:
  sales_sub.csv             ~20 MB
  calendar_sub.csv           ~38 KB
  sell_prices_sub.csv       ~40 MB
  sample_submission_sub.csv  ~1 MB
  TỔNG                      ~60 MB  (từ ~129 MB, giảm 53%)

Chạy:
  python src/data/subset_data.py
  python src/data/subset_data.py --sample_pct 0.5 --n_days 365
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import os


def subset_data(
    raw_dir: str      = "data/raw",
    out_dir: str      = "data/minimize",
    n_days: int       = 730,
    sample_pct: float = 0.45,
    random_seed: int  = 42,
):
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("   THU HẸP DỮ LIỆU M5 FORECASTING  (v2)")
    print(f"   10 stores | 3 categories | {n_days} ngày | {int(sample_pct*100)}% items/dept")
    print("=" * 60)

    # ── Xác định khoảng ngày ────────────────────────────
    print("\n📂 Đang load sales để xác định cấu trúc...")
    sales_full = pd.read_csv(raw_dir / "sales_train_validation.csv")
    meta_cols  = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

    all_day_cols = [c for c in sales_full.columns if c.startswith("d_")]
    max_day      = max(int(c.split("_")[1]) for c in all_day_cols)
    start_d      = max_day - n_days + 1
    day_cols_sub = [c for c in all_day_cols if int(c.split("_")[1]) >= start_d]
    print(f"📅 Ngày: d_{start_d} → d_{max_day}  ({len(day_cols_sub)} ngày)")

    # ── Sample 45% unique items per dept (stratified) ──
    np.random.seed(random_seed)
    unique_items = sales_full[meta_cols].drop_duplicates("item_id")[["item_id", "dept_id"]]

    sampled_list = []
    print(f"\n🛒 Items sampled per dept ({int(sample_pct*100)}%):")
    for dept, grp in unique_items.groupby("dept_id"):
        n = max(1, int(len(grp) * sample_pct))
        s = grp.sample(n, random_state=random_seed)
        sampled_list.append(s)
        print(f"   {dept:<15} {n:>4} / {len(grp):>4}  ({n/len(grp)*100:.0f}%)")

    sampled     = pd.concat(sampled_list).reset_index(drop=True)
    sampled_ids = set(sampled["item_id"])
    n_stores    = sales_full["store_id"].nunique()
    print(f"   {'TOTAL':<15} {len(sampled_ids):>4} unique items  →  {len(sampled_ids)*n_stores:,} rows (×{n_stores} stores)")

    # ── [1/4] SALES ─────────────────────────────────────
    print(f"\n[1/4] Tạo sales_sub.csv ...")
    sub_sales = sales_full[
        sales_full["item_id"].isin(sampled_ids)
    ][meta_cols + day_cols_sub].reset_index(drop=True)
    sub_sales.to_csv(out_dir / "sales_sub.csv", index=False)
    s1 = os.path.getsize(out_dir / "sales_sub.csv") / 1024 / 1024
    print(f"   ✅ {len(sub_sales):,} rows × {len(day_cols_sub)+6} cols  →  {s1:.1f} MB")

    # ── [2/4] CALENDAR ──────────────────────────────────
    print(f"\n[2/4] Tạo calendar_sub.csv ...")
    calendar = pd.read_csv(raw_dir / "calendar.csv")
    cal_sub  = calendar[calendar["d"].isin(day_cols_sub)].copy()
    cal_sub.to_csv(out_dir / "calendar_sub.csv", index=False)
    s2 = os.path.getsize(out_dir / "calendar_sub.csv") / 1024
    print(f"   ✅ {len(cal_sub)} ngày  ({cal_sub['date'].min()} → {cal_sub['date'].max()})  →  {s2:.0f} KB")
    print(f"   Events: {cal_sub['event_name_1'].notna().sum()} ngày có sự kiện trong kỳ")

    # ── [3/4] SELL PRICES ───────────────────────────────
    print(f"\n[3/4] Tạo sell_prices_sub.csv ...")
    valid_weeks  = set(cal_sub["wm_yr_wk"].unique())
    valid_stores = set(sales_full["store_id"].unique())
    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    sub_prices = prices[
        prices["item_id"].isin(sampled_ids) &
        prices["store_id"].isin(valid_stores) &
        prices["wm_yr_wk"].isin(valid_weeks)
    ].reset_index(drop=True)
    sub_prices.to_csv(out_dir / "sell_prices_sub.csv", index=False)
    s3 = os.path.getsize(out_dir / "sell_prices_sub.csv") / 1024 / 1024
    print(f"   ✅ {len(sub_prices):,} rows  →  {s3:.1f} MB")

    # ── [4/4] SAMPLE SUBMISSION ─────────────────────────
    print(f"\n[4/4] Tạo sample_submission_sub.csv ...")
    submission = pd.read_csv(raw_dir / "sample_submission.csv")
    eval_ids   = set(sub_sales["id"].str.replace("_validation", "_evaluation"))
    sub_sub    = submission[submission["id"].isin(eval_ids)].reset_index(drop=True)
    sub_sub.to_csv(out_dir / "sample_submission_sub.csv", index=False)
    s4 = os.path.getsize(out_dir / "sample_submission_sub.csv") / 1024
    print(f"   ✅ {len(sub_sub):,} rows  →  {s4:.0f} KB")

    # ── TỔNG KẾT ────────────────────────────────────────
    total_mb = s1 + s3 + s2 / 1024 + s4 / 1024 / 1024
    print(f"\n{'='*60}")
    print(f"   TỔNG KẾT")
    print(f"{'='*60}")
    print(f"   {'sales_sub.csv':<35} {s1:>6.1f} MB")
    print(f"   {'calendar_sub.csv':<35} {s2:>6.0f} KB")
    print(f"   {'sell_prices_sub.csv':<35} {s3:>6.1f} MB")
    print(f"   {'sample_submission_sub.csv':<35} {s4:>6.0f} KB")
    print(f"   {'─'*45}")
    print(f"   {'TỔNG':<35} {total_mb:>6.1f} MB")
    print(f"\n   Gốc: ~129 MB  →  Sau thu hẹp: {total_mb:.1f} MB  ({total_mb/129*100:.0f}%)")
    print(f"\n✅ Xong! Dùng các file *_sub.csv trong notebooks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thu hẹp M5 dataset")
    parser.add_argument("--raw_dir",    default="data/raw",  help="Thư mục chứa file CSV gốc")
    parser.add_argument("--out_dir",    default="data/minimize",  help="Thư mục lưu file thu hẹp")
    parser.add_argument("--n_days",     default=730,  type=int,   help="Số ngày giữ lại (default: 730)")
    parser.add_argument("--sample_pct", default=0.45, type=float, help="% items sample per dept (default: 0.45)")
    parser.add_argument("--seed",       default=42,   type=int,   help="Random seed")
    args = parser.parse_args()

    subset_data(
        raw_dir     = args.raw_dir,
        out_dir     = args.out_dir,
        n_days      = args.n_days,
        sample_pct  = args.sample_pct,
        random_seed = args.seed,
    )