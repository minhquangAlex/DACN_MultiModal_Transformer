import pandas as pd
import numpy as np
import gc
from pathlib import Path
import os

def reduce_mem_usage(df, verbose=True):
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024**2    
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)    
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose: 
        print(f'Mem. usage decreased to {end_mem:5.2f} Mb')
    return df

def build_features(data_dir="data/minimize", out_dir="data/processed"):
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    print("1. Đang load dữ liệu subset...")
    sales = pd.read_csv(data_path / "sales_sub.csv")
    calendar = pd.read_csv(data_path / "calendar_sub.csv")
    prices = pd.read_csv(data_path / "sell_prices_sub.csv")
    
    print("2. Chuyển đổi định dạng Sales (Melt)...")
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    grid_df = pd.melt(sales, id_vars=id_cols, var_name='d', value_name='sales')
    grid_df = reduce_mem_usage(grid_df)
    del sales
    gc.collect()
    
    print("3. Kết hợp Calendar...")
    cal_features = ['date', 'wm_yr_wk', 'd', 'event_name_1', 'event_type_1', 'snap_CA', 'snap_TX', 'snap_WI']
    calendar = calendar[cal_features]
    calendar['date'] = pd.to_datetime(calendar['date'])
    grid_df = grid_df.merge(calendar, on='d', how='left')
    del calendar
    gc.collect()
    
    grid_df['snap'] = 0
    grid_df.loc[grid_df['state_id'] == 'CA', 'snap'] = grid_df.loc[grid_df['state_id'] == 'CA', 'snap_CA']
    grid_df.loc[grid_df['state_id'] == 'TX', 'snap'] = grid_df.loc[grid_df['state_id'] == 'TX', 'snap_TX']
    grid_df.loc[grid_df['state_id'] == 'WI', 'snap'] = grid_df.loc[grid_df['state_id'] == 'WI', 'snap_WI']
    grid_df.drop(['snap_CA', 'snap_TX', 'snap_WI'], axis=1, inplace=True)
    grid_df['snap'] = grid_df['snap'].astype(np.int8)
    
    print("4. Kết hợp Giá (Sell Prices)...")
    prices = reduce_mem_usage(prices)
    grid_df = grid_df.merge(prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')
    del prices
    gc.collect()
    
    print("5. Xây dựng Lag, Rolling & Trend Features...")
    grid_df = grid_df.sort_values(['id', 'date'])
    for lag in [7, 14, 28]:
        grid_df[f'lag_{lag}'] = grid_df.groupby('id')['sales'].shift(lag).astype(np.float16)
    for w in [7, 28]:
        grid_df[f'rolling_mean_{w}'] = grid_df.groupby('id')['lag_7'].transform(lambda x: x.rolling(w).mean()).astype(np.float16)
        grid_df[f'rolling_std_{w}']  = grid_df.groupby('id')['lag_7'].transform(lambda x: x.rolling(w).std()).astype(np.float16)
    grid_df['trend_7_28'] = ((grid_df['lag_7'] - grid_df['lag_28']) / (grid_df['lag_28'] + 1e-5)).astype(np.float16)
    
    print("6. Cyclical Encoding & Event One-Hot...")
    grid_df['day_of_week'] = grid_df['date'].dt.dayofweek.astype(np.int8)
    grid_df['month'] = grid_df['date'].dt.month.astype(np.int8)
    grid_df['sin_day_of_week'] = np.sin(2 * np.pi * grid_df['day_of_week'] / 7).astype(np.float16)
    grid_df['cos_day_of_week'] = np.cos(2 * np.pi * grid_df['day_of_week'] / 7).astype(np.float16)
    grid_df['sin_month'] = np.sin(2 * np.pi * grid_df['month'] / 12).astype(np.float16)
    grid_df['cos_month'] = np.cos(2 * np.pi * grid_df['month'] / 12).astype(np.float16)
    
    grid_df['event_name_1'] = grid_df['event_name_1'].fillna('No Event')
    grid_df['event_type_1'] = grid_df['event_type_1'].fillna('No Event')
    grid_df['event_name_1_idx'] = grid_df['event_name_1'].astype('category').cat.codes
    grid_df['event_type_1_idx'] = grid_df['event_type_1'].astype('category').cat.codes
    
    print("7. Price Change & Promo Detection...")
    grid_df['sell_price'].fillna(grid_df.groupby(['store_id', 'item_id'])['sell_price'].transform('mean'), inplace=True)
    grid_df['price_change_w1'] = (grid_df['sell_price'] / grid_df.groupby(['id'])['sell_price'].shift(7) - 1).astype(np.float16)
    grid_df['price_avg_year'] = grid_df.groupby(['id'])['sell_price'].transform(lambda x: x.rolling(365, min_periods=1).mean()).astype(np.float16)
    grid_df['price_ratio_year'] = (grid_df['sell_price'] / grid_df['price_avg_year']).astype(np.float16)
    grid_df['is_promo'] = (grid_df['price_ratio_year'] < 0.95).astype(np.int8)
    
    print("8. Label Encoding...")
    for col in ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']:
        grid_df[f'{col}_idx'] = grid_df[col].astype('category').cat.codes
        
    print("9. Split Train/Val/Test...")
    grid_df.dropna(subset=['lag_28'], inplace=True)
    grid_df.fillna(0, inplace=True)
    
    max_date = grid_df['date'].max()
    test_start = max_date - pd.Timedelta(days=27)
    val_start = test_start - pd.Timedelta(days=28)
    
    train_mask = grid_df['date'] < val_start
    val_mask = (grid_df['date'] >= val_start) & (grid_df['date'] < test_start)
    test_mask = grid_df['date'] >= test_start
    
    train_df = grid_df[train_mask]
    val_df = grid_df[val_mask]
    test_df = grid_df[test_mask]
    
    print("10. Lưu ra file Parquet...")
    cols_to_drop = ['d', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'event_name_1', 'event_type_1']
    train_df.drop(columns=cols_to_drop).to_parquet(out_path / 'train.parquet', index=False)
    val_df.drop(columns=cols_to_drop).to_parquet(out_path / 'val.parquet', index=False)
    test_df.drop(columns=cols_to_drop).to_parquet(out_path / 'test.parquet', index=False)
    
    print(f"Xong! Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

if __name__ == "__main__":
    build_features()
