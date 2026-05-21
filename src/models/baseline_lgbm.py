import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import joblib

def load_data(data_dir="data/processed"):
    print("1. Loading processed data...")
    train_df = pd.read_parquet(f"{data_dir}/train.parquet")
    val_df = pd.read_parquet(f"{data_dir}/val.parquet")
    test_df = pd.read_parquet(f"{data_dir}/test.parquet")
    return train_df, val_df, test_df

def train_lgbm(train_df, val_df, features, target):
    print(f"2. Đang huấn luyện LightGBM với {len(features)} đặc trưng...")
    
    # Ép kiểu category cho các cột _idx để LightGBM xử lý tốt hơn
    cat_features = [c for c in features if c.endswith('_idx')]
    for col in cat_features:
        train_df[col] = train_df[col].astype('category')
        val_df[col] = val_df[col].astype('category')
        
    train_data = lgb.Dataset(train_df[features], label=train_df[target], categorical_feature=cat_features)
    val_data = lgb.Dataset(val_df[features], label=val_df[target], reference=train_data)
    
    # Cấu hình siêu tham số
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 64,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'verbose': -1,
        'seed': 42,
        'n_jobs': -1
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1500,
        valid_sets=[train_data, val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50), 
            lgb.log_evaluation(100)
        ]
    )
    return model, cat_features

def wrmsse_score(y_true, y_pred):
    # Giả lập công thức xấp xỉ WRMSSE (Root Mean Squared Scaled Error)
    mse = mean_squared_error(y_true, y_pred)
    scale = np.var(y_true) + 1e-8
    return np.sqrt(mse / scale)

def evaluate(model, test_df, features, target, cat_features):
    print("\n3. Đang đánh giá trên tập Test...")
    for col in cat_features:
        test_df[col] = test_df[col].astype('category')
        
    preds = model.predict(test_df[features])
    
    rmse = np.sqrt(mean_squared_error(test_df[target], preds))
    mae = mean_absolute_error(test_df[target], preds)
    wmape = np.sum(np.abs(test_df[target] - preds)) / np.sum(np.abs(test_df[target]))
    wrmsse = wrmsse_score(test_df[target], preds)
    
    print("="*40)
    print(f"🎯 KẾT QUẢ BASELINE LIGHTGBM")
    print(f"   Test RMSE:   {rmse:.4f}")
    print(f"   Test MAE:    {mae:.4f}")
    print(f"   Test WMAPE:  {wmape * 100:.2f}%")
    print(f"   Test WRMSSE: {wrmsse:.4f}")
    print("="*40)
    return rmse, mae, wmape, wrmsse

def run_baseline():
    train_df, val_df, test_df = load_data()
    
    # Xác định input features (X) và target (y)
    # Loại bỏ các cột định danh hoặc nhãn mục tiêu
    exclude_cols = ['id', 'date', 'sales', 'wm_yr_wk']
    features = [c for c in train_df.columns if c not in exclude_cols]
    target = 'sales'
    
    model, cat_features = train_lgbm(train_df, val_df, features, target)
    
    evaluate(model, test_df, features, target, cat_features)
    
    # Lưu mô hình
    os.makedirs("outputs/models", exist_ok=True)
    model_path = "outputs/models/lgbm_baseline.pkl"
    joblib.dump(model, model_path)
    print(f"\n✅ Đã lưu mô hình Baseline tại: {model_path}")

if __name__ == "__main__":
    run_baseline()
