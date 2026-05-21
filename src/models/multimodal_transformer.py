import os
import gc
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ── Column groups (khớp với build_features.py) ──────────────
TS_COLS    = ['lag_7', 'lag_14', 'lag_28',
              'rolling_mean_7', 'rolling_mean_28',
              'rolling_std_7',  'rolling_std_28',
              'trend_7_28']
PRICE_COLS = ['sell_price', 'price_change_w1',
              'price_avg_year', 'price_ratio_year', 'is_promo']
CAT_COLS   = ['event_name_1_idx', 'event_type_1_idx',
              'item_id_idx', 'dept_id_idx', 'cat_id_idx',
              'store_id_idx', 'state_id_idx']
CAL_COLS   = ['snap', 'day_of_week', 'month',
              'sin_day_of_week', 'cos_day_of_week',
              'sin_month', 'cos_month']


# ═══════════════════════════════════════════════════════════════
# FIX 1 – Dataset với stratified sampling & Log Transformation
# ═══════════════════════════════════════════════════════════════

def df_to_tensors(df: pd.DataFrame):
    """Chuyển DataFrame → tuple of tensors. Áp dụng Log1p cho target."""
    # Đảm bảo dtype đúng trước khi convert
    for col in CAT_COLS:
        df[col] = df[col].astype(np.int64)

    ts    = torch.tensor(df[TS_COLS].values.astype(np.float32))
    price = torch.tensor(df[PRICE_COLS].values.astype(np.float32))
    cat   = torch.tensor(df[CAT_COLS].values.astype(np.int64))
    cal   = torch.tensor(df[CAL_COLS].values.astype(np.float32))
    
    # Kỹ thuật quan trọng: Log transformation cho target sales
    y_log = np.log1p(df['sales'].values.astype(np.float32))
    y     = torch.tensor(y_log)
    
    return ts, price, cat, cal, y


class SampledDataset(Dataset):
    """
    Mỗi epoch sample `sample_frac` của toàn bộ data.
    Gọi .resample() ở đầu mỗi epoch để shuffle lại subset.
    """
    def __init__(self, ts, price, cat, cal, y, sample_frac: float = 1.0):
        self.ts    = ts
        self.price = price
        self.cat   = cat
        self.cal   = cal
        self.y     = y
        self.sample_frac = sample_frac
        self.n_total = len(y)
        self.idx = torch.arange(self.n_total)
        if sample_frac < 1.0:
            self.resample()

    def resample(self):
        """Gọi ở đầu mỗi epoch khi sample_frac < 1."""
        n = max(1, int(self.n_total * self.sample_frac))
        self.idx = torch.randperm(self.n_total)[:n]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return (self.ts[j], self.price[j],
                self.cat[j], self.cal[j], self.y[j])


# ═══════════════════════════════════════════════════════════════
# MODEL (Kiến trúc cải tiến: d_model 128, nhead 8)
# ═══════════════════════════════════════════════════════════════

class MultimodalTransformer(nn.Module):
    """
    3 modality encoders → Transformer fusion → decoder.
    Nâng cấp d_model và xử lý Embedding sâu hơn cho Item_id.
    """
    def __init__(self, vocab_sizes, d_model: int = 128,
                 nhead: int = 8, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()

        # 1. Time Series Encoder
        self.ts_encoder = nn.Sequential(
            nn.Linear(len(TS_COLS), 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_model),
        )

        # 2. Price / Promo Encoder
        self.price_encoder = nn.Sequential(
            nn.Linear(len(PRICE_COLS), 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_model),
        )

        # 3. Calendar + Event Encoder (Dynamic Embedding sizes)
        self.embeddings = nn.ModuleList([
            # Item_id (idx 2) cần không gian embedding lớn hơn (32), các loại khác dùng 8
            nn.Embedding(vs + 1, 32 if vs > 1000 else 8) for vs in vocab_sizes
        ])
        
        # Tính toán tổng kích thước input cho cal_encoder
        emb_total_dim = sum([emb.embedding_dim for emb in self.embeddings])
        cal_total_input = emb_total_dim + len(CAL_COLS)

        self.cal_encoder = nn.Sequential(
            nn.Linear(cal_total_input, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_model),
        )

        # 4. Transformer Fusion
        enc_layer = nn.TransformerEncoderLayer(
            d_model        = d_model,
            nhead          = nhead,
            dim_feedforward= d_model * 4,
            dropout        = dropout,
            batch_first    = True,
            norm_first     = True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # 5. Output Decoder (với skip connection giúp gradient flow tốt hơn)
        self.decoder_fc1 = nn.Linear(d_model, 64)
        self.decoder_relu = nn.ReLU()
        self.decoder_drop = nn.Dropout(dropout)
        self.decoder_fc2 = nn.Linear(64, 1)
        # Skip projection: chiếu d_model → 1 để cộng trực tiếp
        self.decoder_skip = nn.Linear(d_model, 1, bias=False)

    def forward(self, ts, price, cat, cal):
        # --- Encode từng modality ---
        ts_emb    = self.ts_encoder(ts)            # [B, d_model]
        price_emb = self.price_encoder(price)      # [B, d_model]

        # Categorical embeddings
        cat_parts = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_emb   = torch.cat(cat_parts, dim=1)
        cal_input = torch.cat([cat_emb, cal], dim=1)
        cal_emb   = self.cal_encoder(cal_input)   # [B, d_model]

        # --- Transformer Fusion ---
        seq    = torch.stack([ts_emb, price_emb, cal_emb], dim=1)
        fused  = self.transformer(seq)
        pooled = fused.mean(dim=1)                # mean pooling

        # --- Decode (với residual skip) ---
        h   = self.decoder_drop(self.decoder_relu(self.decoder_fc1(pooled)))
        out = self.decoder_fc2(h) + self.decoder_skip(pooled)  # skip connection
        return out.squeeze(-1)    # [B] - log_sales space


# ═══════════════════════════════════════════════════════════════
# METRICS & INFERENCE (Cập nhật Inverse Log cho kết quả thực)
# ═══════════════════════════════════════════════════════════════

def compute_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Tính toán metrics trên không gian doanh số thực (expm1)."""
    # Đưa ngược về không gian doanh số thực
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    y_pred = np.clip(y_pred, 0, None)

    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    mae    = mean_absolute_error(y_true, y_pred)
    wmape  = (np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8))
    
    scale  = np.var(y_true) + 1e-8
    wrmsse = np.sqrt(mean_squared_error(y_true, y_pred) / scale)
    
    return dict(rmse=rmse, mae=mae,
                wmape=wmape * 100, wrmsse=wrmsse)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_preds, all_targets = [], []
    for ts, price, cat, cal, target in loader:
        out = model(ts.to(device), price.to(device),
                    cat.to(device),  cal.to(device))
        all_preds.append(out.cpu().numpy())
        all_targets.append(target.numpy())

    preds   = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return compute_metrics(targets, preds)

@torch.no_grad()
def predict(model, loader, device):
    """Hàm dự báo trả về mảng numpy ở không gian doanh số thực."""
    model.eval()
    all_preds = []
    for ts, price, cat, cal, _ in loader:
        out = model(ts.to(device), price.to(device),
                    cat.to(device), cal.to(device))
        all_preds.append(out.cpu().numpy())
    
    preds_log = np.concatenate(all_preds)
    return np.expm1(preds_log)


# ═══════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ═══════════════════════════════════════════════════════════════

def run_experiment(
    data_dir:      str   = "data/processed",
    model_dir:     str   = "outputs/models",
    # ── FIX 4: Tăng sample_frac để model thấy nhiều data hơn mỗi epoch ──
    sample_frac:   float = 0.35,  # 0.20→0.35: coverage tốt hơn, ổn định hơn
    # ── FIX 2: Giảm d_model/nhead để tăng tốc độ CPU 2-3x ──────────────
    d_model:       int   = 64,   # 128→64: nhanh hơn ~3x trên CPU
    nhead:         int   = 4,    # 8→4: phù hợp với d_model=64
    num_layers:    int   = 2,
    dropout:       float = 0.15, # Tăng nhẹ dropout vì sample_frac lớn hơn
    lr:            float = 5e-4, # Giảm LR ban đầu: ổn định hơn khi không restart
    batch_size:    int   = 8192, # 4096→8192: ít iteration hơn, nhanh hơn
    epochs:        int   = 50,   # Tăng epochs vì model nhỏ hơn cần thêm thời gian
    val_every:     int   = 2,
    patience:      int   = 6,    # 8→6: early stop sớm hơn khi model nhỏ
    num_workers:   int   = 0,
):
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n_threads = min(os.cpu_count() or 4, 8)
    torch.set_num_threads(n_threads)

    print("=" * 55)
    print("   MULTIMODAL TRANSFORMER  (v3 – Log-Target Optimized)")
    print("=" * 55)
    print(f"   Device     : {device} | Threads: {n_threads}")
    print()

    # ── Load data ─────────────────────────────────────────────
    print("[1/5] Load dữ liệu từ parquet...")
    train_df = pd.read_parquet(f"{data_dir}/train.parquet")
    val_df   = pd.read_parquet(f"{data_dir}/val.parquet")
    test_df  = pd.read_parquet(f"{data_dir}/test.parquet")

    # ── Vocab sizes ───────────────────────────────────────────
    vocab_sizes = [int(train_df[c].max()) + 1 for c in CAT_COLS]

    # ── Tensors ───────────────────────────────────────────────
    print("[2/5] Chuyển sang tensors & Applying Log1p...")
    train_tensors = df_to_tensors(train_df); del train_df; gc.collect()
    val_tensors   = df_to_tensors(val_df);   del val_df;   gc.collect()
    test_tensors  = df_to_tensors(test_df);  del test_df;  gc.collect()

    train_ds = SampledDataset(*train_tensors, sample_frac=sample_frac)
    val_ds   = TensorDataset(*val_tensors)
    test_ds  = TensorDataset(*test_tensors)

    _pin = device.type == 'cuda'
    val_loader   = DataLoader(val_ds,    batch_size=batch_size * 2,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=_pin)
    test_loader  = DataLoader(test_ds,   batch_size=batch_size * 2,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=_pin)

    # ── Model ─────────────────────────────────────────────────
    print("[3/5] Khởi tạo model...")
    model = MultimodalTransformer(
        vocab_sizes=vocab_sizes,
        d_model=d_model, nhead=nhead,
        num_layers=num_layers, dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # ── FIX 1: Dùng CosineAnnealingLR (1 chu kỳ duy nhất, không restart) ──
    # WarmRestarts gây hại: LR nhảy lại cao làm model "quên" kiến thức đã học.
    # Một chu kỳ decay mượt từ lr → eta_min trong suốt toàn bộ epochs.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    # Huber loss với delta=1.0 (tăng từ 0.5): ít nhạy cảm hơn với outliers zero-demand
    criterion = nn.HuberLoss(delta=1.0)

    # ── Training loop ─────────────────────────────────────────
    print("\n[4/5] Training...\n")
    print(f"{'Epoch':>5} {'Time':>6} {'TrainLoss':>10} "
          f"{'ValRMSE':>9} {'ValWMAPE':>9} {'ValWRMSSE':>10} {'LR':>8}")
    print("─" * 65)

    history = []
    # ── FIX 5: Dùng WRMSSE làm tiêu chí chọn best model (chuẩn M5) ──
    best_val_wrmsse = float('inf')
    no_improve      = 0
    best_ckpt     = os.path.join(model_dir, "multimodal_transformer_best.pth")

    # FIX TỐC ĐỘ: Tạo train_loader 1 lần, dùng resample() thay vì tạo lại
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=False,  # shuffle qua resample()
                              num_workers=num_workers, pin_memory=_pin)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        if sample_frac < 1.0:
            train_ds.resample()  # shuffle subset, không tạo lại DataLoader

        model.train()
        train_loss = 0.0
        for ts, price, cat, cal, target in train_loader:
            ts, price, cat, cal, target = (
                ts.to(device), price.to(device),
                cat.to(device), cal.to(device), target.to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            out  = model(ts, price, cat, cal)
            loss = criterion(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        elapsed     = time.time() - t0
        cur_lr      = optimizer.param_groups[0]['lr']

        epoch_log = {
            'epoch': epoch, 'train_loss': train_loss, 'lr': cur_lr,
            'val_rmse': None, 'val_wmape': None, 'val_wrmsse': None
        }

        # Cosine scheduler cập nhật mỗi epoch (không phụ thuộc validation)
        scheduler.step(epoch)

        if epoch % val_every == 0 or epoch == epochs:
            metrics   = evaluate(model, val_loader, device)
            val_rmse  = metrics['rmse']
            val_wrmsse = metrics['wrmsse']
            val_str   = (f"{val_rmse:9.4f} {metrics['wmape']:8.2f}% "
                         f"{val_wrmsse:10.4f}")

            epoch_log.update({
                'val_rmse':   val_rmse,
                'val_wmape':  metrics['wmape'],
                'val_wrmsse': val_wrmsse,
            })

            # ── FIX 5: Lưu checkpoint tốt nhất theo WRMSSE (chuẩn M5) ──
            if val_wrmsse < best_val_wrmsse:
                best_val_wrmsse = val_wrmsse
                no_improve      = 0
                torch.save({
                    'epoch':        epoch,
                    'state_dict':   model.state_dict(),
                    'val_rmse':     val_rmse,
                    'val_wrmsse':   val_wrmsse,
                    'vocab_sizes':  vocab_sizes,
                }, best_ckpt)
            else:
                no_improve += 1
        else:
            val_str = " " * 30
        
        history.append(epoch_log)
        print(f"{epoch:5d} {elapsed:5.1f}s {train_loss:10.4f} {val_str}  {cur_lr:.2e}")

        if no_improve >= patience:
            print(f"\n⏹  Early stopping tại epoch {epoch}")
            break

    pd.DataFrame(history).to_csv(os.path.join(model_dir, "transformer_training_log.csv"), index=False)

    # ── Test ──────────────────────────────────────────────────
    print("\n[5/5] Đánh giá trên tập Test (best checkpoint)...")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    test_metrics = evaluate(model, test_loader, device)

    print("\n" + "=" * 55)
    print("   KẾT QUẢ MULTIMODAL TRANSFORMER (FINAL)")
    print("=" * 55)
    print(f"   Best epoch    : {ckpt['epoch']}")
    print(f"   Val WRMSSE    : {ckpt.get('val_wrmsse', 'n/a')}")
    print(f"   Test RMSE     : {test_metrics['rmse']:.4f}")
    print(f"   Test MAE      : {test_metrics['mae']:.4f}")
    print(f"   Test WMAPE    : {test_metrics['wmape']:.2f}%")
    print(f"   Test WRMSSE   : {test_metrics['wrmsse']:.4f}")
    print("=" * 55)

    return test_metrics, model, test_loader


if __name__ == "__main__":
    run_experiment()