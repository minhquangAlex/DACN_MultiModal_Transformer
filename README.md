# Multimodal Transformer for M5 Forecasting

Đề tài: **Dự báo doanh số bán lẻ M5 sử dụng kiến trúc Multimodal Transformer**.

## 1. Giới thiệu (Introduction)

Bài toán: Dự báo doanh số bán lẻ theo từng mặt hàng/ngày tại chuỗi siêu thị Walmart (chuẩn M5 Forecasting).
- **Thách thức:** ~70% ngày có doanh số = 0 (zero-inflated); nhu cầu bị ảnh hưởng bởi nhiều nguồn thông tin đồng thời (giá, sự kiện, lịch, mùa vụ).
- **Kiến trúc đề xuất:** Multimodal Transformer hợp nhất 4 modality (Time Series, Price, Calendar, Categorical) qua cơ chế Attention.

### Kết quả nổi bật:
- Xây dựng pipeline tự động hóa trích xuất 27 đặc trưng (+5 đặc trưng nếu chạy notebook 2) từ 4 nguồn khác nhau.
- Mô hình Multimodal Transformer đạt WRMSSE **0.5889** trên tập kiểm thử.
- LightGBM Baseline đạt WRMSSE **0.4747**.

## 2. Cấu Trúc Thư Mục (Project Structure)
```text
d:\DACN_Multimodel_Transfomers\
│
├── data/                       # Chứa toàn bộ dữ liệu của dự án
│   ├── raw/                    # Dữ liệu gốc tải về từ Kaggle (hàng trăm MB)
│   ├── minimize/               # Tập dữ liệu thu hẹp sinh ra từ Giai đoạn 1 (~60MB)
│   └── processed/              # Dữ liệu đã Feature Engineering sẵn sàng để Train (GĐ 2)
│
├── notebooks/                  # Jupyter Notebooks phục vụ phân tích & hướng dẫn
│   ├── 01_EDA.ipynb            # Khám phá dữ liệu tập minimize
│   └── 02_feature_engineering.ipynb # Hướng dẫn từng bước Feature Engineering
│
├── src/                        # Chứa Source Code (Python scripts)
│   ├── data/                   
│   │   ├── subset_data.py      # Script thu hẹp dữ liệu gốc -> minimize
│   │   └── build_features.py   # Script thực hiện trích xuất đặc trưng -> processed
│   ├── models/                 # Chứa code mô hình (Baseline & Transformer)
│   └── utils/                  # Các hàm hỗ trợ dùng chung
│
├── outputs/                    # Lưu file mô hình sau khi train, biểu đồ đánh giá
├── report/                     # Thư mục chứa báo cáo đồ án, slide
└── roadmap.md                  # File tài liệu bạn đang đọc
```

---

## 3. Hướng dẫn chạy (How to Run)

### Môi trường yêu cầu:
- Python 3.10+
- PyTorch 2.0+, LightGBM, Pandas, Scikit-learn, Matplotlib, Seaborn

### Các bước thực hiện:

**Bước 1: Cài đặt và Tiền xử lý dữ liệu**
Chạy script để trích xuất đặc trưng và chia tập dữ liệu:
```bash
python src/data/build_features.py
```
*(Lưu ý: Dữ liệu thu hẹp đã được cung cấp sẵn trong data/minimize)*

**Bước 2: Huấn luyện Baseline (LightGBM)**
```ash
python src/models/baseline_lgbm.py
```

**Bước 3: Huấn luyện Multimodal Transformer**
```ash
python src/models/multimodal_transformer.py
```

**Bước 4: Đánh giá mô hình**
Mở và chạy file  notebooks/05_evaluation.ipynb để trực quan hóa hiệu năng mô hình, so sánh kết quả và phân tích Attention Weights.
