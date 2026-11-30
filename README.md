# Fall Detection from Surveillance Video — Nhóm 05

Repo: https://github.com/ducqwang/FallDetection

Hệ thống nhận diện người té ngã trong video.
Môn: Một số vấn đề chọn lọc về Thị giác máy tính — MAT3563 (2026–2027).

- **Thành viên:** Hoàng Minh Quang (23001917), Nguyễn Đức Quang (23001918), Hà Minh Quang (23001916).
- **Dữ liệu:** ~200 video nhóm tự quay (`nhom05`) + 100 video công khai URFD / Le2i (chỉ thêm vào tập test).
- **Hạ tầng:** toàn bộ code là Kaggle Notebook tự chứa (không import module ngoài), chạy bằng GPU T4 trên Kaggle.

## Hai mô hình

| # | Mô hình | Mức xử lý | Notebook |
|---|---------|-----------|----------|
| M1 | YOLO11s (detection 2 lớp `fallen` / `not_fallen`) + luật thời gian mức video | Ảnh → video | [`m1_yolo11/yolo11-falldet.ipynb`](m1_yolo11/yolo11-falldet.ipynb) |
| M2 | MobileNetV4-Conv-Small + LSTM (E1 frozen, E2 fine-tune) | Clip 16 frame | [`m2_cnn_lstm/cnn_lstm.ipynb`](m2_cnn_lstm/cnn_lstm.ipynb) |

## Cấu trúc thư mục

```
FallDetection/
├── README.md                 # file này
├── requirements.txt          # thư viện dùng trong các notebook
├── data/                     # Chuẩn bị dữ liệu + EDA (B1–B5)
│   ├── README.md             # quy trình chi tiết từng bước, link Kaggle đã chạy
│   ├── notebooks/
│   │   ├── 1_prepare_dataset.ipynb        # B3a: chuẩn hoá video tự quay
│   │   ├── 2_step1_split.ipynb            # B3b: chia train/val/test theo video
│   │   ├── 3_step3_pack_data.ipynb        # B3c: đóng gói ảnh YOLO + clip CNN+LSTM
│   │   ├── 4_step4_merge_external.ipynb   # B4 : thêm URFD/Le2i vào test → Nhom05_ready
│   │   └── 5_eda_dimred.ipynb             # B5 : EDA + PCA / t-SNE / UMAP
│   ├── inputs/               # nhãn gán tay, bản chốt (splits.csv, fall_events_filled.csv, ...)
│   └── eda_results/          # output B5: figures/, tables/, SUMMARY.md
├── m1_yolo11/                # Mô hình 1
│   ├── README.md
│   ├── yolo11-falldet.ipynb
│   └── output/               # báo cáo CSV, data*.yaml, runs/ (đường cong, confusion matrix, weights)
├── m2_cnn_lstm/              # Mô hình 2
│   ├── README.md
│   ├── cnn_lstm.ipynb
│   └── output/fall_midterm_mobilenetv4_lstm_eda_aware_v3/no_pca/
│       ├── E1_frozen/        # checkpoint, metrics, confusion matrix, demo mp4
│       ├── E2_finetune/
│       └── *.csv, *.png, summary.md      # so sánh E1 vs E2
└── docs/
    ├── report/               # báo cáo (LaTeX)
    └── slide/                # slide thuyết trình
```

Mỗi thư mục `output/` là bản tải về của `/kaggle/working` sau khi notebook tương ứng chạy xong,
giữ nguyên cấu trúc như trên Kaggle.

## Luồng dữ liệu

```
video tự quay ──► B3a ─► B3b ─► (gán nhãn tay) ─► B3c ──┐
URFD + Le2i ───► B2 (nhom05-falldet-processed) ─────────┴─► B4 ─► Nhom05_ready/
                                                                   ├─► B5  EDA            (data/)
                                                                   ├─► M1  YOLO11         (m1_yolo11/)
                                                                   └─► M2  CNN + LSTM     (m2_cnn_lstm/)
```

- Chia tập **theo video**: train 144, val 27, test 126 (26 tự quay + 59 Le2i + 41 URFD). Train/val chỉ có video tự quay.
- Cả hai mô hình dùng đúng bản chia này, chọn ngưỡng trên val, chạy test một lần và báo cáo test tách theo nguồn `nhom05` / `le2i` / `urfd`.

## Cách chạy lại trên Kaggle

1. Chạy các notebook trong `data/notebooks/` theo thứ tự ở [`data/README.md`](data/README.md) để có `Nhom05_ready/`.
2. Mở notebook M1 hoặc M2 trên Kaggle → **Add Input** output `Nhom05_ready` → bật **GPU T4** + **Internet**.
3. **Save Version → Save & Run All**. Notebook tự dò input trong `/kaggle/input` và ghi kết quả vào `/kaggle/working`.

Không cần `pip install -r requirements.txt` trên Kaggle (sẽ ghi đè torch có sẵn); notebook tự cài gói còn thiếu (`ultralytics`, `timm`).

## Trọng số đã huấn luyện

| Mô hình | File |
|---|---|
| M1 YOLO11s | [`m1_yolo11/output/runs/yolo11s_fall/weights/best.pt`](m1_yolo11/output/runs/yolo11s_fall/weights/best.pt) |
| M2 E1 (frozen) | [`m2_cnn_lstm/output/.../E1_frozen/best_checkpoint.pth`](m2_cnn_lstm/output/fall_midterm_mobilenetv4_lstm_eda_aware_v3/no_pca/E1_frozen/best_checkpoint.pth) |
| M2 E2 (fine-tune) | [`m2_cnn_lstm/output/.../E2_finetune/best_checkpoint.pth`](m2_cnn_lstm/output/fall_midterm_mobilenetv4_lstm_eda_aware_v3/no_pca/E2_finetune/best_checkpoint.pth) |

> Không đưa lên git (xem `.gitignore`): `last.pt`, video demo `*.mp4`, file `*.zip`.
> Các file này vẫn nằm trong thư mục nộp bài và trong output của từng notebook trên Kaggle.
