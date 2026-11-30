# M2 — MobileNetV4 + LSTM Fall Detection

Notebook: [`cnn_lstm.ipynb`](cnn_lstm.ipynb) (tự chứa, chạy trên Kaggle).

- **Input Kaggle:** Notebook Output [`minhquang2701/pack-data`](https://www.kaggle.com/code/minhquang2701/pack-data/output) (bộ `Nhom05_ready` của [`data/`](../data/README.md)), dùng thư mục `lstm/`: `index.csv` + clip `.npy` dạng `(16, 224, 224, 3)` uint8.
- **Máy:** GPU T4 + Internet (cài `timm`, tải pretrained `mobilenetv4_conv_small.e1200_r224_in1k`).
- **Nhãn clip:** `1 = Fall`, `0 = noFall`. Không chia lại train/val/test.

## Hai thực nghiệm

| | Backbone | Huấn luyện |
|---|---|---|
| **E1_frozen** | MobileNetV4 đóng băng, trích embedding một lần | chỉ LSTM |
| **E2_finetune** | MobileNetV4 mở khoá `blocks[-1]` + `conv_head` | CNN cuối + LSTM, độc lập với E1 |

Ngưỡng của mỗi thực nghiệm được chọn trên val; test chạy một lần sau khi đã khoá cả hai.

## Các bước trong notebook

1. Đọc và kiểm tra `index.csv` (không trùng video giữa các tập).
2. Thống kê dữ liệu, đối chiếu EDA, augmentation + sampler cân bằng.
3. Huấn luyện E1, E2.
4. Phân tích val (chọn ngưỡng), rồi test: metrics, ROC/PR, ví dụ TP/FP/TN/FN, tách theo nguồn và kiểu ngã.
5. Benchmark thời gian suy luận một clip, xuất video demo.
6. So sánh E1 vs E2.

## Output (`output/fall_midterm_mobilenetv4_lstm_eda_aware_v3/no_pca/`)

| File | Nội dung |
|---|---|
| `00_config.json`, `05_LOCKED_BOTH_EXPERIMENTS.json` | cấu hình và ngưỡng đã khoá |
| `01_*` | thống kê dữ liệu, augmentation, sampler |
| `E1_frozen/`, `E2_finetune/` | `best_checkpoint.pth`, `training_history.csv`, val/test metrics + predictions, confusion matrix, ROC/PR, benchmark, `demo_*.mp4` |
| `validation_results_both.csv`, `test_results_both.csv`, `compare_*` | so sánh hai thực nghiệm |
| `summary.md` | tóm tắt kết quả |

File cache đặc trưng `02_train_val_mobilenetv4_frozen_features_*.pt` (87 MB) không đưa vào đây; notebook tự sinh lại khi chạy.
