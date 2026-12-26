# Advanced in Computer Vision — Nhóm 05

**Đề tài:** Phát hiện té ngã tự động trong video giám sát
**Giảng viên hướng dẫn:** TS. Cao Văn Chung
**Mã nguồn:** https://github.com/ducqwang/FallDetection

Nhóm nghiên cứu và xây dựng hệ thống phát hiện té ngã từ video giám sát. Nhóm triển khai, thực nghiệm và so sánh hai hướng tiếp cận:

- **M1 — YOLO11:** phát hiện từng người và nhận diện trạng thái `fallen` / `not_fallen` qua khung bao, sau đó dùng luật thời gian để quyết định có cảnh báo té ngã hay không.
- **M2 — CNN + LSTM:** MobileNetV4-Conv-Small trích đặc trưng không gian của từng khung hình, LSTM học thông tin chuyển động theo thời gian để phân loại clip là Fall hay noFall.

---

## 1. Thông tin nhóm

| STT | Họ và tên                       | MSSV     | Lớp          | Phụ trách                   |
| :-: | ---------------------------------- | -------- | ------------- | ----------------------------- |
|  1  | Hoàng Minh Quang (nhóm trưởng) | 23001917 | K68A4 KHMT&TT | Dữ liệu, tiền xử lý, EDA |
|  2  | Hà Minh Quang                     | 23001916 | K68A4 KHMT&TT | M2: CNN + LSTM                |
|  3  | Nguyễn Đức Quang                | 23001918 | K68A4 KHMT&TT | M1: YOLO11                    |

## 2. Công việc của nhóm

1. Nghiên cứu bài toán phát hiện té ngã tự động trong video giám sát.
2. Tự quay và xây dựng bộ video Fall / noFall.
3. Chuẩn hóa video, khử trùng lặp và làm sạch dữ liệu.
4. Gán nhãn tay các mốc thời gian của cú ngã, kiểu ngã và số người. Khung bao người được sinh tự động bằng YOLO11x, sau đó suy ra nhãn trạng thái từ các mốc thời gian.
5. Chia Train / Validation / Test theo video để tránh rò rỉ dữ liệu.
6. Bổ sung 100 video công khai (URFD, Le2i) vào tập test để đánh giá ngoài miền.
7. EDA, trực quan hóa, trích xuất đặc trưng và giảm chiều.
8. Triển khai M1 (YOLO11s + luật thời gian) và M2 (MobileNetV4 + LSTM, hai thực nghiệm E1 / E2).
9. Đánh giá, so sánh hai phương pháp theo từng nguồn dữ liệu, phân tích lỗi.
10. Viết báo cáo và làm slide.

## 3. Phân công công việc

**Hoàng Minh Quang — 23001917 — Dữ liệu, tiền xử lý và phân tích dữ liệu**

- Quay video Fall / noFall; tổ chức dữ liệu.
- Chuẩn hóa định dạng, độ phân giải, FPS; khử trùng lặp.
- Gán nhãn mốc ngã, làm sạch nhãn; chia tập Train / Validation / Test.
- Đóng gói dữ liệu dùng chung cho YOLO11 và CNN + LSTM.
- Xử lý và bổ sung dữ liệu công khai URFD, Le2i trên Kaggle.
- EDA và trực quan hóa; trích đặc trưng hình học và đặc trưng CNN (ResNet50).
- Giảm chiều bằng PCA, t-SNE, UMAP.
- Viết báo cáo và làm slide.

**Hà Minh Quang — 23001916 — Mô hình CNN + LSTM (M2)**

- Quay video Fall / noFall.
- Nghiên cứu kiến trúc MobileNetV4-Conv-Small kết hợp LSTM.
- Xây dựng pipeline đọc clip 16 khung hình; tăng cường dữ liệu và lấy mẫu cân bằng.
- Thực nghiệm E1 (Frozen Backbone) và E2 (Partial Fine-tuning).
- Đánh giá trên Validation và Test; phân tích ma trận nhầm lẫn và các trường hợp dự đoán sai.
- Viết báo cáo và làm slide.

**Nguyễn Đức Quang — 23001918 — Mô hình YOLO11 (M1)**

- Quay video Fall / noFall.
- Nghiên cứu và triển khai YOLO11s với hai lớp `fallen` / `not_fallen`.
- Xây dựng luật thời gian; quét ngưỡng confidence `c` và thời gian duy trì `τ` trên Validation.
- Đánh giá Precision, Recall, mAP, Sensitivity, Specificity, F1 và độ trễ cảnh báo.
- Phân tích các trường hợp phát hiện đúng, bỏ sót và cảnh báo nhầm.
- Viết báo cáo và làm slide.

---

## 4. Cách tổ chức chương trình

Toàn bộ chương trình là **Kaggle Notebook tự chứa**: mỗi notebook tự tìm dữ liệu trong `/kaggle/input` và ghi kết quả ra `/kaggle/working`, không phụ thuộc module Python ngoài. Mỗi phần (dữ liệu, M1, M2) nằm trong một thư mục riêng. Thư mục `output/` là bản tải về của `/kaggle/working` sau khi notebook chạy xong.

```
FallDetection/
├── README.md                          # tổng quan dự án
├── requirements.txt                   # thư viện cần thiết
│
├── data/                              # Dữ liệu, tiền xử lý, EDA (B1–B5)
│   ├── README.md                      # quy trình chi tiết từng bước + link Kaggle đã chạy
│   ├── notebooks/
│   │   ├── 1_prepare_dataset.ipynb        # B3a  chuẩn hóa video tự quay
│   │   ├── 2_step1_split.ipynb            # B3b  chia tập theo video
│   │   ├── 3_step3_pack_data.ipynb        # B3c  đóng gói ảnh YOLO + clip CNN+LSTM
│   │   ├── 4_step4_merge_external.ipynb   # B4   thêm URFD/Le2i vào test → Nhom05_ready
│   │   └── 5_eda_dimred.ipynb             # B5   EDA + PCA / t-SNE / UMAP
│   ├── inputs/                        # nhãn gán tay, bản chốt
│   │   ├── splits.csv                     # nhãn lớp + tập train/val/test (198 video)
│   │   ├── fall_events_filled.csv         # mốc ngã gán tay
│   │   ├── Nhom05_Dataset_manifest.csv    # tên mới ↔ tệp gốc
│   │   └── B2_DATA_CARD.md                # mô tả dữ liệu URFD / Le2i đã xử lý
│   └── eda_results/                   # figures/ (12 hình), tables/ (12 bảng), SUMMARY.md
│
├── m1_yolo11/                         # M1 — YOLO11s + luật thời gian
│   ├── README.md
│   ├── yolo11-falldet.ipynb           # huấn luyện + đánh giá (một notebook)
│   └── output/
│       ├── yolo_frame_report.csv          # mAP mức khung bao theo nguồn
│       ├── yolo_val_sweep.csv             # quét (c, τ) trên val
│       ├── yolo_video_report.csv          # kết quả mức video theo nguồn
│       ├── yolo_latency_report.csv        # độ trễ cảnh báo
│       ├── yolo_falltype_report.csv       # recall theo kiểu ngã
│       └── runs/                          # log huấn luyện, đường cong, confusion matrix
│           └── yolo11s_fall/weights/best.pt   # trọng số
│
├── m2_cnn_lstm/                       # M2 — MobileNetV4 + LSTM
│   ├── README.md
│   ├── cnn_lstm.ipynb                 # E1 + E2 + so sánh (một notebook)
│   └── output/no_pca/
│       ├── E1_frozen/                     # best_checkpoint.pth, metrics, dự đoán, video demo
│       ├── E2_finetune/                   # tương tự E1
│       ├── figures/m2/                    # eda/, E1_frozen/, E2_finetune/, comparison/ (biểu đồ)
│       ├── validation_results_both.csv, test_results_both.csv
│       ├── test_metrics_by_source.csv     # kết quả test theo nguồn
│       └── summary.md                     # tóm tắt kết quả
│
└── docs/
    ├── report/                        # báo cáo giữa kỳ (PDF)
    └── slide/                         # slide thuyết trình
```

---

## 5. Dữ liệu và hướng dẫn tải

Mọi thông tin về nguồn dữ liệu, link tải, kịch bản xử lý và cách chạy nằm trong file [`data/README.md`](https://github.com/ducqwang/FallDetection/blob/main/data/README.md).

---

## 6. Các mô hình và kịch bản thực nghiệm

### 6.1. M1 — YOLO11s + luật thời gian

- **Mục tiêu:** phát hiện từng người và trạng thái té ngã trên từng khung hình, sau đó tổng hợp thành cảnh báo ở mức video.
- **Kiến trúc:** YOLO11s (9,41 triệu tham số), khởi tạo từ COCO, tinh chỉnh với 2 lớp:
  - `fallen`: người đang nằm trên sàn sau khi ngã.
  - `not_fallen`: mọi tư thế khác.
- **Luật thời gian:** báo Fall khi box `fallen` có conf ≥ `c` kéo dài ≥ `τ` giây.
- **Notebook:** [`m1_yolo11/yolo11-falldet.ipynb`](https://github.com/ducqwang/FallDetection/blob/main/m1_yolo11/yolo11-falldet.ipynb). Huấn luyện và đánh giá nằm trong cùng một notebook.
  - Bản chạy trên Kaggle: https://www.kaggle.com/code/quangnd2005/yolo11-falldet
- **Trọng số:** [`m1_yolo11/output/runs/yolo11s_fall/weights/best.pt`](https://github.com/ducqwang/FallDetection/tree/main/m1_yolo11/output/runs/yolo11s_fall/weights)

**Kịch bản thực nghiệm**

1. Huấn luyện YOLO11s: imgsz = 640, 100 epoch, batch = 16, seed = 42, trên 2 × T4.
2. Đánh giá mức khung bao (Precision, Recall, mAP@0.5, mAP@0.5:0.95) trên test, tách theo nguồn.
3. Quét lưới `c ∈ {0,15 … 0,50}`, `τ ∈ {0,3; 0,5; 0,7; 1,0}` s **trên val**; chọn được `c = 0,5`, `τ = 1,0` s.
4. Áp ngưỡng đã chọn lên test **một lần**: Accuracy, Sensitivity, Specificity, F1 mức video, độ trễ cảnh báo, recall theo kiểu ngã.
5. Phân tích các trường hợp bỏ sót và báo nhầm.

### 6.2. M2 — MobileNetV4 + LSTM

- **Mục tiêu:** phân loại clip Fall / noFall dựa trên đặc trưng không gian và chuyển động theo thời gian.
- **Kiến trúc:**
  - Backbone: MobileNetV4-Conv-Small, tiền huấn luyện trên ImageNet-1K; embedding 1280 chiều mỗi khung hình.
  - LSTM: 128 nơ-ron ẩn.
  - Bộ phân loại: Dropout 0,3 + Linear + sigmoid.
- **Đầu vào:** clip 16 khung hình RGB 224 × 224 (cửa sổ 3,2 s), lưu dạng `.npy`.
- **Hai thực nghiệm**, huấn luyện độc lập trong **cùng một notebook**:
  - **E1 — Frozen Backbone:** đóng băng toàn bộ MobileNetV4, trích đặc trưng trước, chỉ huấn luyện LSTM và bộ phân loại.
  - **E2 — Partial Fine-tuning:** mở khóa `blocks[-1]` và `conv_head`, huấn luyện cùng LSTM và bộ phân loại. Không dùng checkpoint của E1.
- **Notebook:** [`m2_cnn_lstm/cnn_lstm.ipynb`](https://github.com/ducqwang/FallDetection/blob/main/m2_cnn_lstm/cnn_lstm.ipynb)
  - Bản chạy trên Kaggle: https://www.kaggle.com/code/minhquanghus/finalfinal
- **Trọng số:** `best_checkpoint.pth` trong [`E1_frozen/`](https://github.com/ducqwang/FallDetection/tree/main/m2_cnn_lstm/output/no_pca/E1_frozen) và [`E2_finetune/`](https://github.com/ducqwang/FallDetection/tree/main/m2_cnn_lstm/output/no_pca/E2_finetune)

**Kịch bản thực nghiệm**

1. Đọc `lstm/index.csv` và kiểm tra bản chia sẵn (một video chỉ thuộc một tập).
2. Tăng cường dữ liệu đồng nhất cho cả 16 khung hình: lật ngang, độ sáng, tương phản. Lấy mẫu cân bằng theo cả lớp và video.
3. Huấn luyện E1 và E2. Dừng sớm và chọn checkpoint theo validation loss nhỏ nhất.
4. Chọn ngưỡng θ trên val: chọn Sensitivity cao nhất trong các ngưỡng có Specificity ≥ 0,75. Kết quả: E1 θ = 0,6, E2 θ = 0,5.
5. Khóa cả hai mô hình rồi đánh giá trên test **một lần**: Accuracy, Precision, Sensitivity, Specificity, F1, tách theo nguồn và kiểu ngã.
6. Đo thời gian suy luận, so sánh E1 và E2, phân tích các trường hợp dự đoán sai.

### 6.3. Kết quả chính (test, 126 video)

| Mô hình             |   Sensitivity   |   Specificity   |       F1       |
| --------------------- | :-------------: | :-------------: | :-------------: |
| M1 — YOLO11s + luật |      0,615      | **0,984** |      0,755      |
| M2 — E1 frozen       |      0,954      |      0,656      | **0,838** |
| M2 — E2 fine-tune    | **0,985** |      0,557      |      0,821      |

Phân tích chi tiết theo từng nguồn có trong báo cáo và trong `output/` của mỗi mô hình.

---

## 7. Hướng dẫn chạy thực nghiệm

### 7.1. Môi trường

- **Kaggle Notebook**, GPU T4 (M1 dùng 2 × T4), bật **Internet** để tải trọng số pretrained (`yolo11s.pt`, MobileNetV4) và cài `timm`.
- Thư viện: Python 3.13 (môi trường Kaggle), PyTorch, torchvision, Ultralytics, timm, OpenCV, NumPy, Pandas, scikit-learn, umap-learn, Matplotlib (xem `requirements.txt`).
- Trên Kaggle **không** chạy `pip install -r requirements.txt` vì lệnh này sẽ ghi đè bản torch có sẵn. Notebook tự cài các gói còn thiếu.

### 7.2. Cách chạy một notebook trên Kaggle

1. Import notebook vào Kaggle (*File → Import Notebook*).
2. **Add Input** đúng dữ liệu đầu vào (bảng dưới).
3. Bật GPU T4 và Internet.
4. Chọn **Save Version → Save & Run All**. Notebook tự tìm dữ liệu trong `/kaggle/input`, không cần sửa đường dẫn.
5. Tải thư mục `/kaggle/working` về để lấy kết quả.

### 7.3. Trình tự thực hiện

| Thứ tự | Notebook                                 | Add Input                                                                                         | Máy                   |
| :------: | ---------------------------------------- | ------------------------------------------------------------------------------------------------- | ---------------------- |
|    1    | `m1_yolo11/yolo11-falldet.ipynb`       | output từ notebook [`more-pack-data`](https://www.kaggle.com/code/minhquang2701/more-pack-data) | 2 × GPU T4 + Internet |
|    2    | `m2_cnn_lstm/cnn_lstm.ipynb` (E1 + E2) | output từ notebook [`more-pack-data`](https://www.kaggle.com/code/minhquang2701/more-pack-data) | GPU T4 + Internet      |

Chi tiết từng bước để có "output từ notebook (`more-pack-data`)" trong [`data/README.md`](https://github.com/ducqwang/FallDetection/blob/main/data/README.md).

---

## 8. Tệp nguồn

Tệp nguồn có dung lượng > 5 MB (riêng notebook M2 đã khoảng 6 MB vì chứa sẵn kết quả chạy), nên nhóm nộp qua link:

- **GitHub:** https://github.com/ducqwang/FallDetection (notebook, kết quả, trọng số `best.pt` / `best_checkpoint.pth`).
- Video demo `.mp4` và các file cache lớn không đưa lên GitHub. Chúng nằm trong output của từng notebook trên Kaggle.
