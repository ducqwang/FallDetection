# Kịch bản quy trình xử lý dữ liệu trên Kaggle

Đề tài: nhận diện người té ngã (YOLO11 \+ CNN+LSTM). Nhóm 05\. Toàn bộ quy trình gồm 4 bước (B1–B4) và 1 bước phân tích (B5). Tất cả chạy trên Kaggle, đầu ra của bước này là đầu vào của bước sau.

## 1\. Sơ đồ tổng quát

```
B1  Nhóm tự quay video, lưu Google Drive

B2  Dữ liệu công khai (xử lý độc lập, không phụ thuộc B1)
    URFD + Le2i ──► notebook nhom05-falldet-processed ──► nhom05-falldet-processed/
                                                              │
B3  Dữ liệu tự quay (từ B1)                                    │
    (a) 1_prepare_dataset  : chuẩn hoá video → Nhom05_Dataset/ │
    (b) 2_step1_split      : chốt nhãn lớp, chia tập → splits.csv
    (·) GÁN NHÃN TAY       : điền mốc ngã → fall_events_filled.csv
    (c) 3_step3_pack_data  : đóng gói YOLO + CNN+LSTM → Nhom05_ready/ (chỉ video tự quay)
                                      │                       │
                                      └──────────┬────────────┘
B4  4_step4_merge_external : lấy output B3 + output B2, thêm 100 video URFD/Le2i vào TẬP TEST
                                                 ▼
                          Nhom05_ready/  (bộ hoàn chỉnh, dùng để train)
                                                 ▼
B5  5_eda_dimred : trực quan hoá + giảm chiều (PCA, t-SNE, UMAP) → hình cho báo cáo
```

B2 và B3 là hai nhánh song song (một nhánh dữ liệu công khai, một nhánh dữ liệu tự quay). Có thể chạy B2 và B3 theo thứ tự nào cũng được, miễn xong cả hai trước B4.

## 2\. Từng bước chạy notebook nào, vào gì, ra gì

| Bước | Notebook | Việc làm | Add Input | Output | Cài đặt Kaggle |
| :---- | :---- | :---- | :---- | :---- | :---- |
| B1 |  | Nhóm tự quay \~200 video (Fall / noFall) | – | Thư mục trên Drive: [https\://drive.google.com/drive/folders/1Jfdf1aKGF\_UHNSy1jmlyfjUFqQKhxOfM](https://drive.google.com/drive/folders/1Jfdf1aKGF_UHNSy1jmlyfjUFqQKhxOfM) | – |
| B2 | notebook Kaggle `nhom05-falldet-processed` nhóm đã input bộ dataset trên mạng và cho ra output phù hợp: [https\://www\.kaggle.com/code/minhquang2701/nhom05-falldet-processed/output](https://www.kaggle.com/code/minhquang2701/nhom05-falldet-processed/output) | Lấy URFD \+ Le2i, đổi sang mp4, gom nhãn ngã (URFD theo frame, Le2i theo bbox) | 3 Kaggle Dataset công khai: [URFD ảnh](https://www.kaggle.com/datasets/shahliza27/ur-fall-detection-dataset), [URFD nhãn](https://www.kaggle.com/datasets/minhquang2701/urfall-labels), [Le2i](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia) | `nhom05-falldet-processed/`: `videos/`, `metadata.csv`, `splits.json`, `annotations/`, `DATA_CARD.md` | xem notebook trên Kaggle |
| B3a | `1_prepare_dataset.ipynb`. (Link kaggle đã chạy file: [https\://www\.kaggle.com/code/minhquang2701/prepared-data/output](https://www.kaggle.com/code/minhquang2701/prepared-data/output)) | Chuyển mọi video sang MP4 H.264, cạnh dài ≤1280 px, ≤30 fps, bỏ âm thanh, xoay đúng chiều, loại video trùng | Dataset video gốc: Nhóm tải từ drive về và add input vào input kaggle | `Nhom05_Dataset/Fall`, `noFall` \+ `Nhom05_Dataset_manifest.csv` | CPU |
| B3b | `2_step1_split.ipynb`. (Link kaggle đã chạy: [https\://www\.kaggle.com/code/minhquang2701/process-data-fixed/output](https://www.kaggle.com/code/minhquang2701/process-data-fixed/output)) | Sửa video nằm nhầm lớp, chia **theo video** 70/15/15 có phân tầng (lớp × số người), seed 42 | Output B3a | `Nhom05_splits/`: `splits.csv`, `fall_events.csv` (mẫu để điền), `README.md` | CPU (+Internet nếu đếm người) |
| B3 (gán nhãn tay) | – | Xem từng video, điền `fall_start_s`, `on_ground_s`, `get_up_s`, `fall_type`, `n_persons` vào `fall_events.csv` → lưu thành `fall_events_filled.csv`. Sửa `splits.csv` lần cuối (xem mục 4\) | – | `fall_events_filled.csv`, `splits.csv` (bản chốt) | – |
| B3c | `3_step3_pack_data.ipynb` (Link Kaggle đã chạy: [https\://www\.kaggle.com/code/minhquang2701/prepared-dataset/output](https://www.kaggle.com/code/minhquang2701/prepared-dataset/output)) | Kiểm tra nhãn; cắt frame cho YOLO, cắt clip 16 frame cho CNN+LSTM; vẽ sẵn box người bằng YOLO11x pretrained; gán nhãn `fallen` / `not_fallen` tự động | Output B3a **\+** 1 Dataset nhỏ chứa `splits.csv`, `fall_events_filled.csv` | `Nhom05_ready/` (nhãn: xem mục 3\) | **GPU T4 \+ Internet**, 10–20 phút |
| B4 | `4_step4_merge_external.ipynb` (Link Kaggle đã chạy: [https\://www\.kaggle.com/code/minhquang2701/more-pack-data/notebook?scriptVersionId=372548502](https://www.kaggle.com/code/minhquang2701/more-pack-data/notebook?scriptVersionId=372548502)) | Chọn 100 video URFD/Le2i (50% Fall), chuyển sang đúng quy ước của B3, **chỉ thêm vào test**; thêm cột `source` | Output B3c **\+** output B2 | `Nhom05_ready/` bản hoàn chỉnh | GPU T4 \+ Internet |
| B5 | `5_eda_dimred.ipynb`(Link Kaggle đã chạy: [https\://www\.kaggle.com/code/minhquang2701/eda-data-project/output](https://www.kaggle.com/code/minhquang2701/eda-data-project/output)) | Thống kê, ảnh mẫu, bbox, đặc trưng ResNet50, PCA / t-SNE / UMAP | Output B4 | `Nhom05_eda/`: `figures/`, `tables/`, `features/`, `SUMMARY.md` (bản đã chạy: thư mục `eda_results/`, xem mục 6\) | GPU T4 (nên bật, trích đặc trưng ResNet50) |

Cách chạy mỗi notebook trên Kaggle: **Add Input** → chỉnh cell *Cấu hình* (thường để mặc định) → **Save Version → Save & Run All**.

## 3\. File nhãn

| File | Nhãn gì | Ai tạo |
| :---- | :---- | :---- |
| `splits.csv` | Nhãn video `Fall` / `noFall` (cột `label`) và tập `train` / `val` / `test`. **Nguồn chuẩn duy nhất** về lớp và tập | B3b, chỉnh tay |
| `fall_events_filled.csv` | Mốc thời gian (giây) của cú ngã: bắt đầu mất thăng bằng, chạm sàn, ngồi dậy; kiểu ngã; số người | **Gán tay** (Quang) |
| `labels_final.csv` | Bảng tổng hợp cuối: gộp 2 file trên \+ `source` (`nhom05` / `urfd` / `le2i`) | B3c, B4 |
| `yolo/labels/*.txt` | Nhãn box mỗi ảnh: 0 \= `fallen`, 1 \= `not_fallen`. Tự động: trong đoạn đã ngã, người có box rộng/cao nhất là `fallen` | B3c (tự quay), B4 (URFD/Le2i) |
| `yolo/frames.csv` | Mỗi ảnh thuộc video nào, giây nào, đoạn nào (`pre` / `fallen` / `nofall`) | B3c, B4 |
| `lstm/index.csv` \+ `lstm/clips/*.npy` | Mỗi clip 16 frame 224×224, nhãn 1 \= Fall, 0 \= noFall | B3c, B4 |
| `review_queue.csv` \+ `review_pack.zip` | Ảnh nghi ngờ (nhiều người, không thấy người ngã) cần soát bằng mắt (Roboflow/CVAT). Soát xong cho vào `REVIEWED_LABELS` để chạy lượt 2 | B3c, B4 |
| `excluded.csv` | Video bị loại và lý do | B3c, B4 |

Nhãn của URFD/Le2i không do nhóm gán mà lấy từ chú thích gốc của hai bộ: URFD theo nhãn từng frame, Le2i theo bbox từng frame.

## 4\. Lưu ý để chạy lại được đúng kết quả

1. **Dùng đúng `splits.csv` và `fall_events_filled.csv` trong thư mục `inputs/`.** Chúng là bản đã chỉnh tay sau khi chạy B3b (xoá `noFall_0012.mp4` vì trùng nội dung với `Fall_0034.mp4`; đổi nhãn `Fall_0035.mp4` thành `noFall`; chuyển 6 video cùng nội dung về train để không rò rỉ giữa các tập). Nếu chạy lại B3b, nó sẽ sinh `splits.csv` gốc chưa chỉnh, đừng dùng bản đó cho B3c.  
2. B3c tự tìm file trong `/kaggle/input` theo tên (`splits*.csv`, `fall_events*.csv`, thư mục có `Fall/` và `noFall/`), nên chỉ cần Add Input đúng, không phải sửa đường dẫn.  
3. Chia tập **theo video**, không theo frame: mọi ảnh và clip sinh ra từ một video đều nằm cùng tập với video đó. Các video cùng nội dung luôn nằm cùng tập.  
4. B4 chỉ thêm vào test (`SPLIT_MODE = "test"`), nên train/val không đổi và không phải train lại. Kết quả test nên báo cáo tách theo cột `source`, vì URFD/Le2i là miền dữ liệu khác với video tự quay.  
5. Thứ tự bắt buộc: B3a → B3b → (gán tay) → B3c, và B2 xong độc lập; cả hai xong rồi mới chạy B4 → B5.

## 5\. Bộ dữ liệu hoàn chỉnh (kết quả B4)

- Train 144 video, val 27 video: 100% video tự quay.  
- Test 126 video: 26 tự quay \+ 59 Le2i \+ 41 URFD.  
- Clip CNN+LSTM (16 frame): 542 train, 27 val, 126 test. Ảnh YOLO nằm trong `yolo/images/{train,val,test}`.

## 6\. Kết quả khai phá dữ liệu (B5) – thư mục `eda_results/`

Chạy trên `Nhom05_ready` hoàn chỉnh: 297 video, 6997 ảnh, 9637 box, 695 clip. Đặc trưng CNN lấy từ ResNet50 (ImageNet, không fine-tune). Gồm `figures/` (12 hình), `tables/` (12 bảng CSV tương ứng) và `SUMMARY.md` (tóm tắt số liệu).

## 7\. Danh sách file

```
README.md                           file này
notebooks/
  1_prepare_dataset.ipynb           B3a
  2_step1_split.ipynb               B3b
  3_step3_pack_data.ipynb           B3c  (Kaggle: prepared-dataset)
  4_step4_merge_external.ipynb      B4   (Kaggle: more-pack-data)
  5_eda_dimred.ipynb                B5
eda_results/
  SUMMARY.md                        tóm tắt số liệu khai phá dữ liệu (B5)
  figures/                          12 hình EDA + giảm chiều (1…8)
  tables/                           12 bảng số liệu CSV tương ứng
inputs/
  splits.csv                        nhãn lớp + tập, bản chốt (198 video)
  fall_events_filled.csv            mốc ngã gán tay (198 video)
  Nhom05_Dataset_manifest.csv       tên mới ↔ file gốc của từng video
  B2_DATA_CARD.md                   mô tả output của B2 (nguồn, số lượng, kiểm tra)
```

&nbsp;