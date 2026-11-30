# M1 — YOLO11s Fall Detection

Notebook: [`yolo11-falldet.ipynb`](yolo11-falldet.ipynb) (tự chứa, chạy trên Kaggle).

- **Input Kaggle:** output `Nhom05_ready` (thư mục `yolo/` + `labels_final.csv`) từ bước B4 của [`data/`](../data/README.md).
- **Máy:** GPU T4 (x1 hoặc x2, tự dùng DDP) + Internet để tải `yolo11s.pt` pretrained.
- **Nhãn:** `0 = fallen`, `1 = not_fallen`.

## Các bước trong notebook

1. Tự dò dataset trong `/kaggle/input`, ghi lại `data.yaml` với đường dẫn tuyệt đối.
2. Kiểm tra số ảnh / box mỗi tập.
3. Huấn luyện YOLO11s: `imgsz=640`, `epochs=100`, `batch=16`, `seed=42`.
4. Đánh giá **mức frame** trên test: mAP50, mAP50-95, tổng và tách theo nguồn.
5. Đánh giá **mức video**: báo *Fall* khi có ≥ τ giây liên tiếp xuất hiện box `fallen` với conf ≥ c; chọn `(c, τ)` trên val rồi áp một lần lên test.
6. Đo độ trễ cảnh báo (so với mốc chạm sàn) và recall theo kiểu ngã.

## Output (`output/`)

| File | Nội dung |
|---|---|
| `yolo_frame_report.csv` | mAP mức frame: ALL + từng nguồn |
| `yolo_val_sweep.csv` | lưới `(c, τ)` trên val, dòng đầu là cấu hình được chọn |
| `yolo_video_report.csv` | Accuracy / Sensitivity / Specificity / F1 mức video theo nguồn |
| `yolo_latency_report.csv` | độ trễ cảnh báo trên các video Fall phát hiện đúng |
| `yolo_falltype_report.csv` | recall theo kiểu ngã (lie / kneel / sit ...) |
| `data*.yaml`, `test_*.txt` | cấu hình dataset và danh sách ảnh test theo nguồn |
| `runs/yolo11s_fall/` | log huấn luyện, đường cong, confusion matrix, `weights/best.pt` |
| `runs/val_test_{all,nhom05,le2i,urfd}/` | kết quả `val()` trên test theo nguồn |
