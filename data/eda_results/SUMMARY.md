# Nhom05 – Trực quan hoá và giảm chiều dữ liệu

Dữ liệu: `Nhom05_ready` – 297 video, 6997 ảnh, 9637 box, 695 clip. Bộ trích đặc trưng: resnet50 (ImageNet, không fine-tune).

## Số liệu chính
- Tỉ lệ box `fallen` theo tập: train 20.9%, val 21.7%, test 27.1%.
- 90 % cú ngã kéo dài ≤ 1.16 s (từ bắt đầu ngã đến chạm sàn).
- Riêng tỉ lệ rộng/cao của box: AUC 0.957; ngưỡng 1.16 cho accuracy 0.920. 15.9% box nằm trong vùng mập mờ 0,8–1,25.
- PCA đặc trưng box thủ công: 5/8 thành phần giữ 95% phương sai.
- PCA đặc trưng CNN:

| dac_trung | so_chieu_goc | k_50% | k_80% | k_90% | k_95% | k_99% |
|---|---|---|---|---|---|---|
| box | 2048 | 60 | 342 | 645 | 951 | 1524 |
| clip | 4096 | 14 | 70 | 135 | 208 | 386 |

- Silhouette (cao = tách rõ):

| index | theo_lop | theo_nguon |
|---|---|---|
| box | 0.06499999761581421 | 0.017999999225139618 |
| clip | 0.07500000298023224 | 0.03400000184774399 |

## Hình
1. `figures/1_quy_mo_can_bang.png` – Dữ liệu có đủ và cân bằng giữa lớp, tập, nguồn không?
2. `figures/2_thuoc_tinh_video.png` – Dữ liệu đa dạng thế nào về thời lượng, độ phân giải, số người, kiểu ngã?
3. `figures/3_thoi_diem_nga.png` – Cú ngã kéo dài bao lâu? Cửa sổ clip 3,2 s có chứa đủ trước ngã + cú ngã + nằm không?
4. `figures/4a_hinh_dang_box.png` – Hình dạng box có tách hai lớp không? Người ngã ở các nguồn có giống nhau không?
5. `figures/4b_vi_tri_box.png` – Người ngã thường nằm ở đâu trong khung? Có thiên lệch vị trí không?
6. `figures/4c_so_nguoi_moi_anh.png` – Bao nhiêu ảnh có nhiều người (multi-object)?
7. `figures/5_anh_mau.png` – Dữ liệu từng nguồn và từng đoạn trông như thế nào?
8. `figures/6_pca_dac_trung_box.png` – Đặc trưng hình học của box có bao nhiêu chiều thực sự, đặc trưng nào phân biệt hai lớp?
9. `figures/7a_giam_chieu_box.png` – Ảnh người ngã và không ngã có tách nhau trong không gian đặc trưng CNN không? Có lệch miền giữa các nguồn không?
10. `figures/7b_giam_chieu_clip.png` – Clip Fall và noFall có tách nhau không? Clip của URFD/Le2i nằm gần hay xa clip nhom05?
11. `figures/7c_pca_phuong_sai.png` – Cần bao nhiêu chiều để giữ phần lớn thông tin của đặc trưng CNN?
12. `figures/8_pca_giu_thong_tin.png` – Giảm còn bao nhiêu chiều thì vẫn giữ được khả năng phân biệt? Kết quả trên nguồn mới giảm bao nhiêu?

## Bảng
- `tables/1a_video_theo_nguon_lop_tap.csv`
- `tables/1b_box_theo_nguon_lop_tap.csv`
- `tables/1c_clip_theo_nguon_lop_tap.csv`
- `tables/2_tong_quan_theo_nguon.csv`
- `tables/2b_do_phan_giai_fps.csv`
- `tables/3_thoi_gian_nga.csv`
- `tables/4_ti_le_rong_cao.csv`
- `tables/6_pca_loading_box.csv`
- `tables/7c_so_thanh_phan_pca.csv`
- `tables/7d_silhouette.csv`
- `tables/8a_pca_k_box.csv`
- `tables/8b_pca_k_clip.csv`

## Đặc trưng đã lưu (dùng lại ở cuối kì)
- `features/box_resnet50.npz`
- `features/clip_resnet50.npz`
