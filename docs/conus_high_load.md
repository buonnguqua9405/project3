# CONUS · Tập huấn luyện tải cao

Giữ [36 testcase gốc](testcase_review.md) để so sánh trước và sau huấn luyện. Do đã xem kết quả các file này để chọn dải tải và độ dài, khi cần báo cáo khả năng tổng quát hóa nên sinh thêm tập kiểm tra độc lập sau khi chốt cấu hình.

## Dữ liệu

[Manifest, seed và SHA-256](../data/conus_high_load/manifest.json) · [Trình sinh](../scripts/build_high_load.py)

Giữ nguyên topology, tài nguyên và 10 loại VNF từ CONUS Uniform Hard của Experiment 06. Mỗi episode có 50 slot đến, băng thông 1–10 và hệ số trễ 1,0–1,2. Mỗi mức tải có 5 episode train và 2 episode validation độc lập. Các mức tải được trộn khi train vì train.py xáo trộn danh sách file theo epoch.

| Mức danh định (SFC/slot) | Train thực tế | Validation thực tế |
|---:|---:|---:|
| 5 | 4,956 | 4,970 |
| 15 | 14,352 | 15,360 |
| 30 | 30,520 | 29,200 |
| 50 | 49,848 | 49,940 |

- Train có 24.919 SFC trong 20 file, trung bình 24,919 SFC/slot. Experiment 06 có 1.415 SFC trong cùng số slot. Mỗi epoch mới xử lý số request train gấp 17,61 lần.
- Validation tải cao có 9.947 SFC trong 8 file. Theo dõi AR từng mức tải, AR trung bình theo episode và chi phí/SFC. Dùng thêm validation cũ để đo mức suy giảm ở tải thấp.
- Bốn luồng Poisson có tỷ lệ mục tiêu 60% chuỗi 1 VNF, 20% chuỗi 2 VNF, 10% chuỗi 3 VNF và 10% chuỗi 4–8 VNF. Xáo trộn thứ tự trong cùng slot. Tập train thực tế có 14.920 chuỗi 1 VNF. Vì đồng thời đổi tải và độ dài, cần đối chứng cùng phân bố độ dài nếu muốn tách tác động của tải.
- Đã kiểm tra trùng request theo thời điểm đến, nguồn, đích, chuỗi VNF, băng thông và deadline với các tập Experiment 02, 06 và data/testcase. Không phát hiện trùng. Không dùng request gốc làm dữ liệu train.

## Thử trước huấn luyện

[Đánh giá thử](../runs/high_load_check/pilot.json) với một episode train mỗi mức, seed 42, epsilon 0. Chưa đánh giá model trên validation mới.

| SFC/slot | Request | DefaultBaseline | CONUS epoch 25 |
|---:|---:|---:|---:|
| 5 | 254 | 71,65% | 71,26% |
| 15 | 715 | 44,20% | 35,52% |
| 30 | 1.510 | 26,09% | 15,03% |
| 50 | 2.457 | 17,34% | 9,65% |

Ở mức 50, model nhận 237 SFC. Trong 2.220 trường hợp bị từ chối có 1.841 trường hợp được ghi nhận lý do chính là xung đột lịch. Mức 5 giúp duy trì các ví dụ triển khai thành công. Giữ mức 50 để đánh giá khả năng cải thiện dưới tải cao.

## Cách chạy

Tại thư mục gốc dự án, lệnh sau kiểm tra dữ liệu và bắt đầu fine-tune từ Experiment 09 epoch 25. Đề xuất thử 3 epoch vì tập train lớn hơn nhiều. Kết quả ghi riêng vào `runs/conus_high_load`.

```powershell
.\scripts\train_high_load.ps1 -Epochs 3
```

Khi đã có checkpoint mới, dùng `.\scripts\train_high_load.ps1 -Resume -Epochs 5` để chạy đến tổng 5 epoch. Kiểm tra riêng dataset bằng `.\.venv\Scripts\python.exe -B -m scripts.build_high_load --verify`. Chạy lại phép thử bằng `.\.venv\Scripts\python.exe -B -m scripts.check_high_load`. Để tái tạo trên một bản dự án chưa có thư mục đích, chạy trình sinh không kèm `--verify`.
