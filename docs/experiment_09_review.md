# Experiment 09 · Train HRL-VGAE từ đầu trên CONUS

**Tạm dừng ở 30 epoch. Giữ [best.pt tại epoch 25](../runs/experiment_09/best.pt) nếu ưu tiên tỷ lệ chấp nhận SFC.** AR validation đạt 87,15% rồi giảm qua 5 epoch liên tiếp. Nên dành lượt chạy tiếp theo để kiểm chứng kết quả với seed khác trước khi kéo dài lên 40–50 epoch.

## 1. So sánh cùng 5 episode validation CONUS

| Phương pháp | Epoch trên CONUS | SFC nhận / 338 | AR trung bình | AR gộp | Chi phí/SFC nhận |
|---|---:|---:|---:|---:|---:|
| [Zero-shot từ Cogent](experiment_07_review.md) | 0 | 284 | 84,61% | 84,02% | 15.563,70 |
| [Fine-tune tốt nhất](experiment_08_review.md) | 8 | 291 | 86,71% | 86,09% | 15.609,32 |
| Train từ đầu tốt nhất | 25 | 293 | **87,15%** | 86,69% | 15.790,48 |
| Train từ đầu cuối đợt | 30 | 281 | 83,46% | 83,14% | 15.619,57 |

Chọn checkpoint theo trung bình cộng AR của 5 episode. AR gộp tính trên 338 SFC. Chi phí đơn vị bằng tổng chi phí triển khai chia cho số SFC nhận. Mỗi chính sách có thể nhận các SFC khác nhau.

**So với fine-tune**, train từ đầu ở epoch 25 tăng 0,44 điểm phần trăm AR trung bình, nhận thêm 2 SFC và tăng 1,16% chi phí/SFC. Chênh lệch số SFC nhận theo thứ tự episode 0000–0004 là −2, +5, +4, −3, −2. Model train từ đầu thắng ở 2/5 episode. Hai model cùng nhận 263 SFC, riêng train từ đầu nhận thêm 30 và bỏ lỡ 28 SFC mà fine-tune nhận được. Chưa đủ bằng chứng để kết luận phương pháp nào tốt hơn trên dữ liệu mới.

## 2. Tốc độ học

| Ngân sách CONUS | AR đúng mốc | AR tốt nhất đến mốc | Epoch tốt nhất |
|---|---:|---:|---:|
| 10 epoch | 81,03% | 85,19% | 7 |
| 20 epoch | 83,93% | 86,20% | 19 |
| 30 epoch | 83,46% | 87,15% | 25 |

Trong 10 epoch đầu, fine-tune đạt đỉnh cao hơn train từ đầu 1,53 điểm phần trăm, tính trước khi làm tròn. Train từ đầu vượt mốc zero-shot lần đầu ở epoch 7 và vượt đỉnh fine-tune lần đầu ở epoch 25. Nếu đã có model Cogent và cần thích nghi nhanh, fine-tune là lựa chọn hợp lý.

So sánh trên tính theo ngân sách CONUS. Fine-tune đã sử dụng 40 epoch nguồn trên Cogent. Hai quy trình còn khác lịch epsilon, warmup, trọng số Pareto và số lần có cơ hội chọn checkpoint tốt nhất. Kết quả chưa tách riêng tác động của việc kế thừa trọng số.

## 3. Vì sao nên dừng?

| Epoch | AR validation | SFC nhận | Xung đột lịch | Deadline | Băng thông |
|---|---:|---:|---:|---:|---:|
| 25 | 87,15% | 293 | 32 | 11 | 2 |
| 26 | 87,00% | 293 | 31 | 14 | 0 |
| 27 | 86,69% | 291 | 35 | 12 | 0 |
| 28 | 85,17% | 286 | 34 | 18 | 0 |
| 29 | 84,55% | 285 | 34 | 19 | 0 |
| 30 | 83,46% | 281 | 37 | 20 | 0 |

Từ epoch 25 đến 30, AR giảm 3,69 điểm phần trăm và model nhận ít hơn 12 SFC. Lý do từ chối chính thay đổi nhiều nhất là quá deadline (+9), tiếp theo là xung đột lịch (+5) và thiếu băng thông (−2). Nên kiểm tra thời gian chờ và thời gian triển khai của các SFC đổi kết quả.

Trung bình validation của epoch 26–30 vẫn cao hơn epoch 21–25 (85,38% so với 84,35%). AR train cũng tăng từ 82,66% lên 84,92%. Vì vậy chưa thể khẳng định overfitting hay hội tụ. Quyết định tạm dừng dựa trên 5 lần validation liên tiếp không lập đỉnh mới và mức chênh lệch nhỏ với fine-tune.

## 4. Kiểm tra và hướng tiếp theo

- Đã xác nhận 600 episode, 35.368/42.450 lượt SFC train được nhận (83,32%), CPU, seed 42, 2 epoch warmup. Checkpoint không ghi nhận nguồn fine-tune. AR validation được ghi từ epoch 3. Không phát hiện NaN hoặc Inf trong log train, trọng số VGAE, HL, LL và target network ở hai checkpoint.
- Đã xác minh SHA-256 của 20 file train và 5 file validation với [manifest](../data/experiment_06/manifest.json). Chạy lại [epoch 25](../runs/experiment_09/validation_best.json) và [epoch 30](../runs/experiment_09/validation_last.json) với epsilon 0. Kết quả nhận hoặc lý do từ chối khớp log ở cả 338 SFC cho mỗi checkpoint. Chưa dùng test.
- **Experiment 10** — Đánh giá model Cogent gốc và model fine-tune epoch 8 trên cùng validation Cogent để kiểm tra khả năng duy trì kiến thức sau chuyển mạng.
- **Kiểm chứng trên CONUS** — Lặp lại với seed 43 và 44, so sánh cùng ngân sách 10 epoch và cùng quy tắc chọn best. Nếu muốn khảo sát lợi ích của việc chạy dài, đặt trước giới hạn epoch và dừng sau 5 lần validation không cải thiện. Giữ test CONUS cho lần đánh giá sau khi chốt cấu hình.

[Log train](../runs/experiment_09/training_log.csv) · [Log từng request](../runs/experiment_09/training_log_requests.csv) · [Tổng hợp từ chối](../runs/experiment_09/training_log_rejections.csv) · [Checkpoint cuối](../runs/experiment_09/last.pt)
