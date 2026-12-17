# Experiment 08 · Fine-tune HRL-VGAE từ Cogent sang CONUS

**Chọn [best.pt ở epoch 8](../runs/experiment_08/best.pt) làm model CONUS và tạm dừng fine-tuning ở 10 epoch.** Epoch 8 đạt AR validation trung bình 86,71%, cao hơn mốc zero-shot 2,11 điểm phần trăm. Model nhận thêm 7 SFC với chi phí trên mỗi SFC tăng 0,29%. Bước tiếp theo nên là train từ đầu trên CONUS để đo lợi ích của việc kế thừa trọng số Cogent.

## 1. So sánh trên cùng 338 SFC validation

| Chính sách | SFC nhận | AR trung bình theo episode | AR gộp | Chi phí / SFC nhận |
|---|---:|---:|---:|---:|
| DefaultBaseline | 217 | 64,77% | 64,20% | 15.160,63 |
| Cogent epoch 40, chưa fine-tune | 284 | 84,61% | 84,02% | 15.563,70 |
| **Fine-tune epoch 8** | **291** | **86,71%** | **86,09%** | 15.609,32 |
| Fine-tune epoch 10 | 282 | 83,82% | 83,43% | 15.515,12 |

Chọn checkpoint theo trung bình cộng AR của 5 episode, mỗi episode có trọng số bằng nhau. AR gộp bằng số SFC nhận chia cho 338. Chi phí đơn vị bằng tổng chi phí triển khai chia cho số SFC nhận. Chênh lệch tính trước khi làm tròn. Mỗi chính sách nhận một tập SFC khác nhau.

Đã chạy lại [epoch 8](../runs/experiment_08/validation_best.json) và [epoch 10](../runs/experiment_08/validation_last.json) bằng `evaluate.py` trên CPU, seed 42, epsilon 0, cùng cách đánh giá với [Experiment 07](experiment_07_review.md). Kết quả nhận hoặc lý do từ chối khớp log train cho cả 338 SFC ở từng checkpoint. Chưa dùng tập test.

## 2. Đợt fine-tune có chạy đúng không?

- Cả hai checkpoint ghi nhận nguồn [experiment_05/last.pt](../runs/experiment_05/last.pt) ở epoch 40. Đã hoàn thành 10 epoch mới, 200 episode, không warmup, epsilon train 0,05.
- Đã đối chiếu SHA-256 của 20 file train và 5 file validation với [manifest CONUS](../data/experiment_06/manifest.json). Số request của từng file trong log khớp cả 10 epoch. Tổng cộng model nhận 11.433/14.150 lượt train (80,80%).
- Epoch 8 tương ứng episode 160. [last.pt](../runs/experiment_08/last.pt) ở episode 200 có 3.425 lần cập nhật HL và 3.438 lần cập nhật LL. Replay buffer cuối chứa 14.150 mẫu HL và 61.807 mẫu LL.
- Không phát hiện NaN hoặc Inf trong CSV train, trọng số VGAE, mạng Q và mạng mục tiêu HL/LL của hai checkpoint.

| Giai đoạn | AR train gộp | AR validation trung bình | Chi phí train/SFC | VGAE loss | HL loss | LL loss |
|---|---:|---:|---:|---:|---:|---:|
| Epoch 1–5 | 80,03% | 81,81% | 16.128,62 | 2,016 | 0,319 | 0,606 |
| Epoch 6–10 | 81,57% | 83,99% | 16.175,14 | 2,001 | 0,230 | 0,644 |

Nửa sau cải thiện AR trên cả train và validation. HL loss giảm, LL loss tăng nhẹ. Chỉ hai epoch 7 và 8 vượt mốc zero-shot. Trung bình 5 epoch cuối vẫn thấp hơn mốc này 0,62 điểm phần trăm. Chưa đủ bằng chứng để kết luận model đã hội tụ hoặc bị overfitting.

## 3. Diễn biến validation và nguyên nhân từ chối

| Epoch | AR trung bình | Nhận / 338 | Xung đột lịch | Quá deadline | Thiếu băng thông |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 84,61% | 284 | 42 | 11 | 1 |
| 1 | 80,10% | 269 | 43 | 26 | 0 |
| 2 | 82,97% | 279 | 43 | 16 | 0 |
| 3 | 81,53% | 274 | 43 | 21 | 0 |
| 4 | 81,98% | 276 | 39 | 23 | 0 |
| 5 | 82,47% | 276 | 43 | 18 | 1 |
| 6 | 81,05% | 272 | 49 | 17 | 0 |
| 7 | 85,30% | 286 | 36 | 16 | 0 |
| **8** | **86,71%** | **291** | **35** | **11** | **1** |
| 9 | 83,06% | 280 | 38 | 19 | 1 |
| 10 | 83,82% | 282 | 34 | 22 | 0 |

So với zero-shot, epoch 8 giảm 7 lần từ chối do xung đột lịch. Hai nhóm còn lại giữ nguyên tổng số. Khi ghép theo file và ID, hai model cùng nhận 252 SFC và cùng từ chối 15 SFC. Epoch 8 nhận thêm 39 SFC từng bị từ chối, đồng thời bỏ lỡ 32 SFC mà zero-shot từng nhận.

**Điểm cần theo dõi là deadline.** Từ epoch 8 đến 10, số lần quá deadline tăng từ 11 lên 22, trong khi xung đột lịch giảm 1 và thiếu băng thông giảm 1. Kết quả ròng là mất 9 SFC. Nên kiểm tra thời gian chờ trước khi ra quyết định và thời gian triển khai trên các SFC đổi kết quả trước khi điều chỉnh reward.

## 4. Mức cải thiện có đồng đều không?

| Episode CONUS | Tổng | Zero-shot nhận | Epoch 8 nhận | Chênh lệch |
|---|---:|---:|---:|---:|
| 0000 | 57 | 48 | 50 | +2 |
| 0001 | 64 | 57 | 55 | −2 |
| 0002 | 79 | 65 | 64 | −1 |
| 0003 | 79 | 60 | 65 | +5 |
| 0004 | 59 | 54 | 57 | +3 |

Epoch 8 tốt hơn ở 3/5 episode. Riêng episode 0003 đóng góp 5 trong 7 SFC tăng ròng. Theo độ dài từ 2 đến 8 VNF, chênh lệch lần lượt là +2, +1, +1, +1, −1, +1 và +2 SFC. Với một seed và 5 episode đã dùng để chọn checkpoint, cần đánh giá độc lập trước khi khẳng định lợi ích trên dữ liệu mới.

Trọng số ưu tiên chấp nhận cũng thay đổi từ 0,6399 ở zero-shot sang 0,6040 tại epoch 8 và 0,5777 tại epoch 10. So sánh này phản ánh chính sách đầy đủ được lưu. Có thể chạy thêm validation với cùng trọng số Pareto để tách ảnh hưởng của trọng số ưu tiên khỏi thay đổi của mạng.

## 5. Hướng tiếp theo

### Ưu tiên 1 · Experiment 09 — Train từ đầu trên CONUS

1. Dùng cùng 20 episode train, 5 validation, 10 epoch, 200 lượt episode, seed 42, kiến trúc và learning rate hiện tại. Lưu riêng trong `runs/experiment_09`. Khởi tạo mới, bỏ cả `--finetune-from` và `--resume-train`.
2. Ghi rõ lịch epsilon. Train từ đầu mặc định bắt đầu ở 1,0, còn lần fine-tune này dùng 0,05. Ngay cả khi đặt warmup bằng 0, epsilon khởi tạo vẫn khác. So sánh hai quy trình ở cùng ngân sách CONUS trước. Nếu cần đo riêng tác động của trọng số nguồn, chạy thêm đối chứng có cùng lịch epsilon và cùng trọng số Pareto khi đánh giá.
3. So sánh best AR, chi phí/SFC và số episode cần để đạt mốc 84,61%. Báo cáo riêng 800 episode huấn luyện nguồn trên Cogent khi tính tổng chi phí huấn luyện.

### Ưu tiên 2 · Kiểm tra khả năng duy trì hiệu năng trên Cogent

Đánh giá lại model nguồn và epoch 8 trên cùng 5 episode validation Cogent với epsilon 0. Đo mức thay đổi AR và chi phí/SFC để xác định model có suy giảm trên mạng nguồn sau fine-tune hay không.

### Ưu tiên 3 · Xác nhận kết quả và quyết định train thêm

Lặp lại với ít nhất ba seed và giữ nguyên tiêu chí chọn checkpoint. Khi chốt cấu hình, đánh giá zero-shot, fine-tune, train từ đầu và baseline trên cùng 10 episode test CONUS. Nếu các seed cho thấy đỉnh ngắn rồi giảm, thử hạ learning rate trên một nhánh riêng và theo dõi lỗi deadline. Chưa cần thay đổi kiến trúc hoặc kéo dài ngay lên 20 epoch.

## Dữ liệu đối chiếu

[Log train](../runs/experiment_08/training_log.csv) · [Request theo epoch](../runs/experiment_08/training_log_requests.csv) · [Lý do từ chối](../runs/experiment_08/training_log_rejections.csv) · [Zero-shot](../runs/experiment_07/HRL_epoch40.json) · [Chi tiết epoch 8](../runs/experiment_08/validation_best_requests.csv) · [Chi tiết epoch 10](../runs/experiment_08/validation_last_requests.csv)
