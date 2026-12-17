# Fine-tune tải cao trên CONUS · Đánh giá sau 3 epoch

**Tạm dừng, chưa nên resume thêm với cấu hình cũ.** Trong 3 epoch, không checkpoint nào vượt [model nguồn Experiment 08](../runs/experiment_08/best.pt) trên 8 episode validation tải cao. [Best của đợt này](../runs/experiment_10_high_load/best.pt) ở epoch 2. [Last](../runs/experiment_10_high_load/last.pt) ở epoch 3.

## 1. So sánh cùng 9.947 request validation

| Chính sách | AR trung bình | AR gộp | SFC nhận | SFC 1 VNF nhận | SFC 2–8 VNF nhận | Tổng VNF nhận |
|---|---:|---:|---:|---:|---:|---:|
| DefaultBaseline | 40,23% | 26,61% | 2.647 | 2.320 | 327 | 3.287 |
| Nguồn trước fine-tune tải cao | 33,14% | 18,32% | 1.822 | 1.129 | 693 | 3.277 |
| Epoch 1 | 30,18% | 15,70% | 1.562 | 915 | 647 | 3.231 |
| **Epoch 2** | **32,28%** | **17,60%** | **1.751** | **1.082** | **669** | **3.236** |
| Epoch 3 | 30,24% | 15,48% | 1.540 | 852 | 688 | 3.243 |

`val_AR` là trung bình AR của 8 episode, mỗi mức tải có hai episode. AR gộp tính theo từng SFC. Mức 50 chiếm 4.994/9.947 SFC nên ảnh hưởng mạnh hơn tới AR gộp. Mốc phù hợp là 33,14% trên [validation tải cao](high_load_validation.md). Mốc 86,71% trước đây thuộc tập CONUS tải thấp có phân bố yêu cầu khác.

Epoch 2 nhận ít hơn nguồn 71 SFC, thua ở 6/8 episode và giảm 0,87 điểm phần trăm AR trung bình (tính trước khi làm tròn). Chi phí trên mỗi SFC nhận tăng từ 5.906,54 lên 6.063,06, khoảng 2,65%. Mức chi phí này lấy từ `best_val_cost × 8 / 1.751`. Cả số SFC ngắn và dài được nhận ở epoch 2 đều giảm.

## 2. Mức tải nào giảm?

| SFC/slot | Nguồn | Epoch 1 | Epoch 2 | Epoch 3 | Baseline |
|---|---:|---:|---:|---:|---:|
| 5 | 75,28% | 72,52% | 73,42% | 74,19% | 75,19% |
| 15 | 30,80% | 26,76% | 31,18% | 25,59% | 42,06% |
| 30 | 16,48% | 13,35% | 15,02% | 13,26% | 26,54% |
| 50 | 10,01% | 8,11% | 9,47% | 7,91% | 17,14% |

Ở các mức 5, 15, 30 và 50, epoch 2 nhận lần lượt −8, +6, −42 và −27 SFC so với nguồn. Hai mức tải cao nhất chiếm 69 trong 71 SFC giảm ròng. Từ epoch 2 sang 3, số chuỗi một VNF nhận giảm 230, số chuỗi nhiều VNF tăng 19. Tổng số VNF gần như giữ nguyên. Cần phân biệt mục tiêu tối đa số SFC với số VNF triển khai được.

## 3. Kiểm tra log và điểm nghẽn

- Checkpoint xác nhận nguồn Experiment 08 epoch 8, CPU, seed 42, không warmup, epsilon 0,05. Đã xử lý 60 episode, 74.757 lượt train và 29.841 lượt validation. Đã đối chiếu SHA-256 của toàn bộ 28 file và số request từng file với [manifest](../data/conus_high_load/manifest.json).
- HL cập nhật 18.651 lần, LL 18.656 lần. Không phát hiện NaN hoặc Inf trong CSV train hoặc trọng số VGAE, HL, LL và mạng mục tiêu ở cả hai checkpoint.
- AR train trung bình theo episode lần lượt là 30,88%, 30,18% và 31,10%. LL loss tăng từ 0,209 lên 0,310. Ba epoch và một seed chưa đủ để xác định overfitting hay hội tụ.
- Epoch 2 có 6.818/8.196 lượt từ chối do xung đột lịch. Trong đó 6.789 xảy ra ở bước đặt VNF đầu, đều có thời điểm quyết định bằng thời điểm đến và không còn ứng viên sau kiểm tra bước đặt. Lý do chính trong log không tách riêng xung đột trên node và link. Chưa có bằng chứng đây là lỗi cấp phát. Nên kiểm tra đường đi, tài nguyên theo khoảng thời gian và thứ tự xử lý các SFC đến cùng slot.

## 4. Kiểm tra ảnh hưởng của trọng số Pareto

Đã chạy lại 8 episode validation cho từng checkpoint với epsilon 0, cố định cùng cặp trọng số của model nguồn (0,6040 cho chấp nhận và 0,3960 cho chi phí). Không cập nhật mạng.

| Model | Trọng số chấp nhận đã lưu | AR theo checkpoint | AR khi dùng trọng số nguồn |
|---|---:|---:|---:|
| Experiment 08 | 0,6040 | 33,14% | 33,14% |
| Epoch 2 | 0,8751 | 32,28% | 30,89% |
| Epoch 3 | 0,7718 | 30,24% | 30,21% |

Hai checkpoint vẫn thấp hơn nguồn khi cùng trọng số. Thay đổi trọng số Pareto lúc đánh giá không giải thích hết mức suy giảm. [Script kiểm tra](../scripts/check_high_load_weights.py) sử dụng bản trích chính sách nguồn tại `runs/testcase_eval/Finetune.pt`. [Kết quả từng episode](../runs/experiment_10_high_load/fixed_preference.csv).

## 5. Thử nghiệm tiếp theo

1. Giữ Experiment 08 làm mốc. So sánh HRL đầy đủ với GreedyFIFO và GreedyLowLevel trên cùng validation để kiểm tra riêng vai trò của thứ tự xử lý SFC và cách chọn máy chủ. Ghi thêm tỷ lệ không còn ứng viên ngay tại VNF đầu theo mức tải.
2. Nếu thử fine-tune lại, khởi tạo nhánh mới từ Experiment 08. Thử giảm learning rate HL/LL từ 0,0005 xuống 0,0001, giữ các yếu tố khác cố định. Đây là giả thuyết cần thử nghiệm. Một epoch mới đã có khoảng 6.200 lần cập nhật mỗi agent. Nên đánh giá định kỳ trong epoch để lưu được mốc cải thiện ngắn.
3. Chỉ chọn model mới theo mục tiêu AR khi vượt 33,14% trên cùng tập, kiểm tra thêm AR gộp 18,32%, chi phí/SFC 5.906,54 và hiệu năng ở tải 30–50. Giữ tập test độc lập cho đánh giá cuối.

[Log train](../runs/experiment_10_high_load/training_log.csv) · [Từng request](../runs/experiment_10_high_load/training_log_requests.csv) · [Thống kê từ chối](../runs/experiment_10_high_load/training_log_rejections.csv)
