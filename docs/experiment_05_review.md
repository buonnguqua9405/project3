# HRL-VGAE · Đánh giá experiment_05 và kế hoạch chuyển topology

Cogent · CPU · Seed 42 · Epoch 31–40 · [Cấu hình dữ liệu](../data/experiment_02/manifest.json)

**Nên dừng train trên Cogent ở epoch 40 và chuyển sang đánh giá trên CONUS trước khi fine-tune.** Mười epoch bổ sung giúp kết quả ít dao động hơn, nhưng không vượt được epoch 29. Chưa có lý do đủ mạnh để dành thêm 10 epoch cho Cogent nếu mục tiêu tiếp theo là thích nghi với mạng mới.

Giữ [best.pt](../runs/experiment_05/best.pt) ở **epoch 29** làm ứng viên chính và [last.pt](../runs/experiment_05/last.pt) ở **epoch 40** làm đối chứng. Chọn giữa hai checkpoint bằng validation trên mạng đích. Checkpoint tốt nhất trên Cogent chưa chắc chuyển sang CONUS tốt nhất.

## 1. Đối chiếu với tiêu chí đã đặt ở epoch 30

| Tiêu chí trong [experiment_04](experiment_04_review.md) | Kết quả experiment_05 | Nhận xét |
|---|---:|---|
| AR validation trung bình 5 epoch cuối vượt 51,50% | 51,60% | Tăng 0,10 điểm phần trăm |
| Có checkpoint mới vượt 53,34% | 53,03% ở epoch 33 | Chưa đạt, thấp hơn 0,31 điểm |
| Chi phí validation/SFC của checkpoint tốt nhất ≤ 22.293,09 | 21.005,02 ở epoch 29 | Mốc cũ vẫn đạt, chưa có chi phí riêng của epoch 33 hay 40 |

**Quy tắc để kéo dài đến epoch 50 chưa được đáp ứng.** Giá trị `best_val_cost` trong cả hai checkpoint thuộc epoch 29. Không thể dùng số này để kết luận chi phí validation ở epoch 40 đã giảm. CSV train chỉ cung cấp chi phí trong lúc huấn luyện.

### Diễn biến theo từng giai đoạn

| Epoch | AR train gộp | AR validation trung bình | Chi phí train/SFC nhận | VGAE loss | HL loss | LL loss |
|---|---:|---:|---:|---:|---:|---:|
| 26–30 | 51,97% | 51,50% | 21.321,67 | 1,959 | 0,649 | 0,884 |
| 31–35 | 52,31% | 52,39% | 21.374,08 | 1,958 | 0,703 | 0,947 |
| 36–40 | 52,44% | 51,60% | 21.247,20 | 1,948 | 0,659 | 0,841 |

AR validation trung bình giảm 0,79 điểm phần trăm giữa hai nửa của đợt train mới dù AR train tăng nhẹ. Độ lệch chuẩn AR validation giữa các epoch giảm từ 1,63 điểm ở epoch 26–30 xuống 0,54 điểm ở epoch 36–40. Kết quả gần đây ổn định hơn nhưng chưa thể kết luận hội tụ hoặc overfitting với một seed và 5 episode validation lặp lại.

Đã kiểm tra 200 dòng log từ episode 601 đến 800. Model nhận 10.114/19.310 lượt SFC train (52,38%), epsilon giữ ở 0,05. Tổng số lần cập nhật HL và LL lần lượt là 19.065 và 19.078. Không phát hiện NaN hoặc Inf trong số liệu train và trọng số VGAE, HL, LL của hai checkpoint.

## 2. Validation theo epoch

[train.py](../train.py) dùng trung bình AR của 5 episode để chọn checkpoint. Cột số SFC nhận tính gộp trên 505 request, nên tỷ lệ gộp có thể khác AR trung bình. Các cột từ chối ghi lý do chính của mỗi SFC.

| Epoch | AR trung bình | Nhận / 505 | Xung đột lịch | Băng thông | Deadline |
|---|---:|---:|---:|---:|---:|
| **29 · tốt nhất toàn bộ** | **53,34%** | **266** | 190 | 42 | 7 |
| 30 | 52,42% | 262 | 195 | 35 | 13 |
| 31 | 53,00% | 264 | 197 | 30 | 14 |
| 32 | 52,24% | 260 | 200 | 35 | 10 |
| **33 · tốt nhất đợt mới** | **53,03%** | **265** | 204 | 29 | 7 |
| 34 | 52,39% | 262 | 189 | 48 | 6 |
| 35 | 51,29% | 256 | 212 | 28 | 9 |
| 36 | 50,81% | 254 | 199 | 43 | 9 |
| 37 | 52,31% | 261 | 175 | 54 | 15 |
| 38 | 51,53% | 256 | 211 | 26 | 12 |
| 39 | 51,27% | 256 | 194 | 46 | 9 |
| 40 | 52,08% | 261 | 195 | 37 | 12 |

Epoch 40 có 195/244 lượt từ chối do `schedule_conflict` (79,92%). Epoch 37 ít xung đột hơn 20 lượt nhưng vẫn nhận đúng 261 SFC vì số từ chối do băng thông và deadline cao hơn. Tiếp tục ghi nhận các nhóm này, hoãn thay đổi kiến trúc như kế hoạch.

### Vì sao nên giữ cả epoch 40?

| Độ dài SFC | Tổng SFC | Epoch 29 nhận | Epoch 40 nhận | Chênh lệch |
|---|---:|---:|---:|---:|
| 2–4 VNF | 214 | 121 | 122 | +1 |
| 5 VNF | 70 | 39 | 27 | −12 |
| 6–8 VNF | 221 | 106 | 112 | +6 |
| Tổng | 505 | 266 | 261 | −5 |

Ở epoch 40, model nhận thêm 6 chuỗi dài nhưng giảm 12 chuỗi 5 VNF. Khi chuyển mạng, cần so sánh theo độ dài SFC bên cạnh AR chung. Đây là kết quả validation trên Cogent. Chưa chạy test mới hoặc đánh giá khả năng chuyển mạng trong đợt rà soát này.

## 3. Chọn topology và chuẩn bị dữ liệu

Đã đọc hai tệp bằng `parse_episode` của dự án. Đề xuất thử **CONUS** trước vì có 22 máy chủ, gần quy mô 31 máy chủ của Cogent hơn NSF. Có thể dành NSF để kiểm tra khả năng chuyển sang mạng nhỏ sau khi chốt phương pháp.

| Tệp có sẵn | Node | Link | Máy chủ | Request có sẵn |
|---|---:|---:|---:|---|
| [CONUS](../data/testcase/conus_uniform_hard.json) | 75 | 99 | 22 | 2.488 chuỗi 1 VNF |
| [NSF](../data/testcase/nsf_uniform_hard.json) | 14 | 21 | 4 | 1.226 chuỗi 1 VNF và 1.225 chuỗi 2 VNF |

Nếu dùng nguyên request của hai tệp này, thay đổi độ dài SFC sẽ ảnh hưởng đến phép đo khả năng chuyển topology. Nên lấy đồ thị và tạo lại các tập train, validation, test độc lập với chuỗi 2–8 VNF như Cogent. Có thể bắt đầu với 20/5/10 episode, dùng seed sinh dữ liệu riêng cho từng tập. Kiểm tra phân bố độ dài thực tế, bandwidth, deadline và tải trên mỗi máy chủ. Chạy thử baseline trên train để tránh chọn mức tải khiến gần như mọi SFC đều bị từ chối hoặc đều được nhận.

## 4. Kế hoạch cải thiện theo thứ tự

### Bước 1 · Đánh giá trước khi cập nhật trọng số (zero-shot)

- Chạy thử một episode CONUS để kiểm tra ánh xạ node, kích thước action mask, chuẩn hóa đầu vào và cấp phát. Việc đọc được tệp chưa xác nhận toàn bộ mô hình chạy được trên đồ thị 75 node.
- Chạy epoch 29, epoch 40, DefaultBaseline và GreedyFIFO trên cùng validation CONUS. Đặt epsilon bằng 0 cho agent học, giữ nguyên cách chuẩn hóa của model nguồn. Ghi AR theo episode, chi phí/SFC và AR từng nhóm độ dài.
- Chọn checkpoint nguồn theo AR trung bình trên validation đích, dùng chi phí thấp hơn khi AR bằng nhau. Lưu kết quả trước fine-tune để đo mức cải thiện.

### Bước 2 · Fine-tune có đối chứng

**Tránh dùng nguyên `--resume-train` khi chuyển topology.** [Đoạn khôi phục trong train.py](../train.py#L585) nạp lại optimizer, epsilon, bộ đếm epoch, replay buffer nếu có và cả ngưỡng chọn best của Cogent. Nếu AR trên CONUS thấp hơn 53,34%, code có thể bỏ qua checkpoint tốt nhất trên mạng mới. Cờ `--pretrained-vgae` chỉ khởi tạo phần VGAE, chưa chuyển đầy đủ HL và LL.

1. Bổ sung chế độ khởi tạo từ trọng số VGAE, HL và LL. Đồng bộ target network với mạng Q tương ứng. Khởi tạo mới optimizer, replay buffer, bộ đếm và mốc best trên CONUS. Lưu riêng thư mục chạy và ghi rõ cấu hình chuẩn hóa, epsilon, trọng số Pareto.
2. Thử 5–10 epoch trên CONUS. So với model train từ đầu trên cùng dữ liệu, cùng số lượt tương tác và cùng quy tắc chọn best. Tính riêng chi phí huấn luyện nguồn khi báo cáo tổng tài nguyên.
3. Ghi thêm CSV validation theo epoch gồm AR trung bình, tổng SFC nhận, tổng chi phí và chi phí/SFC. Nhờ đó có thể kiểm tra chi phí của cả epoch cuối khi best không đổi.

### Bước 3 · Quyết định có cần quay lại Cogent

So sánh zero-shot, fine-tune và train từ đầu trên test CONUS sau khi chốt cấu hình. Đánh giá lại trên Cogent trước và sau fine-tune để đo mức suy giảm trên mạng nguồn. Lặp lại với ít nhất 3 seed khi cần kết luận về độ ổn định.

Chỉ nên dành thêm thời gian cho epoch 41–50 trên Cogent nếu muốn kiểm chứng riêng tác động của thời gian huấn luyện nguồn, chẳng hạn khi epoch 40 vượt epoch 29 nhất quán trên validation CONUS. Nếu mục tiêu chính là hiệu năng trên mạng mới, ưu tiên dữ liệu và thực nghiệm trên mạng đích.

## 5. Nguồn đối chiếu

- [Log train 31–40](../runs/experiment_05/training_log.csv), [request train và validation](../runs/experiment_05/training_log_requests.csv), [lý do từ chối](../runs/experiment_05/training_log_rejections.csv).
- [Log train 21–30](../runs/experiment_04/training_log.csv) và [request tại mốc so sánh](../runs/experiment_04/training_log_requests.csv).
