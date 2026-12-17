# HRL-VGAE · Đánh giá experiment_04 và kế hoạch sau epoch 30

16/12/2026 · CPU · Seed 42 · Cogent Uniform Hard · [Dữ liệu experiment_02](../data/experiment_02/manifest.json)

**Nên train tiếp mô hình hiện tại đến epoch 40 rồi quyết định có chạy đến 50 hay không.** Cả ba tiêu chí trong [đánh giá experiment_03](experiment_03_review.md) đều đạt. Giữ [best.pt ở epoch 29](../runs/experiment_04/best.pt) làm mốc đánh giá. Dùng [last.pt ở epoch 30](../runs/experiment_04/last.pt) để tiếp tục train từ epoch 31.

## 1. So sánh với lần train trước

| Chỉ số validation | Experiment 03 | Experiment 04 | Thay đổi |
|---|---:|---:|---:|
| Epoch tốt nhất | 20 | 29 | |
| AR trung bình theo episode tại epoch tốt nhất | 51,47% | **53,34%** | +1,87 điểm % |
| AR trung bình 5 epoch cuối | 49,30% | **51,50%** | +2,21 điểm % |
| SFC nhận tại epoch tốt nhất | 256/505 | **266/505** | +10 |
| AR gộp tại epoch tốt nhất | 50,69% | **52,67%** | +1,98 điểm % |
| Chi phí / SFC nhận tại epoch tốt nhất | 21.231,51 | **21.005,02** | −1,07% |

Chênh lệch được tính trước khi làm tròn. Mức chi phí mới thấp hơn ngưỡng 22.293,09 đã đề xuất (tăng tối đa 5% so với epoch 20). Tổng chi phí trung bình mỗi episode tăng từ 1.087.053,40 lên 1.117.467,28 do số SFC nhận cũng tăng. Chi phí đơn vị giảm trên tập SFC mà mỗi chính sách nhận, chưa đủ để kết luận cùng một SFC được triển khai rẻ hơn.

[train.py](../train.py) chọn checkpoint theo trung bình cộng AR của 5 episode validation, ưu tiên chi phí thấp hơn khi AR bằng nhau. AR gộp tính trên cả 505 request. Chi phí/SFC ở epoch 29 được tính bằng `best_val_cost × 5 / 266`. Trường `best_val_cost` trong checkpoint cuối vẫn thuộc epoch 29.

**Phạm vi đánh giá** — Các kết quả trên thuộc tập validation. Chưa đánh giá experiment_04 trên test. Con số 53,10% của experiment_03 là AR gộp trên test, không thể dùng để tính mức cải thiện so với 53,34% trên validation.

## 2. Model có tiếp tục học không?

Đã hoàn thành 200 episode bổ sung, từ 401 đến 600, tương ứng 10 epoch. Model nhận 9.925/19.310 lượt SFC train (51,40%). Epsilon giữ ở 0,05. Cuối epoch 30, HL đã cập nhật tổng cộng 14.295 lần và LL 14.308 lần. Không phát hiện NaN hoặc Inf trong CSV train và trọng số VGAE, HL, LL của hai checkpoint.

| Giai đoạn | AR train gộp | AR validation trung bình | VGAE loss | HL loss | LL loss |
|---|---:|---:|---:|---:|---:|
| 16–20 | 49,24% | 49,30% | 1,990 | 0,656 | 0,952 |
| 21–25 | 50,82% | 50,67% | 1,973 | 0,698 | 0,887 |
| 26–30 | 51,97% | 51,50% | 1,959 | 0,649 | 0,884 |

AR train và validation cùng tăng qua ba giai đoạn. VGAE loss giảm nhẹ, LL loss gần như đi ngang trong 10 epoch mới, HL loss còn dao động. Chưa đủ bằng chứng để kết luận đã hội tụ hoặc loại trừ overfitting.

| Epoch | AR validation | Nhận / 505 | Xung đột lịch | Băng thông | Deadline |
|---:|---:|---:|---:|---:|---:|
| 20 (mốc) | 51,47% | 256 | 198 | 41 | 10 |
| 21 | 49,96% | 249 | 214 | 30 | 12 |
| 22 | 49,56% | 247 | 210 | 38 | 10 |
| 23 | 50,12% | 250 | 205 | 39 | 11 |
| 24 | 52,72% | 263 | 193 | 36 | 13 |
| 25 | 51,01% | 255 | 204 | 36 | 10 |
| 26 | 51,45% | 256 | 192 | 46 | 11 |
| 27 | 51,80% | 258 | 200 | 36 | 11 |
| 28 | 48,51% | 242 | 210 | 42 | 11 |
| **29** | **53,34%** | **266** | **190** | **42** | **7** |
| 30 | 52,42% | 262 | 195 | 35 | 13 |

Từ epoch 28 sang 29, AR tăng 4,83 điểm phần trăm rồi giảm 0,92 điểm ở epoch 30. Trung bình 5 epoch cuối tăng, nhưng độ lệch chuẩn AR cũng tăng từ 1,42 lên 1,63 điểm phần trăm. Vì vậy nên xem cả trung bình nhiều epoch khi quyết định train thêm.

## 3. Mức tăng đến từ đâu?

So sánh cùng 505 SFC validation tại hai checkpoint tốt nhất.

| Số VNF | Tổng SFC | Nhận ở epoch 20 | Nhận ở epoch 29 | Chênh lệch |
|---:|---:|---:|---:|---:|
| 2 | 82 | 46 | 55 | +9 |
| 3 | 62 | 35 | 29 | −6 |
| 4 | 70 | 35 | 37 | +2 |
| 5 | 70 | 29 | 39 | +10 |
| 6 | 77 | 45 | 44 | −1 |
| 7 | 67 | 30 | 28 | −2 |
| 8 | 77 | 36 | 34 | −2 |

**Mức tăng tập trung ở chuỗi 2 và 5 VNF.** Nhóm 3 VNF giảm từ 35 xuống 29 và vẫn ở 29 tại epoch 30. Nhóm 6–8 VNF gộp lại giảm từ 111 xuống 106 ở epoch 29, rồi tăng lên 114 ở epoch 30. Cần theo dõi riêng nhóm dài nếu mục tiêu là phục vụ tốt các chuỗi phức tạp.

Theo từng episode, số SFC nhận thay đổi lần lượt −4, +3, +4, 0 và +7. Model cải thiện ở 3/5 episode. Với một seed và 5 episode, chưa thể khẳng định mức tăng sẽ lặp lại trên dữ liệu mới.

Ở epoch 29, `schedule_conflict` chiếm 190/239 lượt từ chối (79,50%). So với epoch 20, số lượt xung đột giảm 8, quá deadline giảm 3 và thiếu băng thông tăng 1. Tiếp tục theo dõi bằng log hiện có. Hoãn thay đổi kiến trúc và xử lý xung đột lịch theo kế hoạch.

## 4. Các hướng tiếp theo

### Ưu tiên 1 · Giữ nguyên mô hình, train đến epoch 40

1. Sao chép cả hai checkpoint sang `runs/experiment_05` và tách đường dẫn CSV, TensorBoard. Giữ nguyên bản gốc để có thể quay lại epoch 29.
2. Resume từ bản sao `last.pt` với `--resume-train --epochs 40 --warmup-epochs 2 --save-replay-buffer`. Giữ seed 42, cùng tập train/validation, reward và kiến trúc. Xác nhận log bắt đầu ở epoch 31, `global_ep=600`. Dự kiến thêm 200 episode.
3. Đặt trước quy tắc quyết định dưới đây. Đây là ngưỡng đề xuất để kiểm soát thời gian train, chưa được tự động hóa.

| Tại epoch 40 | Quyết định đề xuất |
|---|---|
| AR trung bình epoch 36–40 vượt 51,50%, best AR vượt 53,34% và chi phí/SFC của best không quá 22.293,09 | Có thể chạy đến tổng 50 epoch |
| Chỉ best AR tăng, trung bình 5 epoch không tăng | Tạm dừng, so sánh theo từng episode và chạy thêm seed |
| AR không cải thiện hoặc chi phí vượt ngưỡng | Dừng kéo dài cùng cấu hình, giữ epoch 29 làm phương án đối chiếu |

### Ưu tiên 2 · Kiểm chứng lợi ích của việc train thêm

- So sánh epoch 20, 29 và checkpoint mới với DefaultBaseline, Random-Fit và GreedyFIFO trên cùng validation, epsilon bằng 0 cho agent học. Báo cáo AR và chi phí/SFC theo từng episode, đặc biệt nhóm 3 và 6–8 VNF.
- Sau khi chốt số epoch, train độc lập từ đầu với ít nhất ba seed, ví dụ 42, 43, 44. Báo cáo trung bình và độ lệch chuẩn. Chạy test khi đã chốt cấu hình, ưu tiên thêm một tập chưa dùng để ra quyết định.

### Ưu tiên 3 · Thử nghiệm riêng về chi phí

[train.py](../train.py) chia chi phí/SFC cho 1.000 rồi chặn trên ở 1 trước khi gọi `adapt_weights`. Mức thấp nhất trong 200 episode mới đã là 17.822,30 nên đầu vào này luôn bằng 1. Hiện [ParetoScalarizer.adapt_weights](../utils/pareto.py) chỉ dùng AR khi điều chỉnh trọng số. Việc đổi hệ số chuẩn hóa riêng lẻ sẽ không tác động đến hàm này.

Nếu cần kiểm soát chi phí chủ động, thử một cấu hình riêng với mục tiêu chi phí lấy từ tập train, đưa độ lệch chi phí vào quy tắc cập nhật và so sánh với cấu hình gốc. Giữ nguyên cơ chế hiện tại trong giai đoạn 31–40 để đo riêng tác động của thời lượng train.

## 5. Dữ liệu đối chiếu

- Experiment_04 gồm [log train](../runs/experiment_04/training_log.csv), [từng request](../runs/experiment_04/training_log_requests.csv) và [thống kê từ chối](../runs/experiment_04/training_log_rejections.csv).
- Mốc so sánh lấy từ [log train experiment_03](../runs/experiment_03/training_log.csv) và [request validation experiment_03](../runs/experiment_03/training_log_requests.csv).
