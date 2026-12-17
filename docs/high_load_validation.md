# CONUS · Đánh giá ba checkpoint trước khi train tải cao

**Nếu ưu tiên tỷ lệ chấp nhận SFC trên toàn tập, chọn [Experiment 08 epoch 8](../runs/experiment_08/best.pt) làm điểm khởi đầu cho lần fine-tune tiếp theo.** Model này dẫn đầu ba checkpoint ở cả bốn mức tải theo AR trung bình và có chi phí/SFC thấp nhất trong ba model. DefaultBaseline vẫn dẫn đầu tổng thể. Nếu trọng tâm là số chuỗi nhiều VNF được nhận, nên giữ [Cogent epoch 40](../runs/experiment_05/last.pt) làm đối chứng.

## 1. Phạm vi

Ngày 17/12/2026, CPU, seed 42, epsilon 0. Chạy riêng 4 chính sách trên cùng [8 episode validation](../data/conus_high_load/manifest.json), mỗi mức tải có 2 episode. Mỗi chính sách xử lý 9.947 request. Đã kiểm tra SHA-256 của từng file, đối chiếu ID, thời điểm đến, độ dài chuỗi và tổng kết quả cho 39.788 lượt SFC. Không cập nhật model hoặc sử dụng tập test.

- Cogent dùng `experiment_05/last.pt` ở epoch 40.
- Fine-tune dùng `experiment_08/best.pt` ở epoch 8 sau khi chuyển Cogent sang CONUS.
- CONUS dùng [experiment_09/best.pt](../runs/experiment_09/best.pt) ở epoch 25, train từ đầu.
- DefaultBaseline chọn SFC có deadline gần nhất, rồi chọn máy chủ còn nhiều CPU nhất trong số ứng viên khả thi.

Các model dùng chuẩn hóa và trọng số Pareto riêng của checkpoint. Kết quả phản ánh từng chính sách đã lưu. Chưa thử cố định cùng trọng số Pareto để tách riêng ảnh hưởng của trọng số mạng.

## 2. Kết quả chung

| Chính sách | Nhận | Từ chối | AR trung bình | AR gộp | Chi phí/SFC nhận |
|---|---:|---:|---:|---:|---:|
| DefaultBaseline | 2.647 | 7.300 | 40,23% | 26,61% | 4.060,56 |
| Fine-tune | 1.822 | 8.125 | 33,14% | 18,32% | 5.906,54 |
| CONUS | 1.724 | 8.223 | 32,11% | 17,33% | 6.141,55 |
| Cogent | 1.579 | 8.368 | 30,13% | 15,87% | 6.663,45 |

AR trung bình cho mỗi episode trọng số bằng nhau, cùng cách chọn best trong train.py. AR gộp chia tổng số SFC nhận cho 9.947. Mức 50 chiếm 4.994 request nên ảnh hưởng lớn hơn tới AR gộp. Chi phí đơn vị được tính trên tập SFC thực tế mỗi chính sách nhận.

Fine-tune nhận thêm 98 SFC so với CONUS, tăng 1,03 điểm phần trăm AR trung bình và giảm 3,83% chi phí/SFC. Fine-tune thắng CONUS trên 7/8 episode. So với DefaultBaseline, fine-tune nhận ít hơn 825 SFC và thấp hơn 7,09 điểm phần trăm AR trung bình.

## 3. AR trung bình theo mức tải danh định

| SFC/slot | Request | Cogent | Fine-tune | CONUS | DefaultBaseline |
|---:|---:|---:|---:|---:|---:|
| 5 | 497 | 72,61% | 75,28% | 74,69% | 75,19% |
| 15 | 1.536 | 25,00% | 30,80% | 29,43% | 42,06% |
| 30 | 2.920 | 14,72% | 16,48% | 14,86% | 26,54% |
| 50 | 4.994 | 8,21% | 10,01% | 9,45% | 17,14% |

Ở mức 5, fine-tune nhỉnh hơn baseline về trung bình hai episode nhưng nhận 369 SFC so với 371 của baseline. Hai episode có 221 và 276 request nên thứ hạng thay đổi khi gộp. Ở mức 50, fine-tune nhận 500 SFC và baseline nhận 856.

## 4. Vì sao cần xem thêm độ dài chuỗi?

| Chính sách | Nhận 1 VNF / 6.070 | Nhận 2–8 VNF / 3.877 | Tổng VNF trong các SFC nhận |
|---|---:|---:|---:|
| DefaultBaseline | 2.320 | 327 | 3.287 |
| Fine-tune | 1.129 | 693 | 3.277 |
| CONUS | 980 | 744 | 3.238 |
| Cogent | 818 | 761 | 3.216 |

Fine-tune nhận ít hơn baseline 1.191 SFC một VNF nhưng nhiều hơn 366 chuỗi dài hơn. Tổng số VNF được nhận chỉ lệch 10. Số VNF chưa phản ánh khác biệt về tài nguyên hay thời gian xử lý của từng VNF. Không nên dùng riêng chỉ số này để kết luận hai chính sách có hiệu quả ngang nhau.

Trong 8.125 lượt fine-tune từ chối, 6.647 lượt có lý do chính là xung đột lịch (81,81%), 701 do deadline, 678 do CPU và 99 do bandwidth. Ở baseline có 3.094 xung đột lịch và 3.562 lượt thiếu CPU. Các con số là lý do chính ở thời điểm quyết định, chưa chứng minh nguyên nhân gốc của chênh lệch.

## 5. Hướng tiếp theo

1. Nếu chọn theo AR trung bình, thử fine-tune từ Experiment 08. Theo dõi đồng thời mốc 33,14% AR trung bình, 18,32% AR gộp và 693 chuỗi nhiều VNF. Script [train_high_load.ps1](../scripts/train_high_load.ps1) hiện vẫn trỏ tới Experiment 09. Cần đổi nguồn khi muốn dùng Experiment 08.
2. Nếu có ngân sách, so sánh hai nhánh từ Experiment 08 và 09 trên cùng số lượt tương tác và giữ riêng kết quả. Chỉ có hai episode ở mỗi mức tải, nên chưa đủ để khẳng định checkpoint có kết quả ban đầu cao nhất cũng học tốt nhất sau fine-tune.
3. Giữ riêng validation tải thấp để theo dõi suy giảm. Dùng tập độc lập sau khi chốt cấu hình.

## Tái kiểm tra

Từ thư mục gốc, chạy `.\.venv\Scripts\python.exe -B -m scripts.eval_high_load --workers 6` để nạp lại trọng số nguồn và đánh giá. Dùng `--summary-only` để kiểm tra và tổng hợp lại các log sẵn có.

[Script đánh giá](../scripts/eval_high_load.py) · [Tổng hợp từng mức tải](../runs/high_load_validation/summary.csv) · [Từng episode](../runs/high_load_validation/episodes.csv) · [Theo độ dài](../runs/high_load_validation/by_length.csv)
