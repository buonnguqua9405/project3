# HRL-VGAE · Đánh giá experiment_03 và kế hoạch train tiếp

16/12/2026 · Cogent Uniform Hard · CPU · Seed 42 · Dữ liệu [experiment_02](../data/experiment_02/manifest.json)

**Nên train tiếp có kiểm soát đến epoch 30**, giữ nguyên cấu hình và lưu riêng kết quả epoch 20. Epoch 20 tốt nhất trên validation, nhưng chỉ có 5 episode validation và một seed. Trước khi chạy dài hơn, nên xác minh cách ghi nhận xung đột lịch. Nếu phát hiện lỗi làm thay đổi tính khả thi của hành động, cần sửa và thiết lập lại mốc so sánh.

## 1. Kết quả chính

Đã hoàn thành 20/20 epoch, gồm 2 epoch warmup và 400 lượt chạy episode. Tập train có 20 episode với 1.931 SFC mỗi epoch. Tổng cộng model nhận 20.180/38.620 lượt (52,25%). HL cập nhật 9.525 lần, LL cập nhật 9.538 lần. Các giá trị trong log train và trọng số VGAE, HL, LL của cả hai checkpoint đều hữu hạn. Cả [best.pt](../runs/experiment_03/best.pt) và [last.pt](../runs/experiment_03/last.pt) đều ở epoch 20.

### Test trên 10 episode độc lập với epsilon bằng 0

| Chỉ số | DefaultBaseline | HRL-VGAE |
|---|---:|---:|
| Nhận / tổng SFC | 474 / 953 | **506 / 953** |
| Từ chối | 479 | 447 |
| Tỷ lệ chấp nhận (AR) gộp | 49,74% | **53,10%** |
| AR trung bình theo episode | 49,77% | **53,19%** |
| Tổng chi phí chia cho số SFC nhận | 19.876,44 | 20.545,97 |

HRL-VGAE nhận thêm **32 SFC**, tăng **3,36 điểm phần trăm** AR gộp, thắng 7 episode, hòa 1 và thua 2. Chi phí trung bình tăng **3,37%**. Trọng số cuối là `w_accept = 0,8475` và `w_cost = 0,1525`. Hai chính sách nhận các tập SFC khác nhau, nên cần so chi phí theo độ dài chuỗi và trên các SFC mà cả hai cùng nhận trước khi kết luận về hiệu quả sử dụng tài nguyên.

### Kết quả test theo độ dài chuỗi

| VNF | Số SFC | Baseline nhận | HRL-VGAE nhận | Chênh lệch số SFC |
|---:|---:|---:|---:|---:|
| 2 | 137 | 90 (65,69%) | 91 (66,42%) | +1 |
| 3 | 147 | 89 (60,54%) | 78 (53,06%) | **−11** |
| 4 | 155 | 72 (46,45%) | 87 (56,13%) | +15 |
| 5 | 140 | 68 (48,57%) | 75 (53,57%) | +7 |
| 6 | 121 | 48 (39,67%) | 51 (42,15%) | +3 |
| 7 | 136 | 54 (39,71%) | 63 (46,32%) | +9 |
| 8 | 117 | 53 (45,30%) | 61 (52,14%) | +8 |

Model tốt hơn ở 6/7 nhóm. Cần kiểm tra xem mức giảm ở chuỗi 3 VNF có lặp lại trên validation và các seed khác hay không.

## 2. Diễn biến học và mức độ hội tụ

[train.py](../train.py) chọn checkpoint theo AR trung bình của 5 episode validation, ưu tiên tổng chi phí trung bình theo episode thấp hơn khi AR bằng nhau. Mỗi episode có trọng số bằng nhau. Nếu gộp mọi request ở epoch 20 thì AR là 256/505 = **50,69%**, còn chỉ số dùng chọn checkpoint là **51,47%**. Chi phí validation trên mỗi SFC được nhận là **21.231,51**.

| Epoch | AR validation | Epoch | AR validation | Epoch | AR validation |
|---:|---:|---:|---:|---:|---:|
| 3 | 46,64% | 9 | 46,81% | 15 | 48,57% |
| 4 | 47,58% | 10 | 48,73% | 16 | 49,16% |
| 5 | 49,83% | 11 | 46,13% | 17 | 47,57% |
| 6 | 48,14% | 12 | 46,79% | 18 | 48,05% |
| 7 | 50,03% | 13 | 46,45% | 19 | 50,24% |
| 8 | 47,75% | 14 | 46,16% | 20 | **51,47%** |

So với kết quả thử nghiệm 3 epoch của experiment_02 (46,64%), AR validation tốt nhất tăng **4,83 điểm phần trăm**. So với đỉnh ở epoch 7, mức tăng còn 1,44 điểm. Cần thêm quan sát để phân biệt xu hướng cải thiện với dao động giữa các epoch.

| Epoch | AR train gộp | Epsilon TB | VGAE loss | HL loss | LL loss |
|---|---:|---:|---:|---:|---:|
| 1–5 | 58,96% | 0,836 | 2,957 | 0,437 | 1,205 |
| 6–10 | 51,53% | 0,309 | 2,133 | 0,589 | 1,114 |
| 11–15 | 49,28% | 0,102 | 2,038 | 0,670 | 1,027 |
| 16–20 | 49,24% | 0,050 | 1,990 | 0,656 | 0,952 |

VGAE và LL loss giảm, HL loss tăng rồi chững lại. AR train giảm khi mức khám phá giảm. Epoch 1 với epsilon 1 đạt 62,40% trên train. Đây là lý do nên so thêm với Random-Fit trên cùng tập validation. Các đường loss riêng lẻ chưa chứng minh chính sách tốt hơn. Chưa đủ dữ liệu để kết luận đã hội tụ hoặc loại trừ overfitting.

## 3. Vì sao SFC bị từ chối?

| Lý do chính trên test | DefaultBaseline | HRL-VGAE |
|---|---:|---:|
| Xung đột lịch | 387 | 337 |
| Thiếu băng thông | 72 | 90 |
| Quá deadline | 20 | 20 |
| CPU, RAM, HDD (từng loại) | 0 | 0 |
| Tổng | 479 | 447 |

HRL-VGAE giảm 50 lượt xung đột lịch nhưng tăng 18 lượt thiếu băng thông. Xung đột lịch chiếm **337/447 = 75,39%** số lần từ chối của model.

- Trên test, 334/337 xung đột xảy ra khi đặt VNF và 3 khi nối đến đích. Có 135 trường hợp ở VNF thứ hai. Đây là số lượng tuyệt đối, cần chia cho số SFC thực sự đi tới từng bước để so rủi ro.
- Trên validation epoch 20, 194/198 xung đột xảy ra khi đặt VNF và 4 khi nối đến đích. Cả hai tập đều không ghi nhận xung đột ở bước commit.
- Trong cả 337 trường hợp test, trường `candidate_failures` có ít nhất một ứng viên bị loại do CPU, RAM hoặc HDD. [placement_options trong nfv_env.py](../env/nfv_env.py) ưu tiên lý do ở bước nối đích, rồi bước đặt VNF, sau cùng mới xét bộ lọc tài nguyên ban đầu. Mỗi SFC chỉ có một lý do chính.
- Trong `find_stage`, nhãn `schedule_conflict` có thể xuất hiện khi tài nguyên máy chủ hoặc băng thông không đủ trong toàn khoảng cấp phát. Tỷ lệ cao tự nó chưa chứng minh có lỗi logic.

## 4. Thứ tự cải thiện đề xuất

### Bước 1 · Kiểm tra xung đột trước khi train tiếp

Tái hiện một số ca trên validation, bắt đầu với `episode_0000.json`, SFC 5, VNF thứ 3 ở epoch 20. Sau lọc CPU, RAM và HDD còn 22/31 máy chủ, cả 22 đều thất bại ở bước đặt VNF. Ghi thêm loại tài nguyên, node hoặc link, khoảng thời gian, nhu cầu và tài nguyên trống nhỏ nhất. Phân biệt link đã giữ với link mới và kiểm tra trường hợp đi qua cùng link nhiều lần.

Đối chiếu action mask với cấp phát thực tế trên cùng trạng thái. Kiểm thử hai khoảng liền kề, tài nguyên giảm giữa chừng, hoàn trả sau từ chối và giải phóng đúng thời điểm. Nếu chỉ bổ sung log, kiểm tra kết quả cũ vẫn tái hiện được trước khi resume.

### Bước 2 · Resume 10 epoch để kiểm tra xu hướng

Giữ nguyên seed 42, dữ liệu, reward, cấu hình mạng và replay buffer. Sao chép cả hai checkpoint sang thư mục riêng để bảo toàn mốc epoch 20. Dùng `--resume-train`, trỏ `--checkpoint` đến bản sao của `last.pt`, đặt `--epochs 30` và giữ `--warmup-epochs 2`. Code bắt đầu từ epoch 21. Tách CSV, TensorBoard và đường dẫn `--best-checkpoint` khỏi lần chạy gốc.

**Quy tắc quyết định đề xuất**, chưa được tự động hóa trong code

- So sánh AR validation trung bình 5 epoch cuối với mốc epoch 16–20 (49,30%). Theo dõi thêm AR tốt nhất 51,47% và chi phí/SFC tại mốc này.
- Chỉ cân nhắc kéo dài đến tổng 50 epoch nếu AR trung bình 5 epoch cuối tăng, checkpoint tốt nhất vượt 51,47% và chi phí/SFC vẫn trong ngân sách. Nếu chưa có ngân sách, dùng mức tăng tối đa 5% so với 21.231,51 làm ngưỡng thử nghiệm.
- Nếu chỉ có một đỉnh ngắn hoặc không cải thiện, dừng ở 30, giữ checkpoint tốt nhất theo validation và chuyển sang so sánh chính sách. Dùng validation để điều chỉnh tham số, giữ test cho lần đánh giá sau khi chốt cấu hình.

### Bước 3 · So sánh chính sách và kiểm soát chi phí

Chạy DefaultBaseline, Random-Fit và GreedyFIFO trên cùng 5 episode validation. So thêm HRL-noVGAE và GreedyLowLevel để đo đóng góp của VGAE và LL. Với chuỗi 3 VNF, ghép theo file và ID để tìm các SFC chỉ một chính sách nhận được. Kiểm tra số hop, độ dư deadline và băng thông trên đường đã giữ.

Nếu xung đột chủ yếu do link đã giữ, thử ưu tiên đường còn dư băng thông trong các bước sau. Nếu chi phí vẫn cao trên cùng nhóm SFC, thử thay đổi trọng số chi phí. Thay từng yếu tố một và ghi cả AR lẫn chi phí để thấy mức đánh đổi.

### Bước 4 · Xác minh độ ổn định

Train độc lập từ đầu với ít nhất 3 seed, ví dụ 42, 43 và 44. Giữ cùng cách chia dữ liệu và ngân sách epoch. Báo cáo trung bình, độ lệch chuẩn và chênh lệch từng episode so với baseline. Do đã xem chi tiết tập test hiện tại, nên dùng thêm tập test mới nếu các thay đổi thiết kế dựa trực tiếp vào những kết quả này.

## 5. Dữ liệu đối chiếu

- [Log train](../runs/experiment_03/training_log.csv) và [từng request train/validation](../runs/experiment_03/training_log_requests.csv)
- [Kết quả test từng episode](../runs/experiment_03/test_comparison.json)
- [Chi tiết request test](../runs/experiment_03/test_comparison_requests.csv) và [thống kê từ chối](../runs/experiment_03/test_comparison_rejections.csv)
