# Đánh giá HRL-VGAE trên 36 kịch bản gốc trong data/testcase

17/12/2026 · CPU · Seed 42 · Epsilon 0 · [Bảng tương tác](../runs/testcase_eval/report.html) · [AR từng file](../runs/testcase_eval/comparison.csv)

**DefaultBaseline đạt AR cao nhất ở 34/36 file. Trong ba model đã train, CONUS epoch 25 đứng đầu cả ba nhóm topology khi tính trung bình từng file.** Model này nhận ít hơn baseline 2.451 SFC trên toàn bộ dữ liệu, nhưng nhận nhiều hơn 684 SFC khi chỉ thống kê các chuỗi có ít nhất hai VNF.

## Kết quả chung

| Chính sách | Nhận / 87.926 | AR trung bình 36 file | AR gộp | Chi phí/SFC nhận |
|---|---:|---:|---:|---:|
| DefaultBaseline | 55.690 | 61,90% | 63,34% | 837,62 |
| [CONUS từ đầu, epoch 25](../runs/experiment_09/best.pt) | 53.239 | 59,26% | 60,55% | 852,17 |
| [Fine-tune CONUS, epoch 8](../runs/experiment_08/best.pt) | 51.901 | 57,71% | 59,03% | 856,52 |
| [Cogent, epoch 40](../runs/experiment_05/last.pt) | 51.548 | 57,29% | 58,63% | 855,19 |

Mỗi file có trọng số bằng nhau trong AR trung bình. AR gộp chia tổng số SFC nhận cho 87.926. Chi phí tính trên tập SFC được nhận của từng chính sách. Các file khác nhau về đơn giá và tài nguyên, nên xem thêm chi phí từng file trước khi kết luận hiệu quả sử dụng tài nguyên.

DefaultBaseline chọn SFC có deadline gần nhất, sau đó chọn máy chủ còn nhiều CPU nhất trong số ứng viên hợp lệ. Ba model dùng chuẩn hóa và trọng số Pareto của từng checkpoint. Mỗi lần chạy khởi tạo lại môi trường. Đã kiểm tra SHA-256 đầu vào, ID, thời điểm đến, độ dài và kết quả của 351.704 lượt SFC trên 144 lượt đánh giá. Không cập nhật trọng số.

## AR trung bình theo nhóm

| Nhóm 12 file | DefaultBaseline | CONUS | Fine-tune | Cogent |
|---|---:|---:|---:|---:|
| Cogent | 65,12% | 62,68% | 61,36% | 61,12% |
| CONUS | 54,75% | 52,28% | 51,70% | 50,18% |
| NSF | 65,84% | 62,82% | 60,07% | 60,56% |
| Easy | 89,40% | 88,03% | 86,99% | 86,86% |
| Normal | 77,78% | 73,49% | 70,06% | 69,44% |
| Hard | 18,52% | 16,26% | 16,07% | 15,57% |

Hai file CONUS epoch 25 thắng baseline là `nsf_urban_easy` (2.505 so với 2.487) và `conus_rural_easy` (14 so với 5). Khoảng cách AR trung bình bất lợi nhất cho CONUS so với baseline nằm ở nhóm normal, khoảng 4,30 điểm phần trăm.

## Phân tích độ dài và tải

| Độ dài | Số request | Baseline nhận | CONUS nhận | Chênh lệch |
|---|---:|---:|---:|---:|
| 1 VNF | 60.711 | 40.392 | 37.257 | −3.135 |
| 2 VNF | 17.832 | 10.710 | 10.929 | +219 |
| 3 VNF | 9.227 | 4.587 | 5.047 | +460 |
| 4–5 VNF | 156 | 1 | 6 | +5 |

Chuỗi 1 VNF chiếm 69,05%, trong khi tập train Cogent và CONUS có 2–8 VNF. Trên 27.215 chuỗi nhiều VNF, AR gộp của CONUS là 58,72% so với 56,21% của baseline. Các nhóm cùng cạnh tranh tài nguyên trong từng lượt chạy. Kết quả phân nhóm chưa chứng minh độ dài là nguyên nhân duy nhất.

35 file có 2.408–2.640 SFC đến trong 50 slot, tương đương 48,16–52,80 SFC/slot. Tập train dùng cường độ 2 trên Cogent và 1,42 trên CONUS. Cả cấu hình link, tài nguyên, vị trí máy chủ và yêu cầu cũng thay đổi. Không so trực tiếp AR tổng hợp với kết quả validation Experiment 07–09 để kết luận model bị quên kiến thức. Không tìm thấy request trùng toàn bộ trường với tập train Experiment 02 và 06.

Với CONUS epoch 25, số lần từ chối chính do CPU cao hơn baseline 1.649, do băng thông cao hơn 1.640 và RAM cao hơn 821. Xung đột lịch giảm 1.554 và quá deadline giảm 105. Đây là thống kê lý do chính cho mỗi request. Cần kiểm tra quyết định cụ thể trước khi điều chỉnh reward.

### Ngoại lệ conus_rural_easy

File này có 300 SFC, 52 máy chủ và thời điểm đến dạng số thực từ 2,27 đến 1.497,09. Model CONUS bị từ chối 286 lần vì deadline. Ngay cả khi không có cạnh tranh tài nguyên, 137 SFC có đường ngắn nhất từ nguồn đến đích đã vượt thời hạn. Khi tính cả xử lý, **ít nhất 201/300 SFC không thể hoàn thành đúng hạn**.

Trong file này, độ trễ riêng của từng loại VNF bằng 0 theo loader. Với chuỗi dài k, cận dưới là giá trị nhỏ nhất trên mọi máy chủ u của `dist(nguồn,u) + k × d_v(u) + dist(u,đích)`. Bất kỳ cách đặt nào đều phải đi qua máy chủ có thời gian xử lý nhỏ nhất trong số máy chủ đã chọn. Tổng thời gian xử lý ít nhất bằng k lần thời gian xử lý tại máy đó. Đã xác minh cả bốn chính sách đều từ chối 201 SFC này. [Bảng cận dưới](../runs/testcase_eval/conus_rural_easy_bounds.csv)

Giữ đủ 36 file trong kết quả chính. Nếu loại file ngoại lệ, AR trung bình lần lượt là baseline 63,62%, CONUS 60,82%, fine-tune 59,29% và Cogent 58,90%. Thứ hạng không đổi.

## Khuyến nghị

1. Giữ kế hoạch Experiment 10 trên đúng validation Cogent để kiểm tra khả năng duy trì kiến thức. Lần chạy này là đánh giá riêng trên các file gốc.
2. Nếu mục tiêu là cải thiện trên tải cao, tạo tập train riêng thay đổi lần lượt cường độ đến và tỷ lệ SFC một VNF. Giữ cố định các yếu tố còn lại khi so sánh với baseline. Không đưa 36 file vừa đánh giá vào tập train.
3. Nếu triển khai trên tải tương tự các file gốc, dùng baseline làm mốc vận hành. Kiểm chứng riêng các kịch bản nhiều VNF trước khi chọn chính sách.

## Tái chạy

Từ thư mục gốc, chạy `.\.venv\Scripts\python.exe -B -m scripts.eval_testcases --workers 4`. Thêm `--resume` để dùng lại kết quả đã hoàn thành khi dữ liệu và checkpoint không đổi. Script trích trọng số suy luận vào thư mục kết quả để tránh nạp lại replay buffer mỗi lần. Bảng cận dưới là phân tích riêng.

[Script](../scripts/eval_testcases.py) · [Tổng hợp](../runs/testcase_eval/summary.csv) · [Theo độ dài](../runs/testcase_eval/by_length.csv) · [Chi tiết và lý do từ chối](../runs/testcase_eval/scenarios.csv)
