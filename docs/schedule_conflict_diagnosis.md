# Vì sao SFC bị từ chối với schedule_conflict?

17/12/2026 · [Experiment 10 tải cao](experiment_10_high_load_review.md) · CONUS · Epoch 2 · CPU · Seed 42 · Epsilon 0

**Nguyên nhân chính là các máy chủ còn đủ tài nguyên lúc xét nhưng đã có lịch dùng tài nguyên trong khoảng VNF cần chạy.** Môi trường thử đặt ngay tại thời điểm quyết định. Khi hết ứng viên, SFC bị từ chối ngay cả khi vẫn còn thời gian trước deadline. Phép kiểm tra độc lập không tìm thấy trường hợp bỏ sót phương án đặt VNF đầu ngay tại thời điểm này trong 6.789 ca đã kiểm tra.

## Bằng chứng từ một SFC thật

[episode_0001.json](../data/conus_high_load/val/episode_0001.json) · SFC 144, một VNF, deadline 17,264.

| Thời điểm | Sự kiện |
|---|---|
| 6,000 | SFC 111 đến trước, có 3 VNF. Môi trường nhận SFC này và đặt trước VNF thứ 2 trên máy chủ 28 từ 10,813 đến 15,300. |
| 9,000 | SFC 144 đến, cần 14,836 CPU. Có 18 máy bị loại vì CPU, 3 vì RAM. Chỉ còn máy 28 với 24,692 CPU trống. |
| 9,000–12,878 | Đây là khoảng máy 28 phải giữ tài nguyên nếu nhận yêu cầu mới, gồm thời gian truyền đến máy và xử lý. |
| 10,813 | VNF thứ 2 của SFC 111 bắt đầu, CPU trống còn 9,856. Mức này thấp hơn 14,836 nên SFC 144 bị từ chối từ lúc 9,000. RAM và HDD cũng không đủ trong khoảng cần giữ. |

Thứ tự đến đúng. Không được bỏ kiểm tra tài nguyên trên toàn khoảng. Nếu thử lại SFC 144 ở t = 10 trên cùng lịch đã cam kết thì có một phương án gồm cả đường ra đích. Phép thử không cấp tài nguyên hoặc thay đổi kết quả gốc.

## Phân loại lại xung đột

Đã chạy lại checkpoint trên 8 episode validation và đối chiếu theo file và ID. Cả 9.947 kết quả nhận hoặc lý do từ chối khớp log. Có 1.751 SFC được nhận, 8.196 bị từ chối, trong đó 6.818 mang nhãn schedule_conflict.

| Loại xung đột theo thời gian trong các ứng viên ở bước thất bại | SFC |
|---|---:|
| Chỉ ghi nhận xung đột trên máy chủ | 6.671 |
| Có cả ứng viên xung đột máy chủ và ứng viên xung đột link | 138 |
| Chỉ ghi nhận xung đột link | 9 |

Cách phân nhóm chỉ xét các ứng viên bị gắn schedule_conflict. Những máy chủ khác của cùng SFC vẫn có thể bị loại vì thiếu tài nguyên ngay từ đầu hoặc quá deadline. [placement_options](../env/nfv_env.py#L400) chọn lý do phổ biến nhất ở bước sâu nhất đã thử. Vì vậy, đếm lý do chính CPU thấp không đồng nghĩa với CPU ít gây khó khăn.

**6.789/6.818 ca (99,57%) xảy ra tại VNF đầu**, 23 tại VNF sau và 6 tại bước nối đích. Trong 6.789 ca đầu, có 20.813 lượt ứng viên bị gắn schedule_conflict. Có 16.225 lượt thiếu CPU trong khoảng yêu cầu, 11.534 thiếu RAM, 13.013 thiếu HDD và 159 bị xung đột link. Một máy có thể cùng thiếu nhiều tài nguyên.

Trong 6.787 ca ở VNF đầu có xung đột máy chủ, script truy lại một lần giảm tài nguyên mẫu cho mỗi SFC. Cả 6.787 lần đều trùng thời điểm bắt đầu một VNF thứ 2 trở đi của SFC đã được nhận. Trong đó 6.750 SFC đặt trước đến ở slot trước và 37 đến cùng slot. Đây là thống kê mẫu đầu tiên của mỗi ca, không đếm tất cả lịch chồng nhau.

## Kiểm tra tìm đường và khả năng chờ

| Tải danh định | Tổng xung đột | Tại VNF đầu | Còn cách đặt ngay theo kiểm tra độc lập | Có phương án bước đầu nếu lùi 1 slot |
|---|---:|---:|---:|---:|
| 5 | 96 | 91 | 0 | 68 |
| 15 | 890 | 886 | 0 | 684 |
| 30 | 2.109 | 2.101 | 0 | 1.472 |
| 50 | 3.723 | 3.711 | 0 | 2.726 |
| Tổng | 6.818 | 6.789 | 0 | 4.950 |

Kiểm tra độc lập dùng NetworkX tìm đường trễ thấp nhất tới từng máy chủ trên các link đủ băng thông tại thời điểm bắt đầu. Nếu tài nguyên node không đủ tới lúc hoàn thành sớm nhất, đi đường lâu hơn cũng không thể giúp khi giữ cùng thời điểm bắt đầu. Nếu link thiếu băng thông trong khoảng tối thiểu đó, loại link và tìm lại. Phép kiểm tra áp dụng cho VNF đầu theo quy ước giữ tài nguyên của môi trường hiện tại. Chưa loại trừ lỗi ở những bước sau hay ở tập dữ liệu khác.

Trong 4.950 ca có phương án khi lùi một slot, 2.480 là SFC một VNF đã qua cả kiểm tra nối đích, 2.470 là SFC dài mới qua bước đầu. Mỗi phép thử giữ riêng lịch tại thời điểm xét, không xử lý thêm các SFC cạnh tranh. **Không thể cộng 4.950 vào số SFC được nhận hoặc suy ra AR mới.**

## Hướng cải thiện

1. Xác nhận bài toán cho phép chờ trước khi sửa. Nếu bắt buộc xử lý ngay, giữ quy tắc hiện tại và thử thay đổi thứ tự ưu tiên SFC, đặc biệt giữa chuỗi ngắn và dài.
2. Nếu được chờ, thử một lần ở slot kế tiếp riêng cho SFC chưa đặt VNF đầu, giữ nguyên deadline. Tách hàng chờ khỏi queue hiện tại vì [step_time](../env/nfv_env.py#L734) không tiến thời gian khi queue còn phần tử. Đo lại toàn bộ episode có cạnh tranh thực, ghi AR, thời gian chờ, quá deadline và AR theo độ dài.
3. Giữ kiểm tra [tài nguyên theo khoảng](../env/nfv_env.py#L298). Làm rõ giả định [giữ CPU, RAM, HDD từ đầu chặng truyền](../env/nfv_env.py#L335) trước khi thay đổi. Nếu CPU chỉ cần khi dữ liệu tới máy chủ, đó là một biến thể mô hình cần đối chứng riêng.
4. Khi cải thiện log, lưu thêm nguyên nhân node hoặc link và thời điểm tài nguyên giảm. Thử các thay đổi trên cùng checkpoint trước khi tốn thêm epoch.

[Chi tiết 6.818 ca](../runs/schedule_diagnostics/conflicts.csv) · [Dữ liệu từng episode](../runs/schedule_diagnostics/) · [Script tái hiện](../scripts/diagnose_schedule.py). Chạy từ thư mục gốc với `.\.venv\Scripts\python.exe -B -m scripts.diagnose_schedule`. Script dùng lớp môi trường chẩn đoán riêng và không ghi lại checkpoint huấn luyện.
