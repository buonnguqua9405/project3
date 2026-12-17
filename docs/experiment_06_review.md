# Experiment 06 · Kiểm tra chuyển từ Cogent sang CONUS

**Đã sẵn sàng đánh giá zero-shot trên validation CONUS.** Cả hai checkpoint Cogent đều xử lý được mạng 75 node. Bản sao epoch 29 cũng cập nhật được cả VGAE, HL và LL trên dữ liệu mới. Có thể giữ kiến trúc hiện tại cho bước tiếp theo.

## 1. Dữ liệu đã tạo

Nguồn là [conus_uniform_hard.json](../data/testcase/conus_uniform_hard.json). Giữ nguyên đồ thị liên thông 75 node, 99 link, 22 máy chủ và 10 loại VNF. Bỏ qua 2.488 request một VNF có sẵn và sinh lại toàn bộ request. [Manifest](../data/experiment_06/manifest.json) ghi tham số, seed từng episode, phân bố độ dài và SHA-256.

| Tập | Seed | Episode | SFC | SFC/slot thực tế | Băng thông TB | Thời hạn xử lý TB |
|---|---:|---:|---:|---:|---:|---:|
| [Train](../data/experiment_06/train/) | 1601 | 20 | 1.415 | 1,415 | 5,32 | 27,57 |
| [Validation](../data/experiment_06/val/) | 1602 | 5 | 338 | 1,352 | 5,39 | 26,10 |
| [Test](../data/experiment_06/test/) | 1603 | 10 | 725 | 1,450 | 5,57 | 27,54 |
| **Tổng** | | **35** | **2.478** | **1,416** | | |

Giữ cấu hình `hard`, 50 slot đến mỗi episode, chuỗi 2–8 VNF, băng thông 1–10 và hệ số trễ 1,0–1,2 như [Cogent](../data/experiment_02/manifest.json). Các thời điểm đến là số nguyên từ 0 đến 49. Chọn cường độ Poisson **1,42 SFC/slot** theo tỷ lệ số máy chủ (2 × 22 / 31). Số yêu cầu thực tế thay đổi theo slot. Cách này giữ gần bằng số yêu cầu kỳ vọng trên mỗi máy chủ, chưa đảm bảo cùng mức sử dụng tài nguyên vì đường đi, dung lượng và nhu cầu VNF cũng khác.

| Số VNF | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 196 | 208 | 193 | 181 | 239 | 194 | 204 |
| Validation | 61 | 47 | 60 | 38 | 43 | 46 | 43 |
| Test | 106 | 98 | 97 | 95 | 105 | 123 | 101 |

Đã đọc lại đủ 35 file bằng `parse_episode`, kiểm tra đồ thị, điểm đầu/cuối, thời gian, deadline, loại VNF và bandwidth. Không phát hiện seed episode trùng hay request trùng toàn bộ trường. Sinh lại trong thư mục tạm cho kết quả khớp SHA-256 của cả 35 file. Ba tập dùng chung một topology CONUS, mỗi tập có các chuỗi yêu cầu riêng.

## 2. Kiểm tra hỗ trợ topology mới

[Chương trình kiểm tra](../scripts/check_experiment_06.py) chạy trên CPU, seed 42. [Kết quả chi tiết](../runs/experiment_06/checks.json) chỉ sử dụng episode train để chạy chính sách và thử cập nhật. Validation và test mới được kiểm tra dữ liệu.

- Mỗi checkpoint lần lượt mã hóa Cogent → CONUS → Cogent trên cùng môi trường. Ma trận embedding có kích thước 104 × 32 → 75 × 32 → 104 × 32. Độ dài mask LL lần lượt là 104, 75, 104. Với nhu cầu bằng 0, mask chọn đúng số máy chủ 31, 22, 31.
- [LLAgent](../agents/ll_agent.py) chấm điểm từng node hợp lệ. Số ứng viên thay đổi theo đồ thị, chiều đặc trưng đầu vào vẫn cố định. Các node trên CONUS có ID liên tục 0–74. Chưa kiểm tra đồ thị có ID rời rạc hay train trộn hai topology trong cùng replay buffer.
- Khi chạy episode, mọi request đều có kết quả và không còn cấp phát tạm chưa xử lý. Bộ kiểm thử hiện có qua 14/14 trường hợp.

### Kiểm tra suy luận trước khi cập nhật

Cùng file [train/episode_0000.json](../data/experiment_06/train/episode_0000.json), epsilon bằng 0, giữ chuẩn hóa và trọng số Pareto từng checkpoint.

| Chính sách | Nhận / 74 | AR |
|---|---:|---:|
| [Epoch 29](../runs/experiment_05/best.pt) | 56 | 75,68% |
| [Epoch 40](../runs/experiment_05/last.pt) | 47 | 63,51% |
| DefaultBaseline | 47 | 63,51% |

Một episode chỉ đủ xác nhận chạy được. Không dùng số liệu này để chọn checkpoint. Trên cả 20 episode train, DefaultBaseline nhận 912/1.415 SFC (64,45%). AR từng episode nằm trong khoảng 53,41–76,67%. Mức tải có cả trường hợp nhận và từ chối để so sánh chính sách.

### Kiểm tra cập nhật trong bộ nhớ

Khởi tạo từ trọng số epoch 29, đồng bộ target network, dùng optimizer và replay buffer mới, epsilon 0,05. Hai episode train đầu có tổng cộng 149 SFC. HL cập nhật 21 lần, LL 34 lần. VGAE loss lần lượt là 2,092 và 1,997. Cả ba mạng đều thay đổi trọng số và giữ giá trị hữu hạn. Không lưu trọng số thử nghiệm và không ghi đè checkpoint nguồn.

## 3. Tái kiểm tra bằng PowerShell

Chạy tại thư mục gốc dự án. Lệnh đầu kiểm tra dữ liệu hiện có. Lệnh thứ hai cần cả hai checkpoint experiment_05 và ghi lại kết quả vào `runs/experiment_06/checks.json`.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.build_experiment_06 --verify
.\.venv\Scripts\python.exe -B -m scripts.check_experiment_06
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Để tạo từ đầu trong một bản dự án chưa có thư mục `data/experiment_06`, dùng lệnh dưới đây. [Script tạo dữ liệu](../scripts/build_experiment_06.py) từ chối ghi đè thư mục đã tồn tại.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.build_experiment_06
```

## 4. Bước tiếp theo

1. **Experiment 07** — Đánh giá epoch 29, epoch 40, DefaultBaseline và GreedyFIFO trên cùng 5 episode validation CONUS, chưa cập nhật trọng số. Báo cáo AR trung bình theo episode, chi phí/SFC và AR theo độ dài. Chọn ứng viên theo quy tắc trong [experiment_05](experiment_05_review.md).
2. **Experiment 08** — Khi fine-tune, khởi tạo từ trọng số nguồn và đặt lại bộ đếm, optimizer, replay buffer, mốc best theo CONUS. Chưa có cờ CLI riêng cho việc này. Dùng nguyên `--resume-train` sẽ khôi phục cả trạng thái huấn luyện và mốc validation của Cogent.
3. Giữ 10 episode test cho so sánh cuối sau khi chốt cấu hình và bổ sung đối chứng train từ đầu.
