# Rà soát môi trường NFV sau khi sửa `allocate()`

Ngày 14/12/2026 · HRL-VGAE-remaster · Bản làm việc dựa trên `b3e4005`, gồm thay đổi cục bộ tại `env/nfv_env.py` và `train.py`.

## Kết quả sau khi sửa E01–E10

Đã chạy lại `DefaultBaseline` trên cùng 50 file, gồm các bản trùng. Phần mô phỏng dùng đồ thị, yêu cầu, hai quy tắc chọn hành động và vòng xử lý thật. Tensor và embedding được thay thế khi kiểm tra do môi trường Conda thiếu PyTorch. Số liệu dưới đây dùng để kiểm tra các ràng buộc mô phỏng.

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Tổng yêu cầu | 96.435 | 96.435 |
| Chấp nhận | 58.125 | 52.555 |
| Từ chối | 38.310 | 43.880 |
| Chọn trước thời điểm đến gốc | 1.060 | 0 |
| Chấp nhận dù quá hạn gốc | 3.526 | 0 |
| File có tài nguyên vượt giới hạn | 0 | 0 |

Mỗi yêu cầu trong lần chạy mới có lượt quyết định tại đúng thời điểm đến. Sau mốc cuối của từng lịch, CPU, RAM, HDD và băng thông đều trở về tổng dung lượng trong sai số 1e−8. Việc áp dụng đồng thời nhiều thay đổi làm thay đổi các quyết định về sau, nên chênh lệch AR phản ánh cả bộ quy tắc mới.

- **E01–E03.** Đồng hồ xử lý mốc đến dạng số thực. Hạn là `T + d_max`, sai số so sánh 1e−9. Node giữ tài nguyên từ đầu chặng truyền đến hết xử lý. Băng thông giữ từ đầu mỗi chặng đến hết SFC. Nếu kéo dài lịch gặp xung đột, hoàn tác cả yêu cầu.
- **E04–E05.** Replay cấp cao chờ đến quyết định tiếp theo, chiết khấu theo quyết định. Khi đường ban đầu không khả thi, bộ định tuyến thử theo độ trễ và loại cạnh xung đột. Các node ứng viên cùng chặng dùng chung cây Dijkstra. Thuật toán vẫn chọn tuần tự từng VNF, không quay lui để đặt lại các VNF trước.
- **E06–E08.** Mạng ngẫu nhiên mặc định có 8.000 đơn vị RAM và HDD mỗi máy chủ, trung bình 20 yêu cầu mỗi đợt cách nhau 100 đơn vị trong `[0,500)`. Quan sát lấy hàng đợi hiện tại. Loader yêu cầu VNF có CPU dương. Chặng đích cùng node có thể dài 0. Các cấp phát tạm được theo dõi để tránh hoàn tác lặp.
- **E09–E10.** Chuẩn hóa theo cấu hình, lưu thang đo trong checkpoint mới. Checkpoint cũ thiếu trường này dùng mặc định của cấu hình. Log tính hop vật lý và tích phân mức sử dụng từ 0 đến mốc muộn nhất giữa quyết định cuối và kết thúc đặt chỗ.

Đã chạy 10 [kiểm thử hồi quy](../tests/test_nfv_env.py) bằng `python -m unittest discover -s tests -v`, 2.500 lần đối chiếu tài nguyên và hai ca replay với khoảng cách giữa các yêu cầu bằng 0 và 4,5. Huấn luyện mạng và nạp lại checkpoint thật còn cần kiểm tra với PyTorch.

## Kết luận trước khi sửa

Các mục từ đây ghi lại lỗi, số liệu và vị trí mã tại thời điểm review ban đầu. Số dòng có thể thay đổi sau khi sửa.

Kiểm tra dung lượng trên toàn khoảng đã chặn được trường hợp hai SFC đặt lịch chồng nhau vượt sức chứa. **Ba việc cần xử lý trước khi dùng tỷ lệ chấp nhận (AR) để so sánh thuật toán** là bảo toàn lượt quyết định của nhóm yêu cầu cuối, thống nhất độ chính xác của thời gian và xác định thời điểm trả băng thông. Hai việc sau phụ thuộc vào quy ước mô phỏng.

| Ưu tiên | Mã | Phát hiện | Hệ quả chính |
|---|---|---|---|
| P1 | E01 | Đồng hồ nhảy tiếp khi đã có yêu cầu chờ | Yêu cầu cuối bị trễ hoặc bị loại trước lượt chọn |
| P1 | E02 | Loader làm tròn thời điểm đến và ngân sách trễ | Có thể phục vụ sớm hoặc nhận quá hạn gốc |
| P1 | E03 | Lịch băng thông và sự kiện kết thúc dùng hai mốc khác nhau | Một SFC khác có thể dùng lại đường truyền sớm hơn quy định trong README |
| P1 | E04 | Agent cấp cao lưu trạng thái kế tiếp trước khi có lượt quyết định mới | Mất phần giá trị tương lai khi hàng đợi tạm rỗng |
| P2 | E05 | Chỉ xét một đường đến mỗi node tại thời điểm bắt đầu | Có thể loại node dù còn đường khả thi |
| P2 | E06 | Mạng ngẫu nhiên thiếu dung lượng RAM và HDD | SFC có nhu cầu dương bị chặn ở mọi máy chủ trong chế độ này |
| P2 | E07 | Cache có thể cũ sau khi đổi hàng đợi hoặc thời gian | Quan sát trả về khác trạng thái hiện tại |
| P2 | E08 | Thiếu kiểm tra đầu vào và nhận dạng VNF qua CPU | Có thể tăng tài nguyên hoặc tính thiếu trễ, chi phí với dữ liệu biên |
| P2 | E09 | Chuẩn hóa dùng toàn bộ yêu cầu của episode | Đặc trưng hiện tại phụ thuộc yêu cầu tương lai nếu mô phỏng online |
| P2 | E10 | Số hop và mức sử dụng ghi log dễ bị hiểu sai | Thống kê không phản ánh đúng đường đi hoặc tải theo thời gian |

P1 cần giải quyết trước thí nghiệm dựa trên phần bị ảnh hưởng. P2 cần xử lý khi dùng chế độ hoặc chỉ số tương ứng. Các đề xuất dưới đây dành cho review, chưa áp dụng vào mã nguồn.

## Bằng chứng và phạm vi

### Cấp phát, rollback và action mask

- Đã đối chiếu **2.500 lần thử** với bảng dung lượng độc lập, seed 512, 100 lượt reset, mỗi lượt 25 khoảng ngẫu nhiên trên 25 đơn vị thời gian. Mỗi loại tài nguyên có dung lượng 10, mỗi lần xin từ 0 đến 8. Sau mỗi lần thử, đối chiếu cả 25 mốc cho CPU, RAM, HDD và băng thông. Kết quả khớp ở cả 515 lượt giữ cấp phát, 249 lượt cấp rồi hoàn tác và 1.736 lượt từ chối.
- Đã chạy ca A/B cho cả bốn loại tài nguyên. A đặt 8 trong `[5,8)`, B xin 5 trong `[3,9)` trên dung lượng 10. B bị từ chối, lịch A được bảo toàn. B có thể đặt `[3,5)` hoặc `[8,9)`. Đảo thứ tự thì A bị chặn. Khi chỉ cạnh cuối thiếu băng thông, đồ thị trước và sau lần thử giống nhau. Đường 0–1–0 xin 6 trên cạnh vô hướng dung lượng 10 cũng bị chặn đúng vì dùng cùng cạnh hai lần.
- `build_ll_mask()` chỉ lọc tại thời điểm bắt đầu. Trong `run_episode()`, từng node ứng viên được kiểm tra tiếp bằng `can_allocate()` sau khi xác định đường và thời gian phục vụ. `allocate()` kiểm tra lần cuối trước khi ghi, kể cả ở chặng đích. Mask đã lọc được lưu trước khi đặt VNF kế tiếp để dùng khi học. Caller mới cần dùng đủ hai bước khi xây dựng tập hành động.

Nguồn [kiểm tra và cấp phát](../env/nfv_env.py#L338), [lọc node và rollback](../env/nfv_env.py#L535), [tạo mask trong vòng train](../train.py#L261), [chặng đích](../train.py#L331).

### Kiểm tra trên dữ liệu repo

Đã chạy `NFVEnvironment` với NumPy 2.4.6 và NetworkX 3.6.1 trong Conda `notebook`. Để kiểm tra vòng quyết định khi thiếu PyTorch, đã nạp riêng hàm `run_episode()` và hai phương thức chọn hành động từ mã nguồn, dùng `DefaultBaseline` với `train=False`. Agent chọn SFC có deadline sớm nhất và máy chủ còn nhiều CPU nhất trong mask. Phần tensor và embedding được thay bằng đối tượng giả vì hai nhánh lựa chọn này chỉ dùng hàng đợi, đồ thị và mask. Loader, định tuyến, timeline, kiểm tra deadline, rollback và bộ đếm dùng mã thật. Kết quả kiểm tra mô phỏng dưới đây chưa đánh giá chính sách HRL, VGAE, gradient hoặc checkpoint.

Đã chạy hết 50 file JSON có yêu cầu trong `data/` và `train/`, tính cả các file trùng. Mỗi lần kết thúc episode đều kiểm tra `accepted + rejected = total_attempted = len(R)` và quét mọi giá trị trên lịch của từng node, cạnh.

| Kết quả trên 50 file | Số lượng |
|---|---:|
| Tổng lượt yêu cầu | 96.435 |
| Chấp nhận / từ chối | 58.125 / 38.310 |
| File có tài nguyên âm hoặc vượt dung lượng, dung sai 1e−8 | 0 |
| Yêu cầu bị loại bên trong `step_time()` trước lượt chọn | 0 |
| Quyết định trễ hơn `arrival_time` sau khi loader làm tròn | 1.785 |
| Quyết định sớm hơn `T` gốc trong JSON | 1.060 |
| SFC được nhận nhưng hoàn thành sau `T + d_max` gốc | 3.526 |

Hai dòng so sánh với JSON dùng dung sai 1e−9. Các nhóm thời gian có thể giao nhau. E01 gây trễ trong lượt quét này. Trường hợp E01 loại hẳn yêu cầu được tái hiện riêng trên đồ thị nhỏ.

Trên [episode train mặc định](../data/train/episode_0000.json), baseline nhận 389 và từ chối 2.213 trong 2.602 SFC. **66 trong 389 SFC được nhận có thời điểm hoàn thành vượt hạn gốc** theo `T + d_max`. Cả 52 yêu cầu của nhóm cuối được xử lý trễ khoảng 0,001233 đơn vị thời gian so với mốc 49. Sau khi sửa, quyết định ở bước trước sẽ thay đổi tài nguyên của bước sau nên cần chạy lại để đo AR.

## P1 · Logic ảnh hưởng đến kết quả

### E01 · Hàng đợi cuối bị bỏ qua trong `step_time()`

**Đã tái hiện.** A đến lúc 0, hoàn tất xử lý tại 5, đến đích tại 6, deadline 10. B là yêu cầu cuối, đến lúc 1, deadline 3. Sau khi commit A, một lần gọi `step_time()` đưa B vào hàng đợi ở 1, nhảy tiếp đến sự kiện 5 rồi loại B. Kết quả là `t=5, done=True, rejected=1`. Agent chưa có lượt chọn B. Khi B có deadline dài hơn, nó vẫn mất một phần ngân sách trễ.

**Đề xuất.** Sau khi xử lý mọi sự kiện cùng mốc và nạp yêu cầu đến, trả quyền quyết định ngay nếu còn yêu cầu hợp lệ. Chỉ tìm mốc tiếp theo khi hàng đợi rỗng. Phân biệt kết thúc lượt quyết định và kết thúc mọi tác vụ nếu cần đo tải đến khi mạng rảnh.

**Điều kiện đạt.** Ca trên phải trả `t=1, done=False, rejected=0`, hàng đợi có B. Lặp lại với nhiều yêu cầu đến cùng lúc và sự kiện hoàn thành đúng lúc B đến. Mỗi SFC được ghi nhận đúng một lần.

Nguồn [đồng hồ dataset](../env/nfv_env.py#L629), [nạp yêu cầu](../env/nfv_env.py#L285), [vòng quyết định](../train.py#L202).

### E02 · Quy tắc làm tròn thay đổi deadline trong dữ liệu

**Đã đo.** README mô tả hạn bằng `T + d_max`. Loader dùng `floor(T) + ceil(d_max)`. Trong 50 file JSON có danh sách yêu cầu ở `data/` và `train/`, 95.372 bản ghi có `d_max` lẻ và 1.063 có `T` lẻ. Số bản ghi tính theo từng file, gồm cả các bản trùng.

- Ở file train mặc định, `R[6]` có `T=0`, `d_max=4,702813`. Lần chạy baseline hoàn thành ở 4,837825 và được nhận vì hạn đã làm tròn lên 5.
- Ở [episode Cogent](../data/cogent_uniform_hard/episode_0000.json), `R[0]` đến tại 1,874232 nhưng loader đưa vào mốc 1. Trường hợp này còn làm hạn tuyệt đối sớm hơn hạn gốc.

**Đề xuất.** Nếu tuân theo README, giữ số thực từ loader đến hàng đợi và kiểm tra deadline. Đồng hồ cần xét cả thời điểm đến tiếp theo, kể cả khi nằm giữa hai mốc nguyên. Chỉ đổi kiểu dữ liệu ở loader vẫn có thể khiến yêu cầu đợi đến mốc nguyên tiếp theo. Nếu bài toán bắt buộc time slot, ghi rõ cách lượng tử hóa thời điểm đến, deadline và thời gian phục vụ, rồi áp dụng cùng quy tắc cho train và test.

**Điều kiện đạt theo thời gian liên tục.** Không chọn trước `T`. Hoàn thành đúng hạn được nhận, vượt hạn bị từ chối với sai số số thực đã quy định. Ca `R[6]` bị loại khi giữ nguyên đường và thời gian nêu trên.

Nguồn [quy ước SFC](../readme.md#L17), [loader](../data/loader.py#L89), [chọn mốc](../env/nfv_env.py#L621), [kiểm tra hạn](../train.py#L351).

### E03 · Băng thông được trả trước mốc ghi trong hàng đợi sự kiện

**Đã tái hiện.** Cạnh 0–1 có dung lượng 10. Chặng đầu dùng 4 trong `[0,2)`, chặng cuối 1–2 chạy trong `[2,3)`. Tại 2,5, truy vấn cạnh 0–1 trả về 10. Sự kiện trả băng thông của cạnh này lại đặt ở 3. Theo README, cạnh phải còn 6 đến sát mốc 3. Hàm xử lý sự kiện chỉ lấy sự kiện ra khỏi heap. Timeline quyết định dung lượng thực tế.

**Đề xuất theo README.** Lập kế hoạch toàn SFC, sau đó kiểm tra đồng thời mọi khoảng giữ băng thông đến `pipeline_end`. Cộng các lượt sử dụng trùng cạnh theo quy ước đã chọn, kiểm tra cả đặt chỗ từ SFC khác. Nếu kéo dài một khoảng gây xung đột, hoàn tác trọn SFC. Dùng cùng mốc đã xác nhận để tạo sự kiện. Nếu mô hình chủ đích trả theo chặng, dùng `t_end` từng chặng cho heap và sửa mô tả README. Cả hai cách đều cần tránh cộng tài nguyên lần hai khi xử lý heap.

**Quyết định liên quan.** CPU, RAM và HDD hiện được giữ từ đầu chặng truyền đến hết xử lý. Nếu chỉ tính thời gian thực thi trên máy chủ, cần tách khoảng `[serve_start,serve_end)` khỏi khoảng truyền. Đó là lựa chọn mô hình. Kiểm thử riêng trường hợp hai VNF cùng node, đi lại cùng cạnh và xung đột chỉ xuất hiện ở phần kéo dài.

Nguồn [quy tắc commit](../readme.md#L20), [khoảng giữ từng chặng](../train.py#L273), [sự kiện](../env/nfv_env.py#L399), [xử lý heap](../env/nfv_env.py#L453).

### E04 · Trạng thái kế tiếp của agent cấp cao có thể rỗng giữa episode

**Đã tái hiện ở bước ghi kinh nghiệm.** Với hai SFC đến lúc 0 và 4, sau SFC đầu, `store_transition()` nhận `done=0` nhưng danh sách hành động kế tiếp rỗng. Vòng train mới tiến đồng hồ sau đó. Khi đọc mẫu này, `HLAgent.train_step()` đặt mục tiêu bằng phần thưởng tức thời vì không có ứng viên. Quyết định hiện tại có thể giữ tài nguyên đến lượt sau, nhưng giá trị của lượt sau bị bỏ khỏi mục tiêu. Phần tính mục tiêu đã được kiểm tra bằng đọc code.

**Đề xuất.** Nếu một episode trải qua nhiều đợt đến, giữ tạm chuyển tiếp đến khi có trạng thái quyết định kế tiếp hoặc kết thúc thật. Dùng đồng bộ đồ thị, hàng đợi và thời gian của lượt mới. Chốt hệ số chiết khấu theo số quyết định hoặc thời gian thực trôi qua.

**Điều kiện đạt.** Khi còn B ở tương lai, mẫu của A trỏ đến trạng thái có B. Chỉ mẫu cuối cùng có `done=1`. Kiểm tra thêm trường hợp hàng đợi còn SFC cùng mốc để tránh tiến thời gian thừa.

Nguồn [ghi replay](../train.py#L453), [tiến thời gian](../train.py#L481), [tính mục tiêu Q](../agents/hl_agent.py#L153).

## P2 · Tình huống biên và chất lượng mô phỏng

### E05 · Đường ngắn nhất bị chặn giữa chặng có thể che mất đường khác

**Đã tái hiện.** Đồ thị tam giác có độ trễ 0–1 bằng 1, 1–2 bằng 1, 0–2 bằng 3. Các cạnh đều có dung lượng 10. Cạnh 0–1 đã đặt 8 trong `[1,4)`. SFC cần 5 từ lúc 0, xử lý tại node 2 mất 1. Dijkstra chọn 0–1–2 theo trạng thái tại 0. Kiểm tra khoảng `[0,3)` loại đường này, trong khi đường trực tiếp 0–2 khả thi suốt `[0,4)`. Vòng train loại node 2 ngay sau lần thử đầu. Chặng đến đích có cùng giới hạn.

**Đề xuất.** Nếu mục tiêu là tìm phương án khả thi, thử thêm đường thay thế có giới hạn sau xung đột băng thông, tính lại thời điểm kết thúc và kiểm tra lại toàn khoảng. Giữ kiểm tra cuối trong `allocate()`. Nếu chủ đích là một đường cho mỗi node, báo cáo rõ giới hạn của chiến lược định tuyến. Thử đường khác trong cùng lượt chọn vẫn là một lần xử lý SFC.

Nguồn [Dijkstra](../utils/dijkstra.py#L54), [lọc ứng viên](../train.py#L263), [định tuyến tới đích](../train.py#L331).

### E06 · Chế độ sinh mạng ngẫu nhiên thiếu RAM và HDD

**Đã tái hiện.** Sau `reset()` với cấu hình mặc định, `build_ll_mask(1,1,1).sum()` bằng 0. Hàm sinh mạng gán CPU nhưng thiếu `ram_total` và `hdd_total`, nên timeline lấy mặc định 0. Bộ sinh VNF vẫn tạo nhu cầu RAM và HDD dương. Chế độ đọc JSON nạp các trường này riêng.

**Đề xuất.** Bổ sung dung lượng và đơn vị RAM, HDD vào cấu hình mạng ngẫu nhiên. Kiểm tra có node hợp lệ cho một VNF nhỏ. Kiểm tra thêm quy ước tốc độ đến. Với cấu hình hiện tại, chỉ sinh yêu cầu mỗi 100 đơn vị với kỳ vọng 20/100 = 0,2 yêu cầu mỗi lần. Tại mốc 500, hàm có thể sinh yêu cầu rồi trả `done=True`. Cần xác định khoảng mô phỏng là `[0,500)` hay có xử lý mốc 500 để không bỏ sót yêu cầu vừa tạo.

Nguồn [sinh mạng và VNF](../utils/graph_generator.py#L81), [khởi tạo dung lượng](../env/nfv_env.py#L133), [điều kiện dừng](../env/nfv_env.py#L656), [loader JSON](../data/loader.py#L59).

### E07 · Hai cache có thể trả dữ liệu cũ

| Ca đã chạy | Kết quả | Cách sửa |
|---|---|---|
| Reset với một SFC, gọi `remove_sfc_from_queue()`, đọc lại `_get_obs()` cùng mốc | `env.queue` rỗng nhưng quan sát vẫn có một SFC | Chỉ cache tensor đồ thị, lấy hàng đợi hiện tại khi dựng quan sát, hoặc tăng phiên bản khi thay hàng đợi |
| Ba cạnh dung lượng 10, cấp 5 trên một cạnh trong `[0,1)`, đọc tải lúc 0 rồi tiến đến 1 khi chưa đăng ký sự kiện commit | `get_load_std()` vẫn bằng 0,288675 trong khi tính trực tiếp bằng 0 | Dùng khóa gồm thời gian và phiên bản tài nguyên, hoặc xóa cache mỗi lần đổi thời gian |

Vòng train đọc trực tiếp `env.queue` và thường có sự kiện khi commit. Hai ca này chứng minh vấn đề ở API, chưa đo được mức ảnh hưởng lên reward khi chạy bình thường.

Nguồn [cache quan sát](../env/nfv_env.py#L463), [cache tải](../env/nfv_env.py#L573), [xóa khỏi hàng đợi](../env/nfv_env.py#L665).

### E08 · Cần ràng buộc đầu vào và phân biệt loại thao tác

| Ca đã chạy | Hiện tượng | Đề xuất kiểm tra |
|---|---|---|
| CPU tổng 10, gọi `allocate()` với CPU yêu cầu −2 | Trả thành công, CPU trống thành 12 | Chặn nhu cầu âm, NaN và vô cực trước khi ghi. Xác thực dữ liệu ngay khi nạp |
| Đặt 2 CPU, hoàn tác cùng bản ghi hai lần | CPU trống thành 12 | Đánh dấu giao dịch đã kết thúc hoặc ngăn gọi lặp. Vòng train hiện chỉ rollback một lần khi thất bại |
| Xin 100 CPU trong `[0,0)` trên node có 10 CPU | Trả thành công, lịch không đổi | Quy định rõ trường hợp độ dài 0. Chặng đích cùng node có thể là thao tác rỗng hợp lệ |
| VNF có CPU bằng 0, RAM và HDD bằng 1, trễ truyền 1 và xử lý 1 | `compute_embedding_delay()` trả 1 dù chặng kết thúc ở 2 | Dùng loại thao tác VNF hoặc chặng đích rõ ràng. Tính cả RAM, HDD và trễ khi CPU bằng 0, hoặc cấm VNF này từ loader |

Điều kiện `cpu_req > 0` còn quyết định khi nào lấy VNF kế tiếp để tính trễ, tạo sự kiện và cộng chi phí. Một VNF có CPU bằng 0 có thể làm lệch cả ánh xạ VNF phía sau. Trong 50 file đã quét, không thấy loại VNF có `c_f=0`. Bộ sinh ngẫu nhiên có thể sinh giá trị này.

Nguồn [kiểm tra dung lượng](../env/nfv_env.py#L346), [tính trễ](../env/nfv_env.py#L434), [rollback](../env/nfv_env.py#L553), [chi phí](../utils/deploy_cost.py#L25).

### E09 · Thông tin tương lai đi vào đặc trưng và reward

**Đã tái hiện.** Giữ nguyên yêu cầu hiện tại cần băng thông 4. Chỉ tăng băng thông yêu cầu đến sau từ 4 lên 8. Đặc trưng băng thông chuẩn hóa hiện tại đổi từ 1 xuống 0,5. Khi reset, môi trường dùng cực đại của toàn episode cho băng thông, độ dài chuỗi, ngân sách trễ, CPU và doanh thu.

**Đề xuất.** Với đánh giá online, cố định thang đo từ cấu hình hoặc tập train, lưu cùng checkpoint và dùng lại khi đánh giá. Thêm kiểm thử hai episode có phần đầu giống nhau nhưng phần sau khác nhau. Các quan sát và reward trên phần đầu phải giống nhau với cùng hành động. Nếu bài toán cho biết trước thống kê toàn trace, cần mô tả giả định đó khi báo cáo.

Nguồn [thang chuẩn hóa](../env/nfv_env.py#L218), [đặc trưng](../env/nfv_env.py#L243), [reward](../train.py#L404).

### E10 · Cách tính hop và tải trong log

**Đối chiếu mã.** `avg_hops` nhận `F_k + 1`, tức số chặng logic. Ví dụ một VNF với đường đến máy chủ qua ba cạnh và đường đến đích qua hai cạnh được ghi là 2, trong khi số hop vật lý là 5. Nếu cần hop vật lý, cộng `max(0, len(path) - 1)` trên mọi chặng, kể cả chặng đích. Nếu cần số chặng, dùng tên `avg_segments`.

`avg_cpu_util` và `avg_link_util` lấy trung bình giữa các node hoặc cạnh tại `env.t` khi kết thúc. Muốn đo trung bình cả episode, cần xác định cửa sổ đo, tích phân mức sử dụng theo độ dài từng khoảng rồi chia cho thời lượng. Ca kiểm tra đơn giản là một tài nguyên dùng 100% trong nửa đầu và rảnh ở nửa cuối. Trung bình thời gian là 50%, giá trị cuối là 0%.

Nguồn [ghi SFC thành công](../train.py#L425), [tổng hợp chỉ số](../utils/metrics.py#L37), [xuất log](../utils/logger.py#L41).

## Cải thiện sau khi thống nhất logic

- **Chi phí định tuyến.** Mỗi VNF chạy Dijkstra cho từng node qua bộ lọc ban đầu. Episode train mẫu có 31 máy chủ. Có thể tính chung cây đường đi từ một nguồn khi đồ thị, thời điểm, yêu cầu băng thông và trọng số giống nhau. Đo số lần tìm đường, thời gian mỗi episode và so sánh mask, đường chọn, AR trước khi thay.
- **Trạng thái cho agent.** Đặc trưng node có CPU và mức dùng băng thông trung bình, còn VNF dùng một đặc trưng CPU. RAM và HDD có trong kiểm tra khả thi. Nếu muốn agent học cách ưu tiên giữ lại các tài nguyên đó cho yêu cầu sau, thử thêm đặc trưng RAM, HDD và chi phí liên quan trong một thí nghiệm riêng. Thay số chiều đầu vào sẽ ảnh hưởng checkpoint. Xem [đặc trưng node](../data/loader.py#L177) và [đặc trưng VNF](../train.py#L93).
- **Cấu hình và khả năng tái lập.** `max_sfc_per_timestep` và `sfc_quota_per_timestep` được khai báo nhưng vòng train xử lý cho đến khi hết hàng đợi. Xác định có cần giới hạn này theo mô hình hay bỏ tùy chọn. `NFVEnvironment.__init__()` đặt lại seed NumPy toàn tiến trình. Có thể dùng RNG riêng cho từng môi trường để tránh ảnh hưởng các lượt chạy song song trong cùng tiến trình. Xem [cấu hình](../config.py#L172) và [khởi tạo](../env/nfv_env.py#L21).
- **Tách dữ liệu đánh giá.** `data/train/episode_0000.json` và `data/testcase/cogent_uniform_hard.json` có cùng SHA-256. Kết quả trên file gốc phù hợp để kiểm tra lại tập train. Khi báo cáo khả năng tổng quát hóa, dùng episode độc lập và ghi rõ tập dùng chọn checkpoint. Xem [quy trình đánh giá](../readme.md#L78).

## Thứ tự sửa và nghiệm thu

1. Chốt quy ước thời gian và giữ tài nguyên ở E02–E03. Viết kiểm thử cho E01–E03 trước khi sửa đồng hồ. Dùng một lịch thống nhất cho cấp phát, hoàn tác, tính trễ và sự kiện.
2. Sửa E04 sau khi xác định đúng lượt quyết định. Kiểm tra E05 trên cả chặng VNF lẫn chặng đích. Lặp lại kiểm thử A/B và kiểm tra tất cả giá trị tại mốc đổi tài nguyên đều nằm trong `[0, tổng dung lượng]` với sai số số thực phù hợp.
3. Trước khi chạy thí nghiệm dài, xác nhận mỗi ID yêu cầu được xử lý đúng một lần, `accepted + rejected = total_attempted = số yêu cầu hợp lệ đầu vào`, không còn SFC chờ khi kết thúc và mọi lịch trả đủ tài nguyên sau mốc cuối. Theo dõi riêng số bị loại trước khi agent chọn, số thất bại do node, đường đi và deadline.
4. Chạy lại cùng dữ liệu và seed với baseline, sau đó chạy HRL thật và kiểm tra replay, loss và các chỉ số mới. Giữ kết quả trước và sau sửa riêng vì tiêu chí chấp nhận đã thay đổi.
