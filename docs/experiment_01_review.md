# HRL-VGAE · Đánh giá experiment_01 và kế hoạch cải thiện

Ngày 16/12/2026 · Cogent Uniform Hard · CPU · Seed 42

**Ưu tiên đầu tiên là tạo lại tập train có chuỗi nhiều VNF.** Cả 2.602 SFC dùng để train đều có đúng một VNF. Agent cấp thấp (LL) chưa có cơ hội học tác động của quyết định đặt VNF hiện tại lên bước đặt VNF tiếp theo. Tăng lên 100 epoch với cùng file vẫn giữ giới hạn này.

## 1. Kết quả làm mốc so sánh

Đã hoàn thành 20/20 epoch với 52.040 lượt xử lý trên một episode lặp lại. Agent cấp cao (HL) cập nhật 12.985 lần, LL cập nhật 12.948 lần. Checkpoint cuối nạp được, trọng số hữu hạn. Lần train này chưa dùng validation để chọn checkpoint tốt nhất.

### Đánh giá checkpoint cuối khi tắt khám phá

| Dữ liệu | Chính sách | SFC được nhận | Tỷ lệ chấp nhận (AR) | Chi phí / SFC được nhận |
|---|---|---:|---:|---:|
| Train | HRL-VGAE | 370 / 2.602 | 14,22% | 4.252,20 |
| Train | DefaultBaseline | 385 / 2.602 | 14,80% | 4.394,61 |
| 10 episode test | HRL-VGAE | 364 / 625 | 58,24% | 16.429,87 |
| 10 episode test | DefaultBaseline | 338 / 625 | 54,08% | 16.452,85 |

Trên tập train, HRL-VGAE nhận ít hơn baseline 15 SFC và có chi phí trung bình thấp hơn 3,24%. Trên tập test, HRL-VGAE nhận thêm 26 SFC, tăng **4,16 điểm phần trăm AR** và giảm 0,14% chi phí trung bình. Mức giảm chi phí trên test rất nhỏ. Cần thêm seed để đánh giá độ ổn định.

AR gộp bằng tổng số SFC được nhận chia tổng số yêu cầu. Chi phí trung bình bằng tổng chi phí triển khai chia tổng số SFC được nhận. Cách tính này tính đến việc mỗi episode có số yêu cầu khác nhau.

### Diễn biến trong quá trình train

| Epoch | SFC được nhận | AR | VGAE loss | HL loss | LL loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 371 | 14,26% | 5,194 | 0,242 | 0,224 |
| 5 | 370 | 14,22% | 2,978 | 0,467 | 0,117 |
| 10 | 365 | 14,03% | 2,254 | 0,486 | 0,111 |
| 15 | 378 | 14,53% | 2,184 | 0,523 | 0,098 |
| 16 | 356 | 13,68% | 2,160 | 0,522 | 0,100 |
| 18 | 378 | 14,53% | 2,139 | 0,544 | 0,102 |
| 20 | 362 | 13,91% | 2,143 | 0,486 | 0,102 |

- AR trung bình của 5 epoch đầu và cuối lần lượt là 14,15% và 14,10%. Chi phí gộp trên mỗi SFC được nhận giảm nhẹ từ 4.276,11 xuống 4.255,65.
- VGAE loss giảm khoảng 59% và LL loss giảm khoảng 55%. AR chưa cải thiện tương ứng. HL loss tăng từ 0,242 lên 0,486. Do mục tiêu Q thay đổi trong quá trình học, cần đánh giá HL bằng kết quả chính sách trên validation.
- Epoch 20 ghi nhận 362 SFC trong lúc học. Khi đánh giá lại checkpoint, model nhận 370 SFC. Hai lần chạy có mức khám phá và trọng số mục tiêu khác nhau. Đánh giá dùng epsilon bằng 0 và trọng số chấp nhận/chi phí khoảng 0,849/0,151.

Nguồn dữ liệu gồm [log huấn luyện](../runs/experiment_01/training_log.csv), [checkpoint](../runs/experiment_01/model.pt) và [kết quả so sánh từng episode](../runs/experiment_01/evaluation_comparison.json).

## 2. Các bước cải thiện theo thứ tự ưu tiên

### Kết quả thực hiện bước 1–3 · experiment_02

Đã tạo 35 episode Cogent Uniform Hard trên cùng V, E, F của train gốc. Mỗi episode có 50 mốc, số yêu cầu đến theo Poisson với kỳ vọng 2 mỗi mốc, băng thông từ 1 đến 10 và hệ số trễ từ 1 đến 1,2. Đây là cấu hình thử cho chuỗi dài. Không so sánh trực tiếp AR với mức tải ở mục 1.

| Tập | Seed | File | SFC | Số SFC lần lượt có 2, 3, 4, 5, 6, 7, 8 VNF | BW trung bình | d_max trung bình |
|---|---:|---:|---:|---|---:|---:|
| Train | 1201 | 20 | 1.931 | 259, 290, 254, 278, 300, 261, 289 | 5,43 | 27,71 |
| Validation | 1202 | 5 | 505 | 82, 62, 70, 70, 77, 67, 77 | 5,47 | 27,30 |
| Test | 1203 | 10 | 953 | 137, 147, 155, 140, 121, 136, 117 | 5,51 | 26,64 |

Không có request trùng toàn bộ trường trong 3.389 bản ghi. Ba SFC đầu của mỗi episode train đều triển khai được khi thử riêng trên mạng rảnh (60/60). Tập test chỉ được kiểm tra cấu trúc và phân phối. [Danh sách file, seed và SHA-256](../data/experiment_02/manifest.json)

**So sánh riêng thay đổi mask** trên cùng 505 SFC validation, dùng checkpoint experiment_01, seed 42, epsilon 0 và giữ nguyên trọng số mục tiêu. Mỗi node ứng viên ở VNF cuối phải có cả chặng tới đích khả thi. Chi phí tính trên mỗi SFC được nhận.

| Chính sách | Số nhận trước → sau | AR gộp trước → sau | Chi phí trước → sau |
|---|---:|---:|---:|
| HRL-VGAE | 237 → 238 | 46,93% → 47,13% | 21.104,60 → 20.179,24 |
| DefaultBaseline | 201 → 223 | 39,80% → 44,16% | 20.449,04 → 19.012,87 |

Chi tiết [trước](../runs/experiment_02/before.json) và [sau](../runs/experiment_02/after.json). Mức tăng của HRL-VGAE chỉ là một SFC ở lần so sánh này.

**Train thử riêng từ đầu** trên CPU, seed 42, 3 epoch gồm 1 warmup, tổng 60 lượt episode. Epoch 3 đạt AR validation trung bình theo episode 46,64%. Replay LL có 12.369/18.699 mẫu với trạng thái kế tiếp hợp lệ và done bằng 0. Cả 12 kiểm thử đều qua. [Checkpoint tốt nhất](../runs/experiment_02/best.pt) · [Checkpoint cuối](../runs/experiment_02/last.pt) · [Log](../runs/experiment_02/training_log.csv)

### Bước 1 — Tạo tập train có nhiều VNF trong mỗi chuỗi

| Đặc điểm | Train hiện tại | Test hiện tại |
|---|---:|---:|
| Số episode | 1 | 10 |
| Số request trung bình / episode | 2.602 | 62,5 |
| VNF trung bình / SFC | 1 | 5,01 |
| Băng thông yêu cầu trung bình | 10,24 | 0,56 |
| Ngân sách trễ trung bình d_max | 6,58 | 27,10 |

Hai tập cùng topology 104 node và 31 server. Tải, độ dài chuỗi và ngân sách trễ khác nhau đáng kể. Vì vậy, so sánh trực tiếp 14,22% trên train với 58,24% trên test không đo được tiến bộ học.

- [x] Dùng [bộ sinh episode](../data/generate_episodes.py) để tạo dữ liệu mới ở thư mục riêng. Đặt mục tiêu bao phủ độ dài 2–8 VNF và kiểm tra phân phối thực tế của trường `F_r`.
- [x] Thống kê số yêu cầu theo từng độ dài chuỗi, băng thông, số SFC mỗi mốc đến và ngân sách trễ. Kiểm tra một mẫu SFC có đường đi khả thi khi mạng rảnh.
- [x] Chạy thử và đếm số transition LL có bước kế tiếp. Với dữ liệu cũ, mỗi SFC thành công chỉ tạo một quyết định LL kết thúc ngay.

**Điều kiện đạt** — Có nhiều độ dài chuỗi, có SFC nhiều VNF được nhận và có transition LL với `done=0` trong replay buffer.

### Bước 2 — Tách train, validation và test

- [x] Đề xuất bắt đầu với 20 episode train, 5 validation và 10 test. Dùng seed sinh dữ liệu riêng, giữ cùng topology và cùng phân phối tải trong phép so sánh chính.
- [x] Kiểm tra trùng lặp theo nội dung yêu cầu. File [train mặc định](../data/train/episode_0000.json) trùng với [testcase Cogent gốc](../data/testcase/cogent_uniform_hard.json).
- [x] Dùng `--val-dir` và `--best-checkpoint` trong [train.py](../train.py). Chọn checkpoint theo AR validation cao nhất, nếu hòa thì chọn chi phí thấp hơn. Giữ tập test riêng đến khi chốt cấu hình.

**Điều kiện đạt** — Lưu danh sách file và seed từng tập, kiểm tra không có episode trùng. Có cả checkpoint cuối và checkpoint tốt nhất trên validation.

### Bước 3 — Kiểm tra đường tới đích trước khi chọn node cuối

Trong lượt chẩn đoán riêng trên tập train với epsilon bằng 0, 370 SFC thành công, 2.172 SFC không còn node hợp lệ cho VNF và 60 SFC thất bại ở chặng đến đích. Trong nhóm 60 này, **25 SFC có node khác cho phép hoàn thành** khi thử lại trên cùng trạng thái tài nguyên. Con số 25 mô tả cơ hội tại từng quyết định. AR toàn episode cần đo lại vì đổi lựa chọn sẽ thay đổi tài nguyên cho các SFC sau.

- [x] Ở VNF cuối, kiểm tra đường từ từng node ứng viên đến đích trước khi đưa node vào action mask. Tính cả deadline, thời gian xử lý và băng thông đã giữ trên các chặng trước.
- [x] Kiểm tra trường hợp node cuối trùng đích, dùng lại một cạnh hai lần và chỉ có duy nhất một node khả thi cho toàn chuỗi.
- [x] So sánh trước và sau trên cùng dữ liệu, seed và trọng số mục tiêu. Áp dụng cùng quy tắc khả thi cho baseline.

**Điều kiện đạt** — Trong ca kiểm thử có đường thay thế, mask loại node dẫn đến thất bại và giữ node hoàn thành được chuỗi. Việc thử ứng viên bảo toàn lịch tài nguyên. Xem [môi trường](../env/nfv_env.py) và [vòng chọn node](../train.py).

### Bước 4 — Ghi nguyên nhân từ chối theo từng request

Nhóm 2.172 SFC chiếm 83,47% tổng số yêu cầu. Dữ liệu hiện tại chưa phân biệt được tỷ trọng của từng nguyên nhân trong nhóm này.

- [x] Ghi ID, thời điểm, vị trí VNF thất bại, số node trước và sau từng bộ lọc. Tách CPU, RAM, HDD, băng thông, thiếu đường đi, quá hạn và xung đột khi kéo dài lịch.
- [x] Quy định một nguyên nhân chính cho mỗi SFC bị loại để tránh đếm trùng. Lưu thêm các ràng buộc cùng vi phạm nếu cần phân tích sâu.
- [x] Chạy lại với baseline và HRL-VGAE, lập bảng theo độ dài chuỗi và mức tải.

**Điều kiện đạt** — Tổng các nhóm nguyên nhân bằng số SFC bị từ chối. Tổng số được nhận và bị từ chối bằng số request đầu vào.

#### Kết quả bước 4 trên validation của experiment_02

Đánh giá [best.pt](../runs/experiment_02/best.pt) sau 3 epoch, seed 42, epsilon 0 và cùng 505 yêu cầu cho mỗi chính sách. Đây là AR gộp theo số yêu cầu. AR trung bình đều giữa 5 episode của HRL-VGAE là 46,64%.

| Chính sách | Nhận | AR gộp | Từ chối | Xung đột lịch | Thiếu băng thông | Quá hạn |
|---|---:|---:|---:|---:|---:|---:|
| HRL-VGAE | 233 | 46,14% | 272 | 206 | 57 | 9 |
| DefaultBaseline | 223 | 44,16% | 282 | 249 | 27 | 6 |

Xung đột lịch chiếm 75,74% số SFC bị từ chối của HRL-VGAE. Trong 206 trường hợp này, 202 phát sinh khi xét chặng VNF và 4 khi xét chặng đích. Nhóm này bao gồm cả tài nguyên node và cạnh đủ lúc bắt đầu nhưng thiếu trong khoảng giữ. Thiếu băng thông được ghi khi đường truyền đã thiếu ngay ở đầu chặng, kể cả nhu cầu cộng dồn do dùng lại cạnh. CPU, RAM, HDD và mất kết nối vật lý đều có 0 lần là nguyên nhân chính. Từng máy chủ vẫn có thể bị loại vì các điều kiện này.

| Số VNF | Yêu cầu | HRL-VGAE từ chối | Baseline từ chối | Số yêu cầu cùng slot | Yêu cầu | HRL-VGAE từ chối | Baseline từ chối |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 82 | 26 | 21 | 1 | 67 | 32 | 32 |
| 3 | 62 | 41 | 28 | 2 | 140 | 79 | 81 |
| 4 | 70 | 35 | 42 | 3 | 141 | 77 | 74 |
| 5 | 70 | 36 | 42 | 4 | 108 | 58 | 66 |
| 6 | 77 | 48 | 54 | 5 | 30 | 17 | 18 |
| 7 | 67 | 42 | 43 | 6 | 12 | 5 | 8 |
| 8 | 77 | 44 | 52 | 7 | 7 | 4 | 3 |

Hai nửa bảng là hai cách nhóm độc lập trên cùng 505 SFC. Tải ở đây tính bằng số yêu cầu đến trong khoảng [t, t+1) với t nguyên, trong từng episode. Các nhóm tải 6 và 7 có ít mẫu. Bước 5 sẽ thay đổi có kiểm soát tốc độ đến của từng thí nghiệm.

**Đọc log.** Mỗi lần train ghi hai CSV cạnh file `--csv`, cùng tên gốc. Khi đánh giá, tên gốc lấy theo file kết quả JSON.

- `*_requests.csv` ghi một dòng cho mỗi yêu cầu. Xác định SFC theo split, epoch, episode, file và sfc_id, thêm scan_weight khi quét Pareto. Vị trí VNF đếm từ 1. Khi mask rỗng, các cột servers, after_cpu, after_ram, after_hdd, after_stage, after_destination cho biết số ứng viên qua từng bước. Ô trống biểu thị bộ lọc không áp dụng hoặc không có lỗi mask.
- Khi mask rỗng, chọn nguyên nhân phổ biến nhất trong nhóm ứng viên đi xa nhất theo thứ tự lọc tài nguyên, chặng VNF, chặng đích. Nếu hòa, lấy mã nguyên nhân đứng trước theo thứ tự chữ cái. Mỗi ứng viên ghi nhận điều kiện đầu tiên chặn nó. `candidate_failures` tổng hợp các lý do của các ứng viên, còn `reason` chỉ tính một lần cho SFC.
- `*_rejections.csv` tổng hợp theo từng epoch và split. Dùng `group=all` để đọc tổng, `length` hoặc `arrivals_in_slot` để phân tích từng nhóm. Epoch 0 là lượt đánh giá độc lập.

Chi tiết của HRL-VGAE gồm [từng SFC](../runs/experiment_02/diagnostics/HRL-VGAE_requests.csv) và [tổng hợp](../runs/experiment_02/diagnostics/HRL-VGAE_rejections.csv). DefaultBaseline có [từng SFC](../runs/experiment_02/diagnostics/DefaultBaseline_requests.csv) và [tổng hợp](../runs/experiment_02/diagnostics/DefaultBaseline_rejections.csv).

### Bước 5 — Đánh giá theo tải và độ dài chuỗi

- [ ] Tạo ba mức tải thấp, vừa và cao. Khi thay đổi tốc độ đến, giữ cố định phân phối băng thông, độ dài chuỗi và cách sinh deadline.
- [ ] Đo AR, chi phí mỗi SFC thành công, số hop vật lý, mức sử dụng CPU và đường truyền, tỷ lệ từ chối theo nguyên nhân.
- [ ] Báo cáo riêng kết quả theo độ dài chuỗi để phát hiện chính sách ưu tiên quá nhiều SFC ngắn.

**Điều kiện đạt** — Mỗi mức tải có bảng so sánh hai chính sách trên cùng danh sách episode. Ghi rõ tải thực tế đã sinh được.

### Bước 6 — Kiểm tra độ ổn định qua nhiều seed

- [ ] Bắt đầu với 20 epoch, 2 epoch warmup và ba seed huấn luyện 42, 123, 456. Giữ nguyên các tập dữ liệu giữa các seed.
- [ ] Lưu thư mục kết quả riêng cho từng lần chạy. Báo cáo trung bình, độ lệch chuẩn và chênh lệch AR, chi phí so với baseline.
- [ ] Chỉ tăng lên 50 hoặc 100 epoch khi kết quả validation còn cho thấy xu hướng cải thiện. Theo dõi HL loss cùng AR và chi phí.

**Điều kiện đạt** — Có số liệu từng seed và kết quả tổng hợp, kèm trọng số mục tiêu dùng khi đánh giá.

### Bước 7 — Đo đóng góp của VGAE và từng agent

- [ ] So sánh HRL-VGAE học đồng thời, VGAE pretrain rồi đóng băng theo cấu hình mặc định và `HRL-noVGAE`.
- [ ] So sánh thêm `GreedyFIFO` và `GreedyLowLevel` để kiểm tra tác động của từng cấp quyết định.
- [ ] Giữ cố định tập dữ liệu, số lượt huấn luyện, seed và cách chọn checkpoint. Báo cáo riêng thời gian pretrain.

**Điều kiện đạt** — Có bảng so sánh AR, chi phí mỗi SFC được nhận và thời gian chạy cho từng phương pháp. Xem [pretrain_vgae.py](../pretrain_vgae.py) và [evaluate.py](../evaluate.py).

## 3. Phụ lục · Số SFC được nhận trên từng episode test

| Episode | Yêu cầu | HRL-VGAE | DefaultBaseline | Chênh lệch |
|---|---:|---:|---:|---:|
| 0000 | 56 | 38 | 34 | +4 |
| 0001 | 67 | 38 | 39 | −1 |
| 0002 | 64 | 37 | 34 | +3 |
| 0003 | 52 | 29 | 25 | +4 |
| 0004 | 65 | 37 | 34 | +3 |
| 0005 | 75 | 42 | 39 | +3 |
| 0006 | 60 | 33 | 25 | +8 |
| 0007 | 66 | 40 | 39 | +1 |
| 0008 | 69 | 41 | 40 | +1 |
| 0009 | 51 | 29 | 29 | 0 |
| **Tổng** | **625** | **364** | **338** | **+26** |

HRL-VGAE có AR cao hơn ở 8 episode, thấp hơn ở 1 và bằng nhau ở 1. Dữ liệu nằm trong [thư mục Cogent Uniform Hard](../data/cogent_uniform_hard).
