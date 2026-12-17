# Experiment 07 · Đánh giá zero-shot từ Cogent sang CONUS

**Chọn [epoch 40](../runs/experiment_05/last.pt) để khởi tạo fine-tuning.** HRL-VGAE epoch 40 đạt AR trung bình cao nhất trên validation CONUS. Giữ kết quả này làm mốc trước fine-tune.

## Kết quả validation

Cả 5 phương pháp chạy trên cùng 338 SFC thuộc 5 episode [CONUS](../data/experiment_06/manifest.json), CPU, seed 42, epsilon bằng 0. Mỗi checkpoint dùng chuẩn hóa và trọng số Pareto đã lưu. Đã đối chiếu SHA-256 của 5 file và kiểm tra đủ 338 kết quả riêng biệt theo cặp file và ID cho mỗi phương pháp. Không cập nhật model và chưa dùng tập test.

| Phương pháp | Nhận / 338 | AR trung bình | AR gộp | Chi phí / SFC nhận |
|---|---:|---:|---:|---:|
| HRL-VGAE epoch 40 | 284 | **84,61%** | 84,02% | 15.563,70 |
| GreedyFIFO epoch 29 | 279 | 82,86% | 82,54% | 15.907,29 |
| HRL-VGAE epoch 29 | 278 | 82,82% | 82,25% | 15.552,84 |
| GreedyFIFO epoch 40 | 276 | 82,23% | 81,66% | 15.474,39 |
| DefaultBaseline | 217 | 64,77% | 64,20% | **15.160,63** |

AR trung bình cho mỗi episode trọng số bằng nhau và là tiêu chí chọn checkpoint. AR gộp chia tổng SFC nhận cho 338. Chi phí đơn vị chia tổng chi phí triển khai cho số SFC nhận. Tập SFC được nhận khác nhau giữa các phương pháp.

## Đánh giá lựa chọn

- So với HRL epoch 29, epoch 40 nhận thêm 6 SFC và tăng AR trung bình 1,79 điểm phần trăm. Chi phí/SFC tăng khoảng 0,07%. Chênh lệch số SFC nhận từng episode là +1, 0, +6, −3 và +2. Riêng episode 0002 đóng góp toàn bộ mức tăng ròng. Kết quả mới có một seed và 5 episode nên cần kiểm chứng trên test sau khi chốt cấu hình.
- So với DefaultBaseline, epoch 40 nhận thêm 67 SFC và thắng cả 5 episode, với chi phí/SFC cao hơn 2,66%. Trong 54 lượt từ chối của epoch 40 có 42 xung đột lịch, 11 quá deadline và 1 thiếu băng thông.
- GreedyFIFO giữ LL đã học và thay cách chọn SFC bằng FIFO. Ở epoch 40, HRL nhận thêm 8 SFC so với FIFO cùng checkpoint. Ở epoch 29, HRL nhận ít hơn 1 SFC. Lợi ích của HL thay đổi theo checkpoint.
- Epoch 29 và 40 có trọng số ưu tiên chấp nhận khác nhau (0,8759 và 0,6399). Phép so sánh đánh giá từng chính sách đã lưu, chưa tách riêng tác động của số epoch và trọng số Pareto.

## Experiment 08

Khởi tạo VGAE, HL và LL từ epoch 40, đồng bộ target network, tạo mới optimizer, replay buffer và mốc best CONUS. Không dùng nguyên chế độ resume của Cogent. Theo dõi AR trung bình và chi phí trên cùng validation. Giữ epoch 40 nguyên gốc làm đối chứng zero-shot. Chỉ dùng test sau khi chốt cấu hình.

### Khởi tạo và tiếp tục fine-tune

[train.py](../train.py) đã hỗ trợ `--finetune-from`. Chế độ này giữ chuẩn hóa đầu vào và trọng số Pareto ban đầu của checkpoint nguồn. Trong quá trình train, quy tắc lấy mẫu và điều chỉnh Pareto vẫn hoạt động. Cả ba mạng đều được phép cập nhật với learning rate trong [config.py](../config.py). Mặc định fine-tune không warmup và bắt đầu với epsilon 0,05. Nếu đặt `--warmup-epochs` lớn hơn 0, agent sẽ khám phá với epsilon 1 trong các epoch warmup.

Lệnh PowerShell dự kiến cho lần đầu, chạy từ thư mục gốc khi bắt đầu Experiment 08

```powershell
.\.venv\Scripts\python.exe -u train.py `
    --finetune-from runs/experiment_05/last.pt `
    --train-dir data/experiment_06/train `
    --val-dir data/experiment_06/val `
    --checkpoint runs/experiment_08/last.pt `
    --best-checkpoint runs/experiment_08/best.pt `
    --csv runs/experiment_08/training_log.csv `
    --log-dir runs/experiment_08/tensorboard `
    --epochs 10 --warmup-epochs 0 --seed 42 --device cpu --save-replay-buffer
```

Khi đã có `runs/experiment_08/last.pt` và cần chạy tiếp, thay duy nhất `--finetune-from runs/experiment_05/last.pt` bằng `--resume-train`. Giữ đường dẫn checkpoint đích và đặt `--epochs` bằng tổng số epoch mong muốn. Chạy lại lệnh khởi tạo sẽ bắt đầu lại từ epoch 1.

[Tổng hợp](../runs/experiment_07/summary.csv) · [Theo episode](../runs/experiment_07/by_episode.csv) · [Theo độ dài SFC](../runs/experiment_07/by_length.csv) · [Log chi tiết](../runs/experiment_07/)
