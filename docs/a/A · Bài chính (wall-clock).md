# Hướng A — Continual optimization dưới ngân sách wall-clock (bài chính, ICCV 2027)

## A.0 Hiện trạng (11/2026)

Mọi số dưới đây là PSNR của **final map trên frame không bao giờ được map** (held-out mỗi frame thứ 5, theo lưới đánh giá của MonoGS), GT pose, trừ khi ghi khác. Dev = 4 cảnh (tum\_fr1\_desk, tum\_fr3\_structure\_texture\_near, replica\_room1, replica\_office2); chỉ tune trên dev. Test = 11 cảnh đóng băng; fresh = 5 cửa sổ TUM mới.

| Thiết lập | Kết quả so với hệ gốc | Thời gian/frame | Nguồn |
| --- | --- | --- | --- |
| 320×240, K=3 + joint replay batched 3 view (`k3_jr3b`) | test +4.05 dB (11/11), fresh +3.02 dB (5/5) | ~51 ms vs 46 ms | `results/controllers/retention_test`, `retention_dev3` |
| 640×480, cùng thời gian (`k2_jr2b`) | test +5.95 dB (11/11, tệ nhất +0.95), fresh +2.89 dB (5/5, tệ nhất +0.72) | 67 vs 72 ms; 66 vs 73 ms | `results/controllers/retention_640/` |
| 640×480, K=3 uniform (không replay) | fresh +0.64 dB (3/5) | — | `results/controllers/retention_640/fresh` |
| Tracker MonoGS + mapper của ta (6 chuỗi TUM, 3 seed) | 21.32 vs 19.63 dB (+1.7, median +1.5; tệ hơn trên fr2\_desk −0.7) | 682 vs 925 ms (1.4×), ATE 1.29 vs 1.16 cm | `run_monogs_hybrid.py` |
| Cost model (paper, lõi cũ) | 16 ms + 5.2 ms/bước (`\engCostIntercept`, `\engCostSlope`) | sau tối ưu lõi: ~13 ms + ~5 ms/bước | macro paper / profiling |
| Bỏ cả 3 thay đổi optimizer, K=10 | −6.98 dB (`\engAblNooptDeltaAbs`); ở cùng thời gian ≈ −4 dB | — | Tab. engine ablation |
| **Steps regime v2** (Adam (0.5, 0.999), lr ×3; mặc định từ 12/11/2026), 640×480, 2 seed | `k2_jr2b`: test +6.31 dB (11/11, tệ nhất +1.25), fresh +2.81 (5/5); so với v1: +0.36 / −0.08 | 62 / 60 ms vs hệ gốc 72 / 73 ms | `results/controllers/retention_640_v2/` |
| Tracker MonoGS + mapper của ta, **v2**, `k3_jr3b` (6 chuỗi TUM, 3 seed) | 21.25 vs 19.63 dB (+1.6, median +1.2; tốt hơn >0.5 dB ở 4/6, kém >0.5 dB ở 1/6); v1 là 21.32 | 686 vs 925 ms, ATE 1.25 vs 1.16 cm | `results/baselines/monogs_hybrid_v2`, `experiments/launch/run_monogs_hybrid_v2.sh` |
| **`auto`, t\_rel = 1** (v2, (K, V) chọn từ cost model + bảng dev; K tự điều chỉnh) | test 25.87 dB, **+6.99** so với hệ gốc (11/11, tệ nhất +1.21), +0.68 so với `k2_jr2b` (10/11); fresh **+3.36** (5/5, tệ nhất +1.48), +0.55 so với `k2_jr2b` (5/5) | thời gian lệch mục tiêu +0.9% (test) / +1.5% (fresh), tối đa 3.7% | như trên, `experiments/launch/run_v2_auto.sh` |
| `calibrate_gpu.py`, RTX 4050, 640×480 (12/11/2026) | τ = 27.9 + 8.8·K + 8.9·(K−1)·V ms, R² 0.997, sai số LOO trung bình 3.1%, tối đa 8.5% | ref (hệ gốc) 71.6 ms; ở t\_rel = 1 bộ chọn tự động ra (K, V) = (2, 2) — trùng `k2_jr2b` chọn tay | `results/gpu_profiles/` |
| `calibrate_gpu.py`, 320×240 | τ = 14.5 + 5.2·K + 2.3·(K−1)·V ms, R² 0.960, LOO tối đa 11.4% | ref 42.6 ms | như trên |
| Điều kiện `auto` (smoke test: replica\_room1, 100 frame, 320×240, 1 seed) | t\_rel 0.75 / 1.0 / 1.5 → 27.9 / 28.1 / 29.2 dB, hệ gốc 24.3 dB | đo 31.0 / 43.1 / 65.2 ms so với mục tiêu 31.2 / 43.2 / 64.9 ms (sai < 1%) | chưa lưu vào results (chỉ thử) |

**Kết quả âm đã có (không thử lại):** early stopping theo hội tụ; phân bổ bước theo lỗi; torch.compile; retune densification/loss; consolidation kiểu importance; chọn replay theo pose gần nhất (22.8/23.5 vs 25.1 dB), xa nhất (16 frame: 25.43, 8 frame: 24.72), coreset theo pose (25.45) — không thắng reservoir uniform (25.44). Batched joint (320×240, dev): 3 view 26.28 dB @ 54 ms, 4 view 26.29 dB @ 60 ms, 6 view 27.0 dB @ 72 ms — từ 3 lên 4 view không lợi, nhưng 6 view lại thêm +0.7 dB (đổi lấy thời gian).

**Macro hybrid:** `\engHybKThreeJrPsnr` = 20.78 là bản replay tuần tự (abstract đang dùng số này); bản batched có macro riêng `\engHybKThreeJrThreeBPsnr` = 21.32 (dùng ở phần thân). Khi viết lại bài (P6), abstract nên chuyển sang macro `...ThreeB`. Mọi con số trong các tab này phải lấy từ file macro và ghi kèm (K, độ phân giải, tập cảnh, GPU).

### Phần cứng và nguyên tắc hai giai đoạn

Hiện chỉ có **RTX 4050 laptop 6 GB**. Sau này sẽ **thuê GPU lớn trong thời gian ngắn** để kiểm tra và chạy số cuối — không phát triển hay tune trên GPU thuê.

- **Giai đoạn 1 — phát triển (laptop):** mọi thiết kế, debug, tune (chỉ trên 4 cảnh dev) và tích hợp đều làm trên laptop, với chuỗi và độ phân giải vừa 6 GB.
- **Giai đoạn 2 — kiểm tra và chạy cuối (GPU thuê):** code đã đóng băng; chỉ chạy hiệu chuẩn tự động + hàng đợi thí nghiệm. Trên GPU thuê chỉ được sửa lỗi crash/môi trường, không đổi hằng số.

**Hệ quả cho phương pháp — phải không phụ thuộc GPU:**

1. **Latency mục tiêu tương đối:** T = r × (latency của hệ gốc đo trên *cùng* GPU), r ∈ {0.5, 1, 1.5}. Bài báo cáo theo r, không theo ms tuyệt đối. Controller hiện tại (`src/control/time_budget.py`) đã bám thời gian đo thật, nhưng `T_ms` đang là số tuyệt đối — cần đổi.
2. **Không mang cấu hình cố định của laptop:** `k2_jr2b`, `k3_jr3b` là điểm "cùng thời gian" *trên laptop ở 640×480*. Trên GPU khác, (K, V) do controller chọn từ cost model của GPU đó (P2, P4).
3. **Hiệu chuẩn tự động** `calibrate_gpu.py` (5–10 phút trên GPU mới): đo τ(K, V, R) trên một snapshot map cố định, fit cost model, đo VRAM khả dụng → ghi `gpu_profile.json`. Đây là bước duy nhất chạy riêng cho từng GPU.
4. **Giới hạn bộ nhớ tự động:** số Gaussian tối đa, kích thước và độ phân giải reservoir tính từ VRAM khả dụng trong `gpu_profile.json`, không gõ cứng cho 6 GB.
5. **Kiểm tra tính tổng quát ngay trên laptop:** giả lập "GPU khác" bằng giới hạn VRAM (`torch.cuda.set_per_process_memory_fraction`) và đổi tốc độ (độ phân giải, hoặc khóa xung bằng `nvidia-smi -lgc` nếu có quyền). Controller phải bám latency và chất lượng phải thay đổi hợp lý ở mọi cấu hình giả lập.
6. **Kết quả cuối báo cáo thời gian trên cả hai GPU** (laptop và GPU thuê): cùng một phương pháp, không tune lại — biến hạn chế phần cứng thành bằng chứng về tính tổng quát. VRAM đỉnh là một metric chính.

## A.0b Cập nhật 13–14/11/2026 (chuỗi dài, mapper v3c, so với MonoGS)

**Lỗi nền đã sửa — ảnh hưởng mọi kết quả trên chuỗi dài.** Luật prune "đóng góp bằng 0 quá 50 frame" đếm mọi Gaussian *không nhìn thấy trong frame hiện tại*, nên vùng nào bị rời quá 50 frame là bị xóa; cộng trần 150k Gaussian, Replica 2000 frame chỉ còn 6–8 dB final map (cả hệ gốc lẫn của ta). Sửa: `densification.prune_mode=in_view` (chỉ đếm Gaussian trong frustum, trước bề mặt quan sát, mà không đóng góp) + trần lớn hơn. Cửa sổ ≤ 150 frame dùng trước đây hầu như không bị ảnh hưởng; mặc định cũ giữ nguyên để tái lập.

**Mapper v3c** (chuỗi dài, mọi tùy chọn có cờ, mặc định cũ không đổi):

| Thành phần | Cờ | Tác dụng đo được |
| --- | --- | --- |
| Optimizer v2: Adam (0.5, 0.999), lr ×3 | mặc định từ 12/11 (`A3DGS_STEPS_REGIME=v1` để tái lập cũ) | xem tab C, C.1c |
| Sửa prune + trần 2M | `densification.prune_mode=in_view`, `gaussian.max_gaussians` | cứu chuỗi dài |
| Chỉ tối ưu Gaussian trong frustum của các camera trong bước | `training.visible_subset` | +2.4 dB ở cùng thời gian (Replica room1 600 frame) |
| Replay cả khi K=1 | `replay.first_step_joint` | cần khi map lớn |
| Controller thêm núm V và dừng tăng trưởng map | `--adapt_views --adapt_growth` | bám thời gian +1–3% trên chuỗi dài |
| Tăng tốc (tương đương toán học) | `rendering.frustum_cull`, `rendering.native_quats`, `training.adam_masked`, cov2D không `bmm` | nhanh hơn ~13–17%, VRAM −8% |

**Kết quả chuỗi dài (pose GT, cùng thời gian với hệ gốc đã sửa prune):** 4 chuỗi dev +2.6 đến +10.7 dB; kiểm tra một lần trên 9 chuỗi không phải dev: 9/9 thắng, trung bình +7.1 dB (Replica +7.6…+11.1; TUM fr1_xyz +1.6, fr2_xyz +1.9, fr1_room bản cục bộ 250 frame +4.8). `results/controllers/long_seq_v2/`, `long_val_v3c/`.

**So với MonoGS (chỉ room0/room1, 600×340, 2000 frame, cùng input `datasets/Replica_nice_half`):**

| | room0 | room1 |
| --- | --- | --- |
| MonoGS gốc (tự track) | 30.8 dB, ATE 0.32 cm, 2.49 s/frame | — |
| MonoGS, pose GT | 30.4 dB, 1.77 s/frame | — |
| v3c, pose GT | 32.2 dB, 0.15 s/frame | 32.3–32.5 dB |
| Tracker MonoGS + mapper v3c (không BA) | 28.2 dB, ATE 2.18 cm | 28.0 dB, ATE 3.32 cm |
| **MonoGS đầy đủ + v3c cắm vào làm map hiển thị** | v3c 28.5 dB (28.56 theo metric MonoGS, 291 frame) vs map MonoGS 31.0 dB (`before_opt`; `after_opt` 36.9, chưa giải thích được vì room1 không đổi), ATE 0.30 cm, v3c thêm ~68 ms/frame được map (~2% tổng thời gian), 673k Gaussian, VRAM đỉnh plug-in 2.2 GB; 1 seed, 15/11/2026 (`results/baselines/monogs_plugin/room0.json`, `experiments/launch/run_monogs_plugin.sh`) | v3c 31.9 dB vs map MonoGS 33.4 dB (mỗi bên tự đo), MonoGS ATE 0.41 cm, v3c thêm ~55 ms/frame |

- **Kết quả MonoGS đầy đủ + v3c (15/11):** với pose do MonoGS ước lượng, map v3c **thua** map riêng của MonoGS ở cả hai cảnh (room0 −2.5 dB, room1 −1.5 dB); BA cửa sổ chỉ cải thiện v3c 28.2 → 28.5 dB trên room0, trong khi pose GT cho 32.2. Ưu thế của v3c hiện chỉ có khi pose đúng; claim "cắm vào MonoGS" ở cùng chất lượng pose chưa đạt, cần hướng khác (nhanh hơn/nhẹ hơn ở cùng chất lượng). MonoGS `eval_rendering` đo mọi frame thứ 5 không phải keyframe, `before_opt` là map online, `after_opt` là sau color refinement offline.
- **Hướng "cùng chất lượng, nhanh hơn" trên MonoGS: âm (16/11).** room0, 1000 frame đầu (`datasets/Replica_nice_half/room0_f1000`), 1 seed, giảm số vòng mapping mỗi keyframe của MonoGS (`MONOGS_MAP_ITERS`); `experiments/launch/run_monogs_speed_sweep.sh`, `results/baselines/monogs_plugin_room0_f1000_it{150,30,10}/`:

  | Vòng mapping | Tổng thời gian | Map MonoGS (`before_opt`) | Map v3c cắm vào | ATE |
  | --- | --- | --- | --- | --- |
  | 150 (mặc định) | 2456 s | 35.32 dB | 33.43 dB | 0.42 cm |
  | 30 | 1009 s | 35.46 dB | 30.39 dB | 1.00 cm |
  | 10 | 831 s | 33.10 dB | 31.42 dB | 1.59 cm |

  MonoGS tự giảm xuống 30 vòng đã nhanh hơn 2.4× mà không mất chất lượng, nên baseline "gốc + tune iteration" thắng map v3c ở mọi mức thời gian (35.5 vs 30.4 dB ở ~1000 s). Giảm vòng làm BA kém đi, ATE tăng 2–4×, kéo map v3c xuống; v3c thêm ~55 s/run. Số v3c không đơn điệu (30 vòng < 10 vòng) nên có nhiễu 1 seed. `after_opt` trong sweep bị bỏ vì color refinement chỉ chạy 10 vòng. Chuỗi 2000 frame không chạy được ở 10/30 vòng (OOM ở frame ~1500 trên 6 GB: backend MonoGS ~3.5 GB + plug-in ~2.2 GB; log ở `results/baselines/oom_logs_2000f/`). **Kết luận:** trên host MonoGS v3c chỉ có lợi khi pose đúng (pose GT); claim "cắm vào host" cần host mà mapper là phần chậm (SplaTAM, ~6 s/frame), chưa thử.
- **Sự cố VRAM/treo khi chạy (đã sửa):** `finalize` lỗi CPU/GPU làm mất kết quả sau 80 phút; map của ta chưa được giải phóng trước eval của MonoGS; tiến trình MonoGS mồ côi giữ VRAM. Chạy bằng `experiments/launch/run_monogs_plugin.sh` (process group, watchdog 25 phút, từ chối chạy khi còn `slam.py` cũ, log VRAM mỗi phút). MonoGS phải chạy trong conda env `monogs` (env `ai` thiếu `diff_gaussian_rasterization`). Toàn GPU lên 5.2/6.1 GB cuối run, nên sát giới hạn.
- Map v3c rất dễ track: dựng bằng pose GT thì tracker MonoGS đạt ATE 0.17 cm. Trôi trong hybrid là do sai số tự khuếch đại; chỉnh pose phía mapper (Adam, BA cửa sổ chỉ pose, bước theo RMS) đều **âm** — không thử lại.
- **Định vị phải sửa:** backend MonoGS mỗi vòng mapping đã lấy thêm 2 keyframe ngẫu nhiên đều từ toàn lịch sử ngoài cửa sổ 8 keyframe — tức "replay đều" **không mới** so với MonoGS. Khác biệt thật: controller theo wall-clock có hiệu chuẩn GPU, render nhiều view một lần, cập nhật theo tầm nhìn, sửa prune, tốc độ.
- Tích hợp: `experiments/run/monogs_plugin.py` + patch frontend MonoGS (`MONOGS_A3DGS=1`, pose keyframe sau BA được đẩy vào reservoir qua `sync_backend`). MonoGS với pose GT: `MONOGS_GT_POSES=1`.

## A.1 Mục tiêu và claim cuối cùng

**Claim muốn viết được trong abstract (nếu mọi thứ thành công):** *"Cắm vào MonoGS và SplaTAM (và Gaussian-SLAM nếu kịp), backend của chúng tôi tăng PSNR của final map trên các frame không bao giờ được map thêm X dB ở cùng latency (hoặc nhanh Y× ở cùng chất lượng) trên Replica, TUM và ScanNet, không tune lại theo dataset hay GPU."* Mọi việc trong tab này đều phục vụ câu này. ScanNet++ và host thứ ba chỉ vào claim khi đã có kết quả.

**Ba câu hỏi khoa học bài phải trả lời:**

1. **Chi phí nằm ở đâu?** Với rasterizer hiện đại, frame time phụ thuộc số bước K, số Gaussian N, độ phân giải R và số view V như thế nào — và khi nào chọn tập con Gaussian còn đáng?
2. **Tại sao thêm bước lại không hiệu quả với Adam mặc định?** Cơ chế staleness của moment bậc hai trong dữ liệu luồng, và quy tắc nào sửa nó mà không phải tune?
3. **Ngân sách nên chia thế nào giữa frame hiện tại và quá khứ?** Để tối đa chất lượng *final map* trên view chưa thấy, không phải trên frame vừa map, cũng không phải trên frame kế tiếp (next-frame held-out cho số cao hơn thực tế).

**Cấu trúc bài 8 trang đề xuất:**

| Mục | Nội dung | Độ dài |
| --- | --- | --- |
| 1. Introduction | Bài toán chất lượng–latency; teaser Pareto; 3 đóng góp | 1 trang |
| 2. Related work | GS-SLAM; compute-aware mapping (CaRtGS, EliGSiR, GaussLite); tăng tốc 3DGS (DashGaussian, 3DGS-LM); keyframe replay trong neural SLAM (iMAP, NICE-SLAM); continual learning + Adam non-stationary | 0.75 trang |
| 3. Problem setup | Ngân sách T = r × latency hệ gốc trên cùng GPU; mục tiêu = final map trên view held-out; giao thức đo | 0.5 trang |
| 4. Where the time goes | Cost model τ(K, N, R, V), gsplat trên laptop + GPU thuê (P2); hiệu chuẩn tự động; chi tiết ở phụ lục | 0.5 trang |
| 5. Method | Optimizer streaming (P3, lý thuyết ở tab C) + phân bổ current/replay (P4) + time controller | 1.75 trang |
| 6. Experiments | 3 dataset × 2 hệ host (+1 nếu kịp) + baseline; ablation; phân tích quên | 3 trang |
| 7. Limitations + Conclusion |  | 0.5 trang |

**Những gì từ bản thảo hiện tại được giữ:** phân tích wall-clock, ba tối ưu lõi (SSIM tách, covariance elementwise, dense path — vào phụ lục), joint replay + batched views, bộ điều khiển time-target, kết quả quên. **Bị bỏ khỏi main:** so sánh với "original budgeted system", VGG, coverage throttling, learned utility, hole-rate router. Kết quả compute dilution vào phụ lục (tab E).

**Định vị so với replay đã có:** iMAP và NICE-SLAM đã tối ưu cùng keyframe cũ; MonoGS dùng window keyframe theo covisibility. Điểm khác cần nói rõ: (i) replay **uniform trên toàn lịch sử** thắng window theo covisibility (đã đo, xem A.0), (ii) replay được tính trong **ngân sách wall-clock** cùng với số bước và optimizer, (iii) batched multi-view làm view thêm gần như miễn phí (~3 ms/view).

### Phân loại bắt buộc / nếu kịp

| Bắt buộc cho ICCV | Nếu còn thời gian |
| --- | --- |
| Replica (NICE-SLAM), TUM, ScanNet | ScanNet++ |
| Host: MonoGS, SplaTAM | Gaussian-SLAM hoặc LoopSplat |
| Cost model: gsplat, RTX 4050 (phát triển) + GPU thuê (kiểm tra); `calibrate_gpu.py` | Rasterizer Inria/Taming, GPU thứ ba, Jetson Orin |
| Baseline: RTG-SLAM, GS-ICP SLAM | CaRtGS, EliGSiR |
| Metric: PSNR, SSIM, LPIPS, depth L1, ATE, ms/frame, VRAM đỉnh | Retention theo thời gian (dùng chung với B) |

## A.2 Vấn đề P1–P3

### P1. Giao thức và dữ liệu chuẩn cộng đồng

**Vấn đề:** kết quả hiện có trên chuỗi con 99–150 frame (320×240, và 640×480 cho Replica/TUM cục bộ) không so được với bất kỳ bài nào đã công bố; bản Replica cục bộ bị lấy mẫu thưa đến mức tracker không chạy được (13–19 cm, 7–11°/frame). Reviewer sẽ dừng đọc ở bảng đầu tiên.

**Cách làm:**

1. Tải Replica bản NICE-SLAM (8 cảnh room0–2, office0–4, 2000 frame, 1200×680, `traj.txt` đầy đủ) — đây là bản mọi hệ GS-SLAM dùng. `datasets/replica_dataset.py` đã mặc định depth scale 6553.5; kiểm tra lại intrinsics và cách đọc `traj.txt`.
2. TUM: fr1\_desk, fr2\_xyz, fr3\_long\_office\_household đầy đủ (bộ ba chuẩn của SplaTAM/MonoGS) + fr1\_rpy, fr3\_sitting\_static đã dùng.
3. ScanNet: scene0000, 0059, 0106, 0169, 0181, 0207 (bộ 6 cảnh chuẩn của SplaTAM). **Chưa từng dùng → đây là test set sạch.** Không mở kết quả cho đến khi đóng băng hằng số.
4. ScanNet++ (nếu kịp): theo giao thức của Gaussian-SLAM/LoopSplat (5 cảnh, ảnh DSLR đã undistort, view test riêng nằm ngoài quỹ đạo). Đăng ký quyền truy cập ngay tuần 1 dù chưa chắc dùng.
5. **Chia held-out:** mỗi frame thứ 5 (index % 5 == 0, theo lưới đánh giá của MonoGS và mọi kết quả hiện có) không bao giờ được map, dùng chung cho mọi hệ. Ghi hash danh sách frame vào manifest. **Đã chốt chế độ (a)** trong `configs/protocol_v3.yaml`; hai chế độ để tham khảo:
   - (a) frame held-out vẫn đi qua tracker nhưng không vào mapping/keyframe — giữ nguyên chuyển động giữa frame, cần patch mỗi host;
   - (b) bỏ hẳn frame held-out khỏi luồng — patch đơn giản hơn nhưng chuyển động giữa frame tăng ~25%, ảnh hưởng tracker.

   Chọn (a) (code hiện có: `run_monogs_hybrid.py --holdout_every 5` đã track nhưng không map frame held-out); với GT pose hai chế độ tương đương. Ghi rõ trong bài.
6. Viết một evaluator duy nhất (tái dùng `src/evaluation/`) nhận map đầu ra của *bất kỳ* hệ nào (file PLY Gaussian + pose) rồi tự render — tránh việc mỗi hệ tính metric một kiểu (SSIM window, alpha, mask depth). Metric: PSNR, SSIM, LPIPS (cùng backbone), depth L1, ATE.
7. **Kiểm tra evaluator:** các hệ dùng biểu diễn khác nhau (SplaTAM isotropic không có SH, MonoGS có SH, Gaussian-SLAM chia submap, một số hệ có exposure compensation). Với mỗi hệ, so render của evaluator chung với render gốc của hệ trên cùng map và pose: sai ≤ 0.1 dB, nếu không thì viết adapter riêng (ví dụ ghép submap, áp exposure).
8. **Thống kê:** báo cáo trung bình theo cảnh, số cảnh thắng/thua, và CI bootstrap theo cảnh (hoặc paired Wilcoxon) cho mọi so sánh chính; ≥ 3 seed cho hệ có thành phần ngẫu nhiên.
9. **Dữ liệu cho từng giai đoạn:**
   - *Laptop (phát triển):* TUM 640×480 (độ phân giải gốc), Replica 600×340 hoặc chuỗi con, 4 cảnh dev. Không cố chạy Replica đầy đủ 1200×680 × 2000 frame trên laptop.
   - *GPU thuê (chạy cuối):* Replica 1200×680 đầy đủ, TUM đầy đủ, ScanNet 6 cảnh. Evaluator render từng frame một để chạy được trên cả hai máy.
10. **Môi trường tái lập được:** mỗi hệ một Dockerfile hoặc conda env khóa phiên bản + script cài đặt một lệnh. Patch cục bộ của MonoGS (`~/Documents/external/MonoGS`) phải đưa vào repo dưới dạng file `.patch`.

**Đầu ra:** `configs/protocol_v3.yaml`, script tải + kiểm tra checksum, evaluator dùng chung + bước kiểm tra render, môi trường tái lập được, bảng số "tái hiện" của MonoGS/SplaTAM trên giao thức chuẩn.

**Tiêu chí đạt:**

- *Trên laptop:* MonoGS trên TUM 640×480 khớp ±1 dB với số công bố, bằng evaluator chung.
- *Trên GPU thuê (đợt kiểm tra):* MonoGS và SplaTAM trên Replica 1200×680 khớp ±1 dB với số công bố.

Nếu lệch hơn, evaluator hoặc cấu hình sai — sửa (trên laptop) trước khi làm gì khác.

### P2. Mô hình chi phí tổng quát

**Vấn đề:** kết luận "16 ms + 5.2 ms/bước, gần như không phụ thuộc số Gaussian" (sau tối ưu lõi: ~13 ms + ~5 ms/bước) mới đo trên một GPU laptop, một rasterizer, map dưới 150k Gaussian. Reviewer sẽ hỏi: với map 1–2 triệu Gaussian (Replica 2000 frame) thì sao?

**Cách làm:**

1. Bọ thêm CUDA event cho từng giai đoạn: render forward, loss (L1+SSIM+depth), backward, optimizer step, densify, prune, eval. Đã có `src/evaluation/gpu_telemetry.py` — mở rộng, không viết lại.
2. Sweep có kiểm soát trên **snapshot map thật** lấy ở nhiều thời điểm của chuỗi dài, không nhân bản Gaussian (nhân bản làm sai độ chồng lấp và số Gaussian/tile nên thời gian đo không thật). K ∈ {1, 2, 4, 8, 16}; R ∈ {0.25, 0.5, 1.0} × độ phân giải gốc; V ∈ {1, 2, 3, 4}. Ghi cả N tổng và **N visible** sau culling. Trên laptop, N lên đến mức 6 GB chứa được; ở GPU thuê, chạy lại cùng script trên snapshot Replica 2000 frame đầy đủ (map hàng triệu Gaussian).
3. **Đóng gói thành `calibrate_gpu.py`:** phiên bản rút gọn của sweep (một snapshot cố định, lưới K × V × R nhỏ, 5–10 phút) + đo VRAM khả dụng → `gpu_profile.json`. Controller ở P4 đọc file này. Viết và kiểm tra hoàn toàn trên laptop.
4. Bắt buộc: gsplat (packed và unpacked) trên RTX 4050 và trên GPU thuê. Nếu kịp: diff-gaussian-rasterization gốc của Inria, Taming 3DGS, Jetson Orin.
5. Fit τ = a + K·(b₀ + b₁N\_vis + b₂RV + b₃N\_vis·RV) + c·N (densify/prune mỗi frame) bằng hồi quy tuyến tính; báo cáo R² và sai số dự đoán trên điểm không dùng để fit.
6. Vẽ "bản đồ chế độ": vùng (N\_vis, R) nơi bước cố định chiếm ưu thế so với vùng nơi số Gaussian chiếm ưu thế. Nếu ở N lớn b₁N trội lên, đó không phải thất bại: nó cho phép claim tinh tế hơn — *chỉ chọn Gaussian theo tầm nhìn (frustum/visibility), không chọn theo điểm số* (và mở lại câu hỏi của tab E).

**Đầu ra:** Hình 2 của bài (τ theo K cho 2 GPU) + công thức; bản đồ chế độ và rasterizer khác trong phụ lục.

**Tiêu chí đạt:** mô hình dự đoán frame time sai ≤ 10% trên điểm kiểm tra, trên cả laptop và GPU thuê; `calibrate_gpu.py` fit trên GPU mới cũng đạt ≤ 10%; kết luận "bước chiếm ưu thế" đúng ở kích thước map của Replica đầy đủ sau visibility culling (kiểm tra trên GPU thuê).

### P3. Optimizer cho dữ liệu luồng

**Vấn đề:** (β₁, β₂) = (0.5, 0.8), lr ×6 (scale ×12), decay 1.4→0.6 được tìm bằng coordinate search trên 4 cảnh dev. Reviewer sẽ gọi đây là hyperparameter tuning. Cần biến nó thành một *quy tắc có lý do* và chứng minh nó chuyển giao không cần tune (chi tiết lý thuyết ở tab C).

**Cách làm:**

1. **Đo hiện tượng trước khi sửa.** Log theo frame, cho từng nhóm Gaussian (mới sinh / trưởng thành / vừa được nhìn lại sau lâu): trung vị |g|²/v̂ và độ lớn bước cập nhật thực tế. Dự đoán: với β₂ = 0.999, |g|²/v̂ ≪ 1 sau vài chục frame → bước thực bị thu nhỏ. Đây là hình minh họa cơ chế cho bài.
2. **Tham số hóa theo đơn vị frame.** Thay β₂ bằng "horizon" h (số frame nhớ): β₂ = 1 − 1/(h·K). Cài đặt cho `src/core/selective_optimizer.py` (cả dense path, vì đây là mặc định hiện tại). Tương tự cho β₁. Lưu ý: β₂ = 0.8 với K = 3 tương ứng h ≈ 1.7 frame.
3. **Các ứng viên so sánh:** Adam mặc định; short-memory hiện tại; horizon-h; Adam-Rel (reset timestep mỗi frame, giữ moment); reset timestep *theo Gaussian* khi nó quay lại tầm nhìn sau ≥ m frame; một bước Gauss-Newton chéo (preconditioner Jacobian bình phương) kiểu 3DGS-LM rút gọn.
4. **Kiểm tra chuyển giao:** giữ cố định h và hệ số lr, thay đổi K ∈ {2, 4, 8, 16}, R ∈ {0.5, 1}, và dataset. So với optimum tune riêng từng ô (oracle). Để tiết kiệm, oracle chỉ quét lưới thô 3×3 (h, lr) quanh cấu hình chung.
5. **Learning rate:** thay "×6 + decay 1.4→0.6" bằng một lịch trong-frame có tham số duy nhất (ví dụ cosine từ η\_max về η\_max/3 trong K bước), với η\_max tỉ lệ với 1/√K.
6. **Tương tác với replay (đã đo, 3 seed + quét lr, tab C mục C.1c):** khi lr được chọn đúng, β₂ ngắn không có lợi — (0.5, 0.999) bằng hoặc hơn (0.5, 0.8) ở mọi ô (+0.49 dB, 8/8 với replay ở K=2); cặp duy nhất vi phạm β₁ < √β₂ là (0.9, 0.8) thua 31/32 cặp; replay làm mọi bộ beta hợp lệ chênh ≤ 0.5 dB. **Câu chuyện "Adam mặc định mang thống kê cũ" trong paper cần bỏ**; P3 rút thành ablation: lr chọn cùng replay + điều kiện β₁ < √β₂. Đóng góp chính chuyển hẳn sang replay (P4).

**Đầu ra:** Hình cơ chế (|g|²/v̂ theo thời gian), bảng ablation optimizer, một quy tắc 1–2 tham số.

**Tiêu chí đạt:** một cấu hình duy nhất có sai khác trung bình ≤ 0.3 dB và ô tệ nhất ≤ 0.5 dB so với oracle trên các ô (K, R, dataset); hơn Adam mặc định ≥ 2 dB ở cùng thời gian.

## A.3 Vấn đề P4–P6

### P4. Phân bổ ngân sách giữa frame hiện tại và replay

**Vấn đề:** joint replay hiện dùng hằng số cố định (K=3, bước 1 chỉ frame hiện tại, bước 2–3 joint với 2–3 view, reservoir 32; ở 640×480 là `k2_jr2b`). Với latency khác (30 ms hay 120 ms) hoặc map lớn, lựa chọn tốt sẽ khác. Ngoài ra replay kiểu này dễ bị coi là "keyframe window của MonoGS" (xem định vị ở A.1).

**Cách làm:**

1. **Đặt bài toán:** với ngân sách T, chọn (K, V, R) sao cho τ(K, N, R, V) ≤ T (dùng cost model P2) và tối đa hóa gain held-out. Không gian nhỏ (K ≤ 16, V ≤ 4, R ∈ 3 mức) → duyệt hết được.
2. **Đo bề mặt gain** trên cảnh dev: với mỗi (K, V, R), final-map PSNR held-out và thời gian. Kiểm tra giả thuyết *"tổng số lượt render-view mỗi frame, K·V, là biến chính"*. Dữ liệu đã có không đơn điệu: batched 3 → 4 view không thêm gì (26.28 → 26.29 dB) nhưng 6 view lên 27.0 dB. Cần đo dày hơn (V = 1…6, nhiều seed) trước khi nói về bão hòa. Báo cáo đúng hình dạng đo được, không ép. Bảng ưu tiên (K, V) cho controller nằm ở `configs/kv_pareto_dev.json` (xếp theo PSNR held-out trên dev ở 640×480, không theo thời gian); tạo lại sau mỗi sweep dev mới.
3. **Controller không phụ thuộc GPU:** time-target hiện tại điều chỉnh K theo thời gian đo. Mở rộng:
   - Mục tiêu T = r × latency hệ gốc trên cùng GPU (thay `T_ms` tuyệt đối trong `TTParams`).
   - Chọn (K, V) ban đầu từ cost model trong `gpu_profile.json` + thứ tự ưu tiên Pareto đo trên dev (bảng xếp hạng các (K, V) theo gain, *không* theo ms — phần này không phụ thuộc GPU), rồi hiệu chỉnh feedback theo thời gian đo được.
   - Giới hạn số Gaussian và kích thước/độ phân giải reservoir lấy từ VRAM trong `gpu_profile.json`.
   - Tránh học máy phức tạp — dự án đã có kết quả âm với learned utility.
   - **Kiểm tra trên laptop** bằng các cấu hình giả lập (giới hạn VRAM, đổi tốc độ) như mục "Phần cứng" ở A.0.
4. **Chọn view replay:** uniform reservoir là mặc định. Các biến thể theo pose (gần/xa/coreset) đã thua hoặc hòa — **không thử lại**. Chỉ thử thêm đúng một lần, có giới hạn thời gian 2 ngày: (a) ưu tiên theo lỗi vùng (kiểu EliGSiR), (b) ưu tiên frame có tầm nhìn chứa nhiều Gaussian *lâu chưa được cập nhật* (tín hiệu staleness của tab E; kỳ vọng thấp vì "stale" gần trùng "xa pose"). Nếu uniform vẫn thắng, báo cáo là kết quả âm có giá trị (đơn giản thắng).
5. **Bộ nhớ:** lưu replay nửa độ phân giải (đã đo: −0.6 dB, ít hơn 12.8× bộ nhớ). Báo cáo MB cho reservoir 32/64/128 frame ở 1200×680.
6. **Chuỗi dài:** reservoir uniform trên 2000 frame có thể quá thưa. Thử reservoir phân tầng theo vùng không gian (voxel/keyframe cluster) để mọi vùng đều có đại diện. Đây là biến thể replay duy nhất còn đáng thử, vì nó giữ tính phủ đều của uniform.

**Đầu ra:** Hình Pareto (K·V vs gain), bảng ablation replay, controller (K, V) dựa trên bảng tra.

**Tiêu chí đạt:** controller nằm trong 0.3 dB so với (K, V) tốt nhất chọn sau ở từng mức r ∈ {0.5, 1, 1.5}; bám latency sai ≤ 5% trên laptop, trên mọi cấu hình giả lập, và trên GPU thuê (không tune lại).

### P5. Tích hợp vào hệ SLAM có sẵn (thực nghiệm quyết định)

**Vấn đề:** đây là cách duy nhất để thoát cáo buộc "baseline tự xây". Hiện mới dùng *tracker* của MonoGS, không dùng keyframe management, window optimization hay loop closure của bất kỳ hệ nào.

**Định nghĩa latency (chốt trước khi đo):** backend của MonoGS chạy ở tiến trình riêng, bất đồng bộ với tracker, nên "ms/frame" không rõ nghĩa. Báo cáo hai số cho mọi hệ: (i) **thời gian end-to-end / số frame** (wall-clock cả chuỗi, chế độ đồng bộ khi host cho phép), (ii) **thời gian mapping / keyframe**. "Cùng latency" nghĩa là cùng (i), **đo trên cùng một GPU**. Không bao giờ so thời gian giữa laptop và GPU thuê.

**Cập nhật 14/11 (xem A.0b):** cách tích hợp đã thử và hoạt động là *MonoGS đầy đủ lo pose (tracking + BA cửa sổ), mapper của ta là map hiển thị*, nhận pose keyframe sau BA qua `sync_backend` → đúng giao diện `on_poses_updated`. Mượn riêng tracker (không BA) thì trôi 2–3 cm trên 2000 frame. Vì MonoGS đã có replay đều, claim so với MonoGS phải dựa trên chất lượng map ở cùng pose và chi phí thêm, không dựa trên "replay".

**Phân chia theo giai đoạn:** trên laptop, tích hợp và kiểm tra đúng/ổn định trên chuỗi ngắn (TUM, vài trăm frame Replica 600×340); MonoGS chạy được cả TUM 6 chuỗi × 3 seed như đã làm. Chạy đầy đủ (Replica 1200×680, ScanNet, SplaTAM đầy đủ) để ở GPU thuê.

**Cách làm:**

1. **Định nghĩa giao diện chung** `MappingBackend`: `step(frame, pose, budget_ms)`, `on_keyframe(kf)`, `on_poses_updated(dict)` (sau loop closure/BA), `export_map()`. Backend giữ reservoir với *chỉ số keyframe*, không giữ pose riêng, để khi host cập nhật pose thì replay dùng pose mới.
2. **MonoGS (RGB-D)** — làm đầu tiên, đã có nền. Thay vòng lặp tối ưu của tiến trình backend mapping bằng joint step + optimizer streaming; giữ cách **chọn keyframe** của MonoGS, nhưng **nguồn view replay là reservoir uniform trên toàn bộ keyframe**, không phải window covisibility (window kiểu đó tương đương chọn theo pose gần, đã thua uniform 1.6–2.3 dB trên dev). Window của MonoGS chỉ là một dòng ablation. Hai chế độ: (a) cùng latency với MonoGS gốc, (b) cùng chất lượng → đo tăng tốc.
3. **SplaTAM** — thay 30–60 iteration mapping cố định bằng ngân sách thời gian + optimizer streaming + joint replay, replay uniform trên keyframe (không dùng covisibility window). Lưu ý tracker của SplaTAM render từ map, nên đổi mapper sẽ đổi tracking — luôn báo ATE. Kỳ vọng: cùng chất lượng nhanh hơn nhiều lần (hiện 6.2 s/frame).
4. **(Nếu kịp) Gaussian-SLAM hoặc LoopSplat** — hệ có submap và loop closure. Backend chạy trong từng submap; khi LoopSplat sửa pose, gọi `on_poses_updated`. Đây là phần trả lời câu hỏi "có chạy được với loop closure không"; nếu không kịp, nêu ở Limitations.
5. **Baseline bắt buộc:** RTG-SLAM, GS-ICP SLAM. **Nếu kịp:** CaRtGS (C++/Photo-SLAM, tốn công), EliGSiR (kiểm tra code công khai trước). Chạy code chính thức, cùng máy, cùng evaluator P1.
6. **Kiểm soát:** với mỗi host, có 3 cột: gốc; gốc + tune số iteration cho cùng latency (baseline mạnh); gốc + backend. Cột giữa ngăn reviewer nói "chỉ vì cho thêm thời gian".

**Ước lượng compute cho GPU thuê (lập `run_queue.yaml` trước khi thuê):** SplaTAM ~6 s/frame × 2000 frame ≈ 3.3 giờ/chuỗi; × 8 cảnh Replica ≈ 27 GPU-giờ cho một cột một seed. Hai cột chậm (gốc, gốc + tune iteration) × 3 seed ≈ 160 GPU-giờ, chưa tính TUM/ScanNet — tốn tiền thuê nhất. Giảm: cột gốc SplaTAM chạy 1 seed (hệ gần như tất định với GT pose), hoặc dùng số đã tái hiện ở P1 cho cột gốc. Lập bảng (hệ × dataset × cột × seed × giờ) trước tuần 8 và cắt cho vừa.

**Đầu ra:** Bảng 1 của bài (3 dataset × 2–3 host × 3 cột + baseline), Hình teaser Pareto.

**Tiêu chí đạt:** ≥ 1 dB held-out PSNR cùng latency trên cả 2 host bắt buộc và ≥ 2/3 dataset; ATE không tăng quá 10%; không host nào bị tệ đi quá 0.3 dB.

### P6. Viết bài và định vị

**Vấn đề:** bản hiện tại dày caveat, khó đọc, câu chuyện xoay quanh lịch sử dự án.

**Cách làm:**

1. Viết abstract và Hình 1 *trước* khi có kết quả cuối (để biết cần chứng minh gì), cập nhật số sau.
2. Related work: đoạn so sánh trực tiếp với EliGSiR (độ phân giải vs số bước + optimizer; tune tay vs tự động), CaRtGS (tăng iteration bằng kernel nhanh vs phân bổ iteration có cơ sở), và iMAP/NICE-SLAM/MonoGS (replay theo loss/covisibility vs uniform trong ngân sách thời gian).
3. Giữ macro tự sinh + `check_numbers.py` — đây là lợi thế, nhắc tới trong đoạn reproducibility.
4. Nhờ 1–2 người ngoài nhóm đọc như reviewer 3 tuần trước hạn.
5. Video supplementary: so sánh render online cạnh nhau (MonoGS vs MonoGS + backend) cùng đồng hồ latency. Viewer replay hiện có (`viewer/replay/`) là nền.
6. Đoạn về tính tổng quát theo phần cứng: cùng một phương pháp, không tune lại, chạy trên laptop 6 GB và GPU lớn; chỉ khác bước hiệu chuẩn tự động.

**Tiêu chí đạt:** người đọc ngoài nhóm nói lại được 3 đóng góp sau khi đọc abstract + Hình 1.

## A.4 Danh sách việc theo tuần và cây quyết định

Còn khoảng 16 tuần đến hạn ICCV dự kiến (\~5/3/2027, **cần xác nhận khi có CFP**). Kế hoạch chia hai giai đoạn (xem "Phần cứng và nguyên tắc hai giai đoạn" ở A.0): **tuần 1–10 phát triển trên laptop 6 GB**, **tuần 11–14 chạy trên GPU thuê**. Việc có rủi ro cao nhất (môi trường, giao thức, tích hợp host) được đặt sớm.

### Giai đoạn 1 — phát triển trên laptop (tuần 1–10)

**Tuần 1 (12–18/11/2026) — dữ liệu và việc nhỏ**

- [ ] Đăng ký ScanNet (cần vài ngày duyệt; **phải tự làm**: điền form điều khoản sử dụng); ScanNet++ đăng ký luôn nhưng chỉ dùng nếu kịp
- [x] Tải Replica bản NICE-SLAM vào `datasets/Replica_nice/Replica/` (8 cảnh × 2000 frame) và TUM fr3\_long\_office\_household (2585 frame)
- [ ] Commit `docs/a/` (macro hybrid đã kiểm tra: không lệch, xem A.0)
- [x] Chạy nền: thí nghiệm β₂ × replay (có/không) trên 4 cảnh dev — kết quả ở tab C (`results/controllers/beta_replay_dev`)

**Tuần 2–3 (19/11–2/12) — giao thức, phương pháp không phụ thuộc GPU, môi trường**

- [x] Chốt `configs/protocol_v3.yaml`: held-out mỗi frame thứ 5, chế độ (a), latency end-to-end, metric gồm VRAM đỉnh
- [ ] Evaluator dùng chung (render từng frame một); kiểm tra render chung ≈ render gốc MonoGS (≤ 0.1 dB)
- [ ] MonoGS trên TUM 640×480 khớp ±1 dB với số công bố
- [x] Latency mục tiêu tương đối (T = r × latency hệ gốc) trong `TTParams` (`T_rel`, `ref_ms`); điều kiện `ad_jrVb` và `auto` trong `run_retention.py` (`--t_rel`, `--gpu_profile auto`)
- [x] `experiments/run/calibrate_gpu.py` → `results/gpu_profiles/<gpu>.json`; `src/control/gpu_profile.py` (dự đoán chi phí, chọn (K, V), gợi ý reservoir/số Gaussian theo VRAM)
- [x] Môi trường tái lập được: `env/requirements_core.txt` + `env/setup_env.sh`; `external_patches/` (commit gốc, diff, config, conda env của MonoGS và SplaTAM, script cài một lệnh)
- [x] Loader lazy `experiments/run/stream_sequences.py` (Replica NICE-SLAM `replicanice_*`, TUM chuỗi dài) — trước đây toàn bộ frame được đưa lên GPU, chuỗi Replica đầy đủ sẽ tốn ~26 GB
- [x] Kiểm tra `stream_sequences.py` trên Replica NICE-SLAM: 8/8 cảnh khớp bản cục bộ (pose sai ≤ 3e-7, depth trùng, rgb lệch ≤ 0.006 do JPEG) — `experiments/checks/check_replica_nice_loader.py`. Lưu ý: bản cục bộ room1/room2/office1–4 đánh số lại 120 frame thành 0..119 (thực ra lấy mỗi ~16.7 frame của chuỗi NICE). Chạy thử đầu-cuối replicanice\_room0, 100 frame, 600×340: hệ gốc 27.3 dB, `k2_jr2b` 38.6 dB held-out final
- [ ] Pilot cho tab B: chấm MonoGS và hệ của ta theo M và H
- [ ] **Thuê thử ngắn (2–4 giờ, GPU rẻ nhất):** dựng môi trường, chạy `calibrate_gpu.py`, chạy một chuỗi TUM — PSNR phải khớp laptop ±0.1 dB. Lỗi gì thì về laptop sửa.

**Tuần 4–5 (3–16/12) — cost model (P2) và optimizer (P3)**

- [ ] Bọ CUDA event theo giai đoạn; sweep K × V × R × N trên snapshot map thật (N tới mức 6 GB chứa được)
- [ ] Fit cost model; hoàn thiện `calibrate_gpu.py`, kiểm tra sai số ≤ 10%
- [ ] Log |g|²/v̂ theo nhóm Gaussian; vẽ hình cơ chế staleness; notebook bài toán đồ chơi (gradient răng cưa)
- [ ] Cài optimizer horizon-h, Adam-Rel; quét β₂ lưới mịn

**Tuần 6–7 (17–30/12) — phân bổ (P4), controller, Cổng 1**

- [ ] Kiểm tra chuyển giao optimizer (K, R, dataset) so với oracle lưới thô 3×3
- [ ] Đo bề mặt gain (K, V, R) trên dev, gồm kích thước/độ phân giải reservoir; reservoir phân tầng cho chuỗi dài
- [ ] Controller đọc `gpu_profile.json`: chọn (K, V), giới hạn Gaussian/reservoir theo VRAM
- [ ] Kiểm tra controller trên các cấu hình giả lập (giới hạn VRAM 3/4.5 GB, đổi độ phân giải, khóa xung nếu được)
- [ ] Hạn chót cho hướng D: 31/12 chưa có Jetson Orin thì gác
- [ ] **Cổng 1** (xem cây quyết định)

**Tuần 8–10 (31/12–20/1/2027) — tích hợp host (P5) trên laptop**

- [ ] Giao diện `MappingBackend`; tích hợp đầy đủ vào MonoGS (giữ chọn keyframe, replay uniform), 3 cột
- [ ] MonoGS: chạy đủ TUM 6 chuỗi × 3 seed trên laptop (khả thi, đã làm với bản hybrid)
- [ ] Tích hợp SplaTAM; trên laptop chỉ cần chạy đúng và ổn định trên vài trăm frame TUM
- [ ] Dựng môi trường và chạy thử chuỗi ngắn cho baseline GS-ICP SLAM, RTG-SLAM
- [ ] Bắt đầu viết bài song song (abstract, Hình 1, mục 3–5)

### Chuẩn bị thuê (tuần 10–11)

- [ ] Docker/conda env cho mọi hệ sẽ chạy trên GPU thuê, mỗi cái cài bằng một lệnh
- [x] Script hàng đợi `experiments/run/run_queue.py` (tự tiếp tục, log từng job, `--plan` ra GPU-giờ và chi phí, `sync` sau mỗi job)
- [ ] Hoàn thiện `configs/run_queue_final.yaml` (bản nháp hiện có: 37 job, ~34 GPU-giờ ước lượng thô; thêm job P5/SplaTAM/baseline/ScanNet khi có code)
- [ ] Bảng ước lượng GPU-giờ và chi phí → chọn loại GPU và số ngày thuê; cắt bớt (ví dụ cột SplaTAM gốc 1 seed) nếu vượt ngân sách
- [ ] **Commit tag `iccv27-freeze`**. Từ đây trên GPU thuê chỉ sửa lỗi crash/môi trường, không đổi hằng số

### Giai đoạn 2 — chạy trên GPU thuê (tuần 11–14)

**Tuần 11 (21–27/1) — đợt kiểm tra (khoảng 1 ngày thuê)**

- [ ] `calibrate_gpu.py` → `gpu_profile.json` của GPU thuê
- [ ] MonoGS và SplaTAM trên Replica 1200×680 khớp ±1 dB với số công bố
- [ ] Hệ của ta trên 2 cảnh dev: chất lượng cùng xu hướng với laptop, controller bám latency ≤ 5%
- [ ] Không đạt → dừng thuê, về laptop tìm nguyên nhân, thuê lại sau

**Tuần 12 (28/1–3/2) — đợt chạy chính + Cổng 2**

- [ ] Replica 8 cảnh, TUM đầy đủ × MonoGS 3 cột × 3 seed
- [ ] SplaTAM (tập theo ngân sách), baseline GS-ICP SLAM, RTG-SLAM
- [ ] Sweep cost model trên snapshot Replica 2000 frame đầy đủ
- [ ] Nếu kịp: LoopSplat/Gaussian-SLAM, CaRtGS, EliGSiR
- [ ] Viết phụ lục E (trên laptop, trong lúc chờ)
- [ ] **Cổng 2** (xem cây quyết định)

**Tuần 13 (4–10/2) — đệm**

- [ ] Chạy lại những lần hỏng/thiếu. Không thêm tính năng mới.

**Tuần 14 (11–17/2) — test sạch**

- [ ] ScanNet 6 cảnh, chạy đúng một lần, 3 seed (chuỗi ~5000 frame — bắt đầu đầu tuần)
- [ ] Đo lại thời gian của các cấu hình chính trên laptop để có bảng "hai GPU"

**Tuần 15–16 (18/2–5/3) — P6, nộp**

- [ ] Viết lại toàn bộ bài theo cấu trúc A.1; hình, bảng, video
- [ ] Review nội bộ (2 người ngoài nhóm) — gửi bản nháp trước hạn 3 tuần (~12/2)
- [ ] Kiểm tra ẩn danh, `check_numbers.py`, phụ lục, đăng ký OpenReview cho mọi tác giả

### Cây quyết định khi kết quả không như mong đợi

| Cổng | Thời điểm | Câu hỏi | Nếu ĐẠT | Nếu KHÔNG ĐẠT |
| --- | --- | --- | --- | --- |
| 0 | cuối tuần 3 (thuê thử) | Môi trường dựng được trên GPU khác và cho cùng kết quả như laptop (±0.1 dB)? | Theo kế hoạch | Sửa môi trường trên laptop (khóa phiên bản, đưa patch vào repo), thuê thử lại trước tuần 10. Chưa ổn thì chưa được thuê dài |
| 1 | cuối tuần 7 | (i) Quy tắc optimizer chuyển giao (≤ 0.3 dB trung bình so với oracle)? (ii) Cost model vẫn "bước chiếm ưu thế"? (iii) Controller bám latency ≤ 5% trên mọi cấu hình giả lập? | Giữ 3 đóng góp như A.1 | (i) sai → claim optimizer thành "một cấu hình cố định chọn trên dev, kèm phân tích cơ chế", bỏ phần lý thuyết (tab C). (ii) sai → đóng góp 1 thành "chọn Gaussian theo tầm nhìn + số bước", mở lại câu hỏi của tab E. (iii) sai → sửa controller trước khi tích hợp host; nếu vẫn không được, dùng cấu hình (K, V) cố định theo r, hiệu chuẩn một lần bằng `calibrate_gpu.py` |
| 2 | cuối tuần 12 | MonoGS + backend ≥ 1 dB cùng latency trên ≥ 2 dataset (trên GPU thuê), và SplaTAM chạy được? | **Kết cục 1:** cả hai host đạt → nộp A đầy đủ. **Kết cục 2:** chỉ MonoGS đạt → nộp A với một host + mapper độc lập, nêu rõ ở Limitations | **Kết cục 3:** gain < 1 dB nhưng nhanh hơn hoặc nhẹ VRAM hơn ở cùng chất lượng → đổi claim sang tốc độ/bộ nhớ. **Kết cục 4:** không có gain đáng kể trên host thật → chuyển sang viết B (benchmark) cho ICCV bằng hạ tầng đã xây (evaluator, các dataset, nhiều hệ), A để sau |

Cổng 0 bảo vệ tiền thuê GPU: không thuê dài khi môi trường chưa tái lập được. Cổng 1 không dừng dự án mà chỉ đổi claim. Cổng 2 quyết định bài nào đi ICCV: nếu A chưa đủ mạnh, hạ tầng đã xây đủ để viết B trong 5 tuần còn lại.
