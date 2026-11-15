# Hướng B — Benchmark streaming novel-view

## B.1 Mục tiêu và claim

**Claim:** *"Metric phổ biến nhất của GS-SLAM — PSNR trên chính các frame đã map — xếp hạng sai các hệ thống. Trên view held-out, view ngoài quỹ đạo và đường cong chất lượng–latency, nhiều cặp hệ đổi thứ tự một cách có ý nghĩa thống kê, và các hệ 'nhanh' bị đánh giá quá cao/thấp theo hướng có hệ thống."*

Dự án đã có bằng chứng mầm: tăng K từ 3 lên 10 cộng 4–5 dB trên frame đã map nhưng làm final map trên frame chưa map *giảm* (−0.33 dB so với hệ cũ). **Lưu ý:** đây mới là hiện tượng *bên trong một hệ*, chưa phải giữa các hệ đã công bố — đó vẫn là giả thuyết. Nếu hiện tượng này cũng xảy ra giữa các hệ công bố, đó là một phát hiện cộng đồng cần biết.

**Pilot rẻ trước khi cam kết (tuần 2–3 của A):** khi evaluator chung của A-P1 xong, chấm MonoGS, SplaTAM và hệ của A theo M và H trên Replica + TUM. Nếu thứ hạng không đổi và khoảng cách M − H gần như nhau giữa các hệ, hạ claim ngay từ đầu (xem tiêu chí ở B-P3).

**Venue:** NeurIPS 2027 Datasets & Benchmarks (hạn thường tháng 5–6; cần xác nhận khi có CFP), hoặc 3DV 2028, hoặc IJCV (bản dài).

## B.2 Các vấn đề cần giải quyết và cách làm

### B-P1. Định nghĩa bộ metric

**Vấn đề:** mỗi bài tính PSNR khác nhau (frame nào, có bỏ keyframe không, mask depth, SSIM window). Metric mới phải đơn giản, ít tham số, khó "game".

**Cách làm — năm trục, mỗi trục một con số:**

| Trục | Định nghĩa | Đo điều gì |
| --- | --- | --- |
| M (legacy) | PSNR final map trên frame đã map | Khả năng fit, để so với số công bố |
| H (interpolation) | PSNR final map trên mỗi frame thứ 5 không được map (lưới của MonoGS, `configs/protocol_v3.yaml`) | Tổng quát hóa gần quỹ đạo |
| X (extrapolation) | PSNR trên view test ngoài quỹ đạo (ScanNet++ DSLR; SLAM&Render nếu được) | Chất lượng 3D thật |
| R (retention) | PSNR trên các frame held-out nằm trong 1/3 đầu chuỗi, đo trên snapshot map tại 1/3, 2/3 và cuối chuỗi; báo cáo mức giảm so với lúc 1/3 | Mức quên |
| A (anytime) | Diện tích dưới đường H theo thời gian thực, chuẩn hóa theo thời lượng chuỗi | Map hữu ích *trong khi* chạy |

**A phụ thuộc phần cứng:** chỉ so A giữa các hệ đo trên cùng một GPU; trục thời gian chuẩn hóa theo thời lượng *thu* của chuỗi (thời gian thực của camera), không theo thời gian chạy. Hệ chạy chậm hơn real-time được tính theo thời điểm map thực sự sẵn sàng.

Mọi trục báo cáo thêm SSIM và LPIPS bên cạnh PSNR. Kèm theo: FPS end-to-end, latency p50/p95, bộ nhớ GPU đỉnh, số Gaussian, ATE. Khác với EliGSiR (CVQ/CUC theo cell không gian): B nhấn mạnh **trục thời gian và latency**, và chạy trên nhiều hệ hơn.

**Tiêu chí đạt:** mỗi metric tính bằng một hàm duy nhất trong evaluator chung (P1 của hướng A); unit test với map đồ chơi cho kết quả biết trước.

### B-P2. Chạy nhiều hệ một cách công bằng

**Vấn đề:** mỗi hệ có môi trường, phiên bản CUDA, định dạng output khác nhau; một số hệ crash (MonoGS crash trên fr3\_sitting\_static). Hệ phải tự loại frame held-out khỏi mapping.

**Cách làm:**

1. Danh sách hệ — **đợt 1 (5–6 hệ, bắt buộc):** MonoGS, SplaTAM, Gaussian-SLAM hoặc LoopSplat, RTG-SLAM, GS-ICP SLAM (+ hệ của hướng A). Phần lớn đã được dựng trong A-P5. **Đợt 2 (nếu kịp):** Photo-SLAM, CaRtGS, GSFusion, EliGSiR. Dockerize 10 hệ trong ~2 tháng là quá sức cho một người.
2. Mỗi hệ một Dockerfile cố định commit; wrapper chuẩn hóa: đầu vào = dataset + danh sách frame được phép map; đầu ra = PLY Gaussian + pose + log thời gian. Patch tối thiểu để loại frame held-out khỏi mapping, ghi lại patch công khai. Dùng đúng chế độ held-out đã chốt ở A-P1 (frame held-out vẫn đi qua tracker hay bị bỏ hẳn) cho mọi hệ.
3. Render qua evaluator chung, với bước kiểm tra "render chung ≈ render gốc của hệ trong 0.1 dB" như A-P1 (khác biệt SH, isotropic, submap, exposure).
4. Snapshot map tại 1/3, 2/3, cuối chuỗi (cho R) và mỗi N giây (cho A). Với hệ không cho snapshot dễ dàng, dùng hook lưu PLY định kỳ.
5. Hai chế độ pose: GT pose (cô lập mapping) và tracked pose (hệ đầy đủ). Báo cáo cả hai.
6. Cùng một GPU cho mọi hệ khi đo thời gian; GPU khác chỉ dùng cho chất lượng. Theo nguyên tắc hai giai đoạn của A: dựng Docker và chạy thử từng hệ trên laptop 6 GB với chuỗi ngắn; chạy đầy đủ mọi hệ trong một đợt thuê GPU duy nhất (cùng loại GPU cho mọi hệ) bằng hàng đợi `run_queue.yaml`. Hệ nào không chạy được trên laptop dù ở chuỗi ngắn thì chỉ thử trên GPU thuê sau khi các hệ khác đã ổn.
7. Gửi email cho tác giả các hệ xác nhận cấu hình — tăng uy tín và tránh bị phản bác sau này.

**Tiêu chí đạt:** mỗi hệ tái hiện số M của chính nó trong ±1 dB trên Replica; tỉ lệ chạy thành công ≥ 90% (ghi lại lần thất bại như một kết quả).

### B-P3. Phân tích chính

**Cách làm:**

1. **Đảo thứ hạng:** với 5–10 hệ, Kendall τ có CI rất rộng nên không dùng làm tiêu chí chính. Thay vào đó: với mỗi cặp hệ, kiểm định paired theo cảnh (bootstrap hoặc Wilcoxon) xem thứ tự theo M có giữ nguyên theo H/X/R/A không; báo cáo số cặp đổi thứ tự có ý nghĩa. Kendall τ (kèm CI bootstrap trên cảnh × hệ) chỉ là số tóm tắt.
2. **Khoảng cách M − H** cho mỗi hệ như một "chỉ số overfit". Giả thuyết: hệ tối ưu nhiều vòng trên frame mới nhất có khoảng cách lớn.
3. **Đường cong quên:** R theo thời gian; so sánh hệ có/không có keyframe replay, submap, loop closure.
4. **Pareto chất lượng–latency:** với các hệ cho phép chỉnh số iteration, quét 3–4 mức để có đường thay vì một điểm.
5. **Khuyến nghị giao thức:** bảng "các bài GS-SLAM nên báo cáo gì" — gọn, dễ áp dụng.

**Tiêu chí đạt:** ít nhất một cặp hệ đổi thứ tự có ý nghĩa thống kê giữa M và H/X. Nếu không cặp nào đổi, claim đổi thành "metric cũ đủ tốt cho xếp hạng nhưng sai về độ lớn (khoảng cách M − H khác nhau giữa các hệ)" — vẫn có giá trị nhưng yếu hơn.

### B-P4. Phát hành và giấy phép

**Vấn đề:** Replica, ScanNet, ScanNet++ có giấy phép hạn chế phân phối lại. NeurIPS D&B yêu cầu datasheet, hosting lâu dài, giấy phép rõ.

**Cách làm:** chỉ phát hành *file split* (danh sách frame, hash), script tải từ nguồn gốc, Dockerfile, evaluator (MIT/Apache), và bảng kết quả + PLY của chính mình nếu giấy phép cho phép. Trang leaderboard tĩnh trên GitHub Pages; Zenodo DOI cho bản phát hành.

## B.3 Việc cần làm (sau hạn ICCV, 03–05/2027)

**Xung đột lịch:** B (03–05/2027) trùng với D (03–08/2027) và với rebuttal ICCV (khoảng 05/2027). Một người không làm được cả hai. Đề xuất: B ưu tiên hơn D (B tái dùng hạ tầng của A; D phụ thuộc phần cứng chưa có). Nếu Cổng 2 của A rơi vào kết cục 4, B được kéo lên làm bài ICCV và lịch dưới đây không còn áp dụng.

- [ ] (Đã làm trong A, tuần 2–3) Pilot M vs H trên MonoGS, SplaTAM, hệ của A
- [ ] Tái dùng evaluator + dataset từ hướng A; thêm X và A vào evaluator
- [ ] Dockerize đợt 1 (5–6 hệ), patch bỏ frame held-out, hook snapshot; đợt 2 nếu còn thời gian
- [ ] Chạy GT-pose và tracked-pose, 3 seed
- [ ] Phân tích τ, chỉ số overfit, đường quên, Pareto
- [ ] Datasheet, giấy phép, trang leaderboard, Zenodo
- [ ] Viết bài 9 trang theo mẫu NeurIPS D&B

**Lưu ý dual submission:** nếu A đang chờ review tại ICCV, B phải là đóng góp khác (benchmark + phân tích nhiều hệ), không được lặp lại phương pháp của A như đóng góp chính; A có thể xuất hiện như một hệ trong bảng, trích dẫn ẩn danh.
