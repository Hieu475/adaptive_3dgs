# Hướng C — Lý thuyết optimizer cho streaming 3DGS

## C.1 Mục tiêu

Biến phát hiện thực nghiệm "short-memory Adam + lr ×6 + decay trong frame đáng +6.98 dB ở K=10 (`\engAblNooptDeltaAbs`), khoảng +4 dB ở cùng thời gian" thành một **giải thích có dự đoán kiểm chứng được** và một **quy tắc chọn tham số không cần tune**. Mục tiêu chính là làm mạnh đóng góp (ii) của bài A; chỉ tách thành bài riêng (TMLR hoặc workshop OPT tại NeurIPS) nếu kết quả lý thuyết đủ gọn và đẹp.

## C.1b Kết quả đo đầu tiên (12/11/2026, lr cố định, 1 seed) — đã được C.1c thay phần kết luận

**Thiết lập:** 4 cảnh dev, 1 seed (42), 320×240, 150 frame, chỉ đổi (β₁, β₂); lr ×6 và decay trong frame giữ nguyên. Metric: PSNR final map trên frame held-out. Kết quả ở `results/controllers/beta_replay_dev/`; script `experiments/launch/run_beta_replay_dev.sh`, `experiments/launch/run_beta_replay_dev_k10.sh`.

| (β₁, β₂) | K=2 không replay | K=2 + replay 2 view | K=10 không replay | K=10 + replay 2 view |
| --- | --- | --- | --- | --- |
| (0.5, 0.8) — hiện tại | 21.47 | 24.81 | 19.96 | **26.53** |
| (0.5, 0.95) | **21.75** | **24.85** | — | — |
| (0.5, 0.99) | 21.61 | 24.82 | — | — |
| (0.5, 0.999) | 21.53 | 24.63 | 20.08 | 25.79 |
| (0.0, 0.8) | **21.82** | 24.68 | **20.47** | 26.51 |
| (0.9, 0.999) — Adam mặc định | 19.47 | 24.19 | 19.11 | 25.60 |
| (0.9, 0.8) | 13.11 (sụp trên 2 cảnh TUM: 8.8 / 11.3) | 23.41 | 11.34 | 25.04 |

**Đọc kết quả:**

1. **β₂ gần như không quan trọng khi không có replay** (K=2: 21.5–21.75 trên cả dải 0.8–0.999; K=10: 19.96 so với 20.08). Không thấy "điểm gãy" ở β₂ ≈ q² như C-H1 dự đoán. **C-H1 ở dạng hiện tại không được ủng hộ.**
2. **β₂ thấp chỉ có lợi khi có replay và K lớn** (K=10: +0.74 dB). Giả thuyết cần kiểm tra thay thế: khi mỗi bước thấy view khác nhau (frame hiện tại + replay), độ lớn gradient thay đổi giữa các bước nhiều hơn, nên v cần theo kịp nhanh hơn.
3. **β₁ là tham số nguy hiểm.** β₁ = 0.9 luôn kém hơn β₁ ∈ {0, 0.5}; cặp (0.9, 0.8) sụp. Momentum mang hướng gradient của frame trước sang frame mới (đúng tinh thần C-H2), và khi v quên nhanh hơn m thì tỉ số m̂/√v̂ phình ra. Cặp (0.9, 0.8) vi phạm điều kiện **β₁ < √β₂** (0.9 > 0.894) xuất hiện trong các phân tích hội tụ của Adam (cần kiểm tra trích dẫn chính xác, ví dụ Zhang et al., NeurIPS 2022); (0.5, 0.8) thỏa mãn.
4. **Replay làm optimizer bớt nhạy hẳn:** khoảng chênh giữa bộ beta tốt nhất và tệ nhất thu từ ~8.7 dB còn ~1.4–1.5 dB. Đây là tương tác P3 × P4 đáng đưa vào bài, nhưng theo chiều ngược với dự đoán ban đầu: replay không "bù cho β₂ thấp" mà làm cả optimizer ít quan trọng hơn.
5. **Bài toán đồ chơi** (`experiments/analyze/adam_streaming_toy.py`, mục tiêu trôi ngẫu nhiên mỗi frame, gradient răng cưa) cho cùng kết luận: β₁ chi phối; với β₁ = 0 thì β₂ tốt nhất là 0.99, không phải giá trị thấp. Mô hình này có gradient giữa các frame không tương quan (c ≈ 0), nên chỉ minh họa C-H2.

**Giới hạn:** 1 seed, 4 cảnh, lr giữ ở giá trị đã tune cho (0.5, 0.8) — các bộ beta khác có thể cần lr khác (đặc biệt β₁ = 0). Cần 3 seed và quét lr thô cho từng bộ beta trước khi viết vào bài.

**Đề xuất quy tắc mới thay cho C-H1:** β₁ nhỏ (≤ 0.5, hoặc 0) để không mang momentum qua frame; β₂ chọn theo horizon nhưng luôn giữ **β₁ < √β₂**; với replay ở K lớn, β₂ ngắn (≈ 0.8) có lợi nhẹ. Đây là quy tắc 1 tham số dễ bảo vệ hơn "β₂\* = q²".

## C.1c Kết quả có quét lr và 3 seed (12/11/2026) — thay thế phần đọc của C.1b

**Thiết lập:** như C.1b, thêm lr\_mult ∈ {0.25, 0.5, 1, 2} (nhân với lr ×6 hiện tại), chọn lr tốt nhất mỗi ô trên seed 42, rồi chạy seed 43, 44 ở lr đó. Script `experiments/run/run_beta_lr_sweep.py`; bảng `results/controllers/beta_replay_dev/summary_lr_sweep.json`. Số dưới là trung bình 3 seed × 4 cảnh (12 lần chạy); trung bình riêng seed 43/44 (không bị thiên lệch do chọn lr) khác ≤ 0.08 dB. Seed gần như không làm đổi kết quả.

| (β₁, β₂) | K=2 | K=2 + replay | K=10 | K=10 + replay |
| --- | --- | --- | --- | --- |
| (0.5, 0.8), hiện tại | 21.82 (lr ×0.25) | 24.65 (×1) | 20.63 (×0.25) | 27.08 (×0.5) |
| (0.5, 0.999) | **22.15** (×0.25) | **25.07** (×0.5) | **21.65** (×0.25) | **27.14** (×0.25) |
| (0.0, 0.8) | 21.90 (×0.5) | 24.66 (×1) | 20.91 (×0.25) | 27.11 (×0.5) |
| (0.9, 0.999), Adam mặc định | 21.19 (×0.25) | 24.61 (×0.5) | 21.28 (×0.25) | 26.94 (×0.25) |
| (0.9, 0.8) | 17.84 (×0.25) | 23.85 (×0.5) | 15.93 (×0.25) | 26.50 (×0.25) |

So từng cặp (cảnh × seed 43/44, 8 cặp) với (0.5, 0.8) ở lr tốt nhất của nó:

| | K=2 | K=2 + replay | K=10 | K=10 + replay |
| --- | --- | --- | --- | --- |
| (0.5, 0.999) | +0.31, thắng 8/8 | **+0.49, 8/8** | +1.02, 8/8 | +0.02, 4/8 |
| (0.0, 0.8) | +0.09, 5/8 | +0.07, 4/8 | +0.29, 8/8 | +0.06, 4/8 |
| (0.9, 0.999) | −0.63, 2/8 | +0.05, 5/8 | +0.66, 8/8 | −0.16, 4/8 |
| (0.9, 0.8) | −3.98, 0/8 | −0.72, 0/8 | −4.73, 1/8 | −0.65, 0/8 |

**Kết luận (thay cho C.1b mục 1–2):**

1. **β₂ ngắn không có lợi khi lr được chọn đúng.** (0.5, 0.999) bằng hoặc hơn (0.5, 0.8) ở mọi ô. Lợi thế của β₂ = 0.8 trước đây là do lr ×6 quá cao: β₂ ngắn làm √v̂ bám theo gradient, nên phần nào tự giảm bước. **Câu chuyện "Adam mặc định mang thống kê cũ, β₂ = 0.999 nhớ ~125 frame và làm bước bị thu nhỏ" trong paper hiện tại không đứng vững khi đo bằng final map và có tune lr.** Ablation trong paper (−6.98 dB) giữ lr cố định nên lẫn hiệu ứng lr với hiệu ứng beta.
2. **Điều kiện β₁ < √β₂ là quy luật mạnh nhất:** (0.9, 0.8), cặp duy nhất vi phạm, thua ở 31/32 cặp, tới −4.7 dB khi không replay. Adam mặc định (0.9, 0.999), vốn thỏa điều kiện, ngang ngửa cấu hình hiện tại khi có replay.
3. **lr:** không replay → lr thấp nhất trong lưới (×0.25, vẫn ở mép) là tốt nhất, vì bước nhỏ ghi đè vùng cũ ít hơn. Có replay → lr tốt nhất ×0.5–×1. lr ×6 hiện tại chỉ hợp lý khi có replay.
4. **Replay làm optimizer gần như không còn quan trọng:** với replay, mọi bộ beta thỏa β₁ < √β₂ nằm trong khoảng 0.5 dB (K=2) và 0.2 dB (K=10).

**Hệ quả cho bài A:** đóng góp "optimizer cho dữ liệu luồng" nên rút gọn thành: (i) lr phải chọn cùng với replay (không replay thì lr thấp, có replay thì lr cao hơn), (ii) tránh β₁ ≥ √β₂. Đây là ablation/hướng dẫn, không đủ làm một đóng góp lớn. Replay (P4) là đóng góp chính. Đề xuất cấu hình mới cho dev: (0.5, 0.999), lr ×0.5 với replay (K=2: +0.49 dB, 8/8 trên dev); **chỉ đổi cấu hình chính sau khi kiểm tra trên 11 cảnh test đóng băng**, đúng quy tắc chỉ tune trên dev.

**Giới hạn:** 320×240, 150 frame, 4 cảnh dev; chưa kiểm tra ở 640×480 và chuỗi dài; với các ô không replay lr tốt nhất vẫn ở mép lưới.

## C.2 Mô hình và giả thuyết

### C-H1. Moment bậc hai "cũ" làm tắt bước cập nhật — *không được ủng hộ bởi đo đạc 12/11 (xem C.1b); giữ để tham khảo*

Xét một tham số của một Gaussian. Khi map fit dần, residual và do đó gradient giảm. Giả sử độ lớn gradient giảm theo cấp số nhân với hệ số q < 1 mỗi bước:

```latex
g_k = g_0\, q^{k}, \qquad v_k = (1-\beta_2)\sum_{j\ge 0} \beta_2^{\,j}\, g_{k-j}^2 = (1-\beta_2)\, g_k^2 \sum_{j\ge 0} \left(\frac{\beta_2}{q^2}\right)^{j}
```

Tỉ số quyết định độ lớn bước thực của Adam là |g|/√v:

```latex
\frac{|g_k|}{\sqrt{v_k}} \;\to\; \sqrt{\frac{1-\beta_2/q^2}{1-\beta_2}} \quad \text{nếu } \beta_2 < q^2, \qquad \frac{|g_k|}{\sqrt{v_k}} \;\to\; 0 \ \text{(theo cấp số nhân)} \quad \text{nếu } \beta_2 \ge q^2
```

**Dự đoán:** tồn tại ngưỡng β₂\* ≈ q². Với β₂ trên ngưỡng, bước cập nhật bị "đông cứng" càng lúc càng nhỏ — thêm bước tối ưu ít tác dụng, đúng với quan sát của dự án. Adam mặc định (0.999) nằm trên ngưỡng nếu gradient giảm hơn 0.05% mỗi bước; β₂ = 0.8 của dự án tương ứng q ≈ 0.89, tức gradient giảm \~11% mỗi bước — cần đo xem có khớp không.

**Ghi chú cho phần viết:**

- Ngay cả khi β₂ < q², tỉ số giới hạn √((1 − β₂/q²)/(1 − β₂)) vẫn < 1: bước bị thu nhỏ nhưng có chặn dưới. Ngưỡng tách hai chế độ "thu nhỏ có chặn" và "tắt dần theo cấp số nhân".
- Mô hình q cố định chưa đủ cho dữ liệu luồng: gradient có dạng **răng cưa** — tăng vọt khi frame mới đến (nội dung mới, residual lớn), rồi giảm trong K bước của frame. Cần mở rộng: g theo chu kỳ K bước, biên độ đầu frame a, hệ số giảm trong frame q. Khi đó v là trung bình có trọng số qua nhiều chu kỳ, và câu hỏi đúng là β₂ có "quên" đỉnh của các frame cũ đủ nhanh không (horizon theo frame, khớp với tham số hóa h của A-P3). Reviewer chắc chắn sẽ hỏi điểm này; bài toán đồ chơi ở C.4 nên dùng gradient răng cưa ngay từ đầu.
- Bỏ qua ε và bias correction của Adam; cần nêu và kiểm tra ε không chi phối khi |g| nhỏ.

**Cách kiểm chứng:**

1. Từ log thật, ước lượng q cho từng nhóm Gaussian (hồi quy log|g| theo bước *trong* frame, tách riêng biên độ đầu frame). Chốt trước cách tổng hợp (trung vị theo Gaussian, có trọng số theo độ đóng góp pixel) vì q phân tán rộng giữa các Gaussian có thể làm điểm gãy bị nhòe.
2. Quét β₂ ở cùng thời gian, **lưới mịn quanh giá trị dự đoán**: lưới thô {0.5, 0.7, 0.9, 0.99, 0.999} để định vị, rồi bước 0.02 trong khoảng q̂² ± 0.1 (lưới bước 0.1 không thể kiểm tra tiêu chí ±0.05). Kiểm tra điểm gãy có nằm gần q̂² không, trên nhiều cảnh và nhiều K.
3. Nếu đúng: quy tắc *β₂ = min(β₂\_max, c·q̂²)* với q̂ ước lượng online, hoặc đơn giản hơn là một giá trị cố định từ q̂ trung vị trên dev.

### C-H2. Momentum có ích khi các view liên tiếp kéo cùng hướng — *giả thuyết chính sau C.1b*

Với β₁, bước đầu của frame mới mang gradient của frame trước. Nếu cosine giữa gradient của hai frame liên tiếp (c) thấp, momentum là nhiễu.

**Dự đoán:** β₁ tối ưu tăng theo c. Cảnh chuyển động chậm (fr3\_sitting\_static: 1.44 mm, 0.37°/frame) cần β₁ lớn hơn cảnh xoay nhanh (fr1\_rpy: 2.14°/frame). Joint replay làm c thấp hơn nữa (view khác nhau trong cùng bước) → β₁ tối ưu khi có replay nhỏ hơn.

**Cách kiểm chứng:** đo c theo cảnh; quét β₁ ∈ {0, 0.3, 0.5, 0.7, 0.9}; vẽ β₁\* theo c. Bốn cảnh dev chỉ cho 4 điểm — quá ít để nói về xu hướng. Chia mỗi chuỗi thành các cửa sổ 30–50 frame (c khác nhau theo đoạn chuyển động nhanh/chậm) để có 15–25 điểm, và báo cáo tương quan hạng kèm CI.

### C-H3. Gaussian được nhìn lại sau lâu mang trạng thái optimizer lỗi thời

**Tiền đề phụ thuộc optimizer — phải ghi rõ dùng cái nào.** Mặc định hiện tại của pipeline là **dense path** (Adam dày), không phải selective Adam:

- *Selective/SparseAdam:* Gaussian ngoài tầm nhìn không cập nhật moment. Khi quay lại (vòng lặp, loop), v của nó đến từ thời điểm map còn thô → đúng như giả thuyết dưới đây.
- *Dense Adam:* Gaussian ngoài tầm nhìn nhận g = 0 nhưng m và v vẫn decay mỗi bước (m theo β₁ᵗ, v theo β₂ᵗ). Với (0.5, 0.8), sau một frame cả hai gần như về 0 → không có trạng thái "lỗi thời" để reset, C-H3 gần như không áp dụng. Thêm vào đó, m ≠ 0 vẫn làm Gaussian vô hình bị dịch trong vài bước đầu (lý do selective Adam tồn tại); với β₁ = 0.5 hiệu ứng này nhỏ nhưng nên đo.

Do đó C-H3 chỉ đáng kiểm tra nếu phương pháp cuối dùng selective Adam (ví dụ vì map lớn ở Replica 2000 frame). Nếu giữ dense path, chuyển C-H3 thành một đoạn giải thích ngắn tại sao dense + β ngắn tự xử lý vấn đề này.

**Dự đoán:** reset timestep (giữ moment, kiểu Adam-Rel) *riêng cho Gaussian vừa quay lại tầm nhìn sau ≥ m frame* giúp ở chuỗi có revisit (Replica office, ScanNet), không tác dụng ở chuỗi đi thẳng.

**Cách kiểm chứng:** cài đặt trong `src/core/selective_optimizer.py` (dùng `src/core/state_store.py` đã lưu frame cập nhật cuối — tái dùng từ hướng E); so với không reset; phân tích theo mức revisit của chuỗi.

## C.3 Liên hệ và điểm khác với tài liệu

- **Adam-Rel / reset optimizer trong RL:** cùng vấn đề non-stationary; chưa áp dụng cho tối ưu per-scene dạng luồng, nơi non-stationarity có cấu trúc rõ (frame mới, visibility thưa).
- **Nghiên cứu NeurIPS 2026 về moment bậc hai bảo vệ kiến thức gần đây** cho thấy hạ β₂ có thể phản tác dụng trong continual learning. **TODO: bổ sung tên bài, tác giả, link; nếu không tìm lại được nguồn thì bỏ ý này khỏi bài.** Cần giải thích vì sao ở đây khác: retention được giải quyết bằng replay tường minh, nên optimizer chỉ cần "theo kịp". Thí nghiệm quan trọng: **β₂ thấp có làm tăng quên khi KHÔNG có replay không?** Nếu có, đó là một tương tác đẹp giữa P3 và P4 của hướng A: optimizer nhanh quên ↔ replay bù lại.
- **3DGS-LM, preconditioner bậc hai:** thay vì sửa Adam, dùng đường chéo Gauss-Newton tính từ frame hiện tại — không có trạng thái cũ. Đây là một baseline lý thuyết tự nhiên.

## C.4 Việc cần làm (theo thứ tự ưu tiên)

Toàn bộ tab C làm trên laptop 6 GB (4 cảnh dev, chuỗi ngắn; notebook đồ chơi chạy CPU) — không cần GPU thuê. Kết quả cần chuyển giao sang GPU khác chỉ là quy tắc chọn β và lr; quy tắc này không được phụ thuộc thời gian tuyệt đối (dùng horizon theo frame và K, không theo ms).

- [x] **Thí nghiệm tương tác β₂ × replay (có/không)**, K=2 và K=10, 1 seed (C.1b)
- [x] Bài toán đồ chơi `experiments/analyze/adam_streaming_toy.py` (C.1b, mục 5)
- [x] Lặp lại lưới với 3 seed + quét lr ×0.25…×2 (C.1c)
- [x] Kiểm tra cấu hình (0.5, 0.999) + lr ×0.5 (`k2_jr2b`, 640×480, 2 seed; `experiments/launch/run_newopt_eval_640.sh`): **test 11 cảnh** 25.17 vs 24.84 dB của cấu hình hiện tại (+0.33, thắng 9/11, tệ nhất replica\_room2 −0.88), vs hệ gốc +6.29 (tệ nhất +1.26); **fresh 5 cửa sổ TUM** 19.85 vs 19.94 (−0.09, thắng 2/5, tệ nhất fr1\_room −0.69), vs hệ gốc +2.80. Thời gian 59 so với 67 ms/frame (hệ gốc 72) — có thể do ít Gaussian hơn, cần kiểm tra. Kết luận: không kém trên trung bình, lợi nhỏ trên Replica, trung tính trên TUM fresh. Nếu đổi thì trình bày là *đơn giản hóa không mất chất lượng* (β₂ gần mặc định, bỏ một tham số đã tune), không phải cải thiện.
- [ ] Quét β₁ ∈ {0, 0.3, 0.5, 0.7} × β₂ ∈ {0.8, 0.95, 0.999}, kiểm tra ranh giới β₁ < √β₂; đo cosine c giữa gradient hai frame liên tiếp (C-H2)
- [ ] Tìm và kiểm tra trích dẫn cho điều kiện β₁ < √β₂
- [ ] Bổ sung log per-step: |g|, v̂, m̂, cosine giữa gradient liên tiếp, theo nhóm Gaussian (mới / trưởng thành / quay lại)
- [ ] Bài toán đồ chơi: quadratic trôi + gradient **răng cưa** (tăng ở đầu frame, giảm trong frame), mô phỏng Adam với các β → tái hiện ngưỡng β₂\* ≈ q² và xem nó dịch thế nào khi có chu kỳ (vài trang notebook, chạy CPU)
- [ ] Ước lượng q, c trên 4 cảnh dev (chia cửa sổ cho C-H2); quét β₂ lưới mịn, β₁; kiểm tra C-H1, C-H2
- [ ] Chỉ khi phương pháp cuối dùng selective Adam: cài reset theo Gaussian; kiểm tra C-H3 trên chuỗi có revisit
- [ ] Viết mục 5.1 của bài A (\~0.5 trang) + phụ lục chứng minh

**Tiêu chí thành công (cập nhật sau C.1b):** quy tắc "β₁ nhỏ, β₁ < √β₂, β₂ theo horizon" cho chất lượng trong 0.3 dB so với tune tay trên dev với 3 seed, và vùng sụp đo được trùng với β₁ ≥ √β₂. C-H1 (β₂\* = q²) đã không được ủng hộ — không đưa vào bài trừ khi đo đạc mới đảo lại; giữ phần thực nghiệm, không ép lý thuyết.
