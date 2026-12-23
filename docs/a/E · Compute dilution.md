# Hướng E — Cơ chế compute dilution

## E.1 Đánh giá trung thực

Không nên theo đuổi E như một bài độc lập ở venue hàng đầu. Mắt xích nhân quả đã được kiểm tra cẩn thận và kết quả như sau:

| Mắt xích | Kết quả | Trạng thái |
| --- | --- | --- |
| Growth → giảm mature-update coverage | −0.064 đến −0.131 trên 3 cảnh, CI không chứa 0 | Đã xác lập |
| Growth → tăng stale exposure | +0.040 đến +0.108 | Đã xác lập |
| Stale rescue → giảm stale exposure | giảm 0.23–0.55 | Đã xác lập |
| Stale rescue → tăng chất lượng fixed-view | +0.04 đến +0.85 dB | Đã xác lập (phụ thuộc cảnh) |
| Growth → mất chất lượng | +0.138 (TUM), −0.092 (Replica), −0.020 (sitting) dB | Không nhất quán |
| Rescue bù lại đúng phần mất do growth (mediation) | interaction −0.124, −0.119, +0.087 dB | **Thất bại** |

Ngoài ra, toàn bộ E được đo dưới "ngân sách mô hình hóa 15 ms" trong khi thời gian thật là 73–103 ms/frame, **trên lõi cũ (trước các tối ưu SSIM tách, covariance elementwise, dense path) và với Adam mặc định (0.9, 0.999)**. Bản thảo hiện tại đã cho thấy chế độ đó không còn phù hợp khi chuyển sang cập nhật mọi Gaussian mỗi bước với optimizer short-memory. Phụ lục phải ghi rõ cả hai điều kiện này để không ai so số của E với số của bài chính.

## E.2 Ba việc nên làm (tổng 1–2 tuần)

### E-1. Đóng gói thành một mục phụ lục của bài A

**Cách làm:** viết 1 trang "From modeled budgets to wall-clock: what compute dilution does and does not explain": bảng trên, một hình factorial growth × rescue, và kết luận rằng exposure điều khiển được nhưng không giải thích chất lượng — lý do để chuyển sang đo wall-clock. Reviewer đánh giá cao việc công bố giả thuyết bị bác bỏ có bằng chứng.

**Đầu ra:** mục phụ lục + result bundle đã có trong `results/legacy/phase14_generalization_postfix/mechanism_growth_starvation/`.

### E-2. Tái sử dụng tín hiệu staleness cho hướng A

Hạ tầng đo "bao lâu Gaussian chưa được cập nhật" (`src/core/state_store.py`, `src/mechanism/metrics.py`) có hai ứng dụng trực tiếp trong A:

1. **Chọn view replay (A-P4):** ưu tiên frame trong reservoir có tầm nhìn chứa nhiều Gaussian stale. Đây là phiên bản "rescue" hoạt động ở mức *view* thay vì mức *Gaussian* — hợp với chế độ cập nhật mọi Gaussian. Kết quả rescue cũ (+0.04 đến +0.85 dB fixed-view) gợi ý nó có thể hơn uniform. **Kỳ vọng thấp:** khi mọi Gaussian trong tầm nhìn đều được cập nhật, "stale" gần như trùng "lâu chưa thấy" / "xa pose hiện tại", mà lấy replay từ các frame xa pose nhất đã không thắng uniform (25.43/24.72 vs 25.44 dB). Chỉ thử một lần, giới hạn 2 ngày.
2. **Reset optimizer theo Gaussian (C-H3):** dùng "frame cập nhật cuối" để quyết định reset timestep khi Gaussian quay lại tầm nhìn. Chỉ có ý nghĩa nếu phương pháp cuối dùng selective Adam; với dense path mặc định thì moment đã tự decay (xem tab C).

**Tiêu chí:** nếu một trong hai thắng baseline trên test của A, staleness trở thành một thành phần của phương pháp chính; nếu không, ghi vào "what did not help".

### E-3. Dọn repo

- [ ] Đổi tên nhánh (ví dụ `research/wallclock-continual-mapping`) hoặc merge vào `main` với tag `iccv27-draft-v1`
- [~] (23/12/2026: đã gỡ các module không ai import; phần còn lại vẫn được `pipeline.py` dùng) Chuyển `src/utility/` (learned utility) và `src/control/growth_*` sang `research_archive/` hoặc đánh dấu legacy. **Cảnh báo:** `src/core/pipeline.py:47–48` import trực tiếp `src.utility.utility_features` và `src.utility.utility_predictor`; nhiều script trong `experiments/` và `scripts/` (ví dụ `scripts/run/run_demo.py`, `experiments/run/run_closed_loop_smoke.py`, `experiments/checks/benchmark_k_microsteps.py`) cũng import hai module này. Không di chuyển thẳng: trước hết đổi các import trong `pipeline.py` thành import lười (chỉ khi bật learned utility), chạy lại `run_retention.py` trên một cảnh dev để xác nhận output không đổi, rồi mới chuyển. Cách an toàn hơn là chỉ đánh dấu legacy trong docstring/README.
- [x] `docs/notes/direction_a_mechanism_research_plan.md` → đã thêm mục "Status (2026-11-12): closed"
- [ ] Tách `old_analysis.tex` khỏi `supp.tex` của bài mới (hiện `supp.tex:57` vẫn `\input{old_analysis.tex}`; làm khi viết lại bài ở P6, cùng lúc với phụ lục E-1)

## E.3 Khi nào nên mở lại E

Chỉ mở lại nếu cost model (A-P2) cho thấy với map rất lớn (hàng triệu Gaussian, scene cấp tòa nhà) thì chi phí phụ thuộc mạnh vào N và việc chọn tập con lại cần thiết. Khi đó dilution trở lại là vấn đề thật, và câu hỏi nghiên cứu đúng là: *chọn tập con theo tầm nhìn/staleness dưới ngân sách wall-clock* — có thể thành một phần của bài mở rộng tạp chí (TPAMI/IJCV) về mapping quy mô lớn.
