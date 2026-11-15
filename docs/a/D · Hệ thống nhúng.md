# Hướng D — Hệ thống real-time trên thiết bị nhúng (RA-L)

## D.1 Mục tiêu và claim

**Claim:** *"Một hệ GS-SLAM RGB-D đầy đủ (tracking, loop closure, mapping) trên Jetson Orin: tracking ≥ 30 Hz, mapping trên keyframe với latency p95 bị chặn theo ngân sách, tự thích nghi khi đổi chế độ nguồn hoặc bị throttle nhiệt, và cho map chất lượng gần bản desktop."*

**Về con số tần số:** bản trước đặt "≥ 15 Hz toàn hệ". Hiện mapper mất 46–67 ms/frame ở 320×240–640×480 trên RTX 4050 laptop, và Orin chậm hơn nhiều lần, nên 15 Hz mapping mỗi frame gần như chắc chắn không đạt. Tách claim: tracking theo frame, mapping theo keyframe. Con số mục tiêu cho mapping chỉ chốt sau khi đo cost model trên Orin (D-P1).

**Venue:** RA-L (nộp liên tục, có tuỳ chọn trình bày tại ICRA/IROS). Hạn IROS 2027 (1–2/3/2027) trùng giai đoạn nước rút của ICCV nên không khuyến nghị; mục tiêu thực tế là RA-L khoảng 08–09/2027 với tuỳ chọn ICRA 2028.

**Khác với A thế nào (tránh dual submission):** A là phương pháp + phân tích trên GPU desktop/laptop với các hệ host có sẵn. D là *hệ thống*: phần cứng nhúng, ROS 2, bảo đảm latency p95, năng lượng, loop closure trên robot thật, dữ liệu tự thu. D trích dẫn A và dùng A như một thành phần.

**Điều kiện tiên quyết:** có Jetson AGX Orin (32/64 GB) và một camera RGB-D; lý tưởng có robot di động. Không có phần cứng thì hướng này không khả thi. **Hạn chót xác nhận: 31/12/2026** — nếu đến lúc đó chưa có Orin thì gác D lại.

**Xung đột lịch:** D (03–08/2027) trùng với B (03–05/2027) và rebuttal ICCV. Một người không làm song song được; B được ưu tiên (xem tab B). D chỉ bắt đầu khi B đã nộp hoặc bị gác.

## D.2 Kiến trúc

Sáu thành phần, chia theo CPU/GPU:

| # | Thành phần | Chạy trên | Vào | Ra |
| --- | --- | --- | --- | --- |
| 1 | Driver camera RGB-D (ROS 2 node) | CPU | cảm biến | ảnh RGB + depth có timestamp |
| 2 | Tracker (ORB-SLAM3 RGB-D hoặc GS-ICP) | CPU | (1) | pose mỗi frame, quyết định keyframe |
| 3 | Loop closure + pose graph | CPU | keyframe từ (2) | pose keyframe đã sửa → (4) qua `on_poses_updated` |
| 4 | Mapping backend (hướng A: joint replay + optimizer streaming) | GPU | keyframe + pose từ (2), (3); ngân sách T từ (5) | map Gaussian |
| 5 | Bộ giám sát ngân sách | CPU | latency đo của (4), chế độ nguồn `nvpmodel`, nhiệt độ | ngân sách T cho (4) (bám p95) |
| 6 | Quản lý bộ nhớ / submap + xuất map | CPU ↔ đĩa | map từ (4) | đẩy submap xa ra CPU/đĩa, kéo về khi revisit; PLY cho đánh giá |

Tracker và loop closure chạy trên CPU để GPU dành cho mapping; bộ giám sát đưa ngân sách T cho backend theo latency đo được và chế độ nguồn hiện tại.

## D.3 Các vấn đề kỹ thuật và cách giải quyết

| # | Vấn đề | Cách làm | Tiêu chí đạt |
| --- | --- | --- | --- |
| D-P1 | Port lên Jetson: gsplat cần build cho aarch64 và kiến trúc sm\_87; PyTorch phải đúng bản JetPack; bộ nhớ thống nhất CPU–GPU | Build từ source trong container JetPack; chạy `calibrate_gpu.py` của A để có `gpu_profile.json` cho Orin (không tune tay); thử tham số SH và ảnh replay ở FP16 | Pipeline chạy đúng, output khớp desktop trong 0.2 dB |
| D-P2 | Tracker nhanh: tracker photometric của MonoGS (100 iteration) quá chậm cho Orin | Dùng ORB-SLAM3 RGB-D hoặc GS-ICP trên CPU; tách tiến trình qua ROS 2; xử lý độ trễ pose (mapping chờ pose của keyframe) | Tracking ≥ 30 Hz, ATE ngang bản desktop |
| D-P3 | Loop closure làm pose keyframe đổi, map Gaussian lệch | Neo Gaussian vào keyframe sinh ra nó; khi pose sửa, biến đổi Gaussian theo keyframe neo (kiểu submap của LoopSplat); replay dùng pose mới qua `on_poses_updated`. Đây gần như là xây lại LoopSplat — nếu A-P5 đã tích hợp LoopSplat thì tái dùng phần đó thay vì tự viết | Không có "bóng ma" sau loop; PSNR held-out sau loop không giảm |
| D-P4 | Bảo đảm latency p95, không chỉ trung bình; Orin có chế độ nguồn 15/30/50 W và throttle nhiệt | Controller bám p95 (điều khiển theo phân vị, không theo EMA trung bình); thử nghiệm đổi `nvpmodel` giữa chuỗi — đây là demo mạnh nhất của bài | p95 ≤ 1.1 × T trong mọi chế độ nguồn; hồi phục trong ≤ 10 frame sau khi đổi chế độ |
| D-P5 | Map tăng vô hạn trên chuỗi dài, bộ nhớ có hạn | Giới hạn Gaussian hoạt động theo tầm nhìn; chuyển submap xa sang CPU/đĩa; replay nén nửa độ phân giải | Chạy 30 phút liên tục không tràn bộ nhớ |
| D-P6 | Đánh giá thuyết phục reviewer robotics | Replica/TUM/ScanNet chạy trên Orin + 5–6 chuỗi tự thu bằng robot (có view held-out); metric: FPS, p50/p95 latency, J/frame (tegrastats), PSNR held-out, ATE; baseline trên cùng Orin: RTG-SLAM, GS-ICP SLAM, Photo-SLAM/CaRtGS, EliGSiR | Bảng so sánh trên cùng thiết bị; video robot thật |

## D.4 Việc cần làm (03–08/2027)

- [ ] Xác nhận phần cứng (Jetson AGX Orin, camera, robot) trước 31/12/2026; không có thì gác D
- [ ] Tháng 3: port gsplat + pipeline lên Orin, đo cost model
- [ ] Tháng 4: gói ROS 2 (node tracker, node backend, node giám sát); tích hợp ORB-SLAM3
- [ ] Tháng 5: loop closure + neo Gaussian theo keyframe; controller p95
- [ ] Tháng 6: thu dữ liệu robot (trong nhà, hành lang, phòng lab), chia held-out
- [ ] Tháng 7: chạy baseline trên Orin, thí nghiệm đổi chế độ nguồn, chạy 30 phút
- [ ] Tháng 8: viết RA-L (8 trang), video, phát hành mã ROS 2
