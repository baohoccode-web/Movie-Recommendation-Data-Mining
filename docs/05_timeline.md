# 05 — Timeline (4 tuần)

Kế hoạch v1.0. Ngày bắt đầu: ______ · Ngày nộp: ______ · Buổi bảo vệ: ______.

Dùng tuần tương đối đến khi giảng viên chốt ngày. Mỗi role có checklist chi tiết tại [04_roles_and_tasks.md](04_roles_and_tasks.md).

| Mốc | R1 Content + PM + Benchmark | R2 CF + Data | R3 Clustering + Eval | R4 Rules + Demo |
|---|---|---|---|---|
| Ngày 1–2 | Repo, kickoff, baseline contract | Schema, fixture, tải data | Metric contract, fixture | Transactions fixture, Streamlit contract |
| Tuần 1 | Content features, baseline | Data v1, EDA, bắt đầu CF | Evaluator, vectors | Thử miners, Streamlit stub |
| Tuần 2 | Cosine/Jaccard, tests, benchmark script trên fixture | Pearson/Cosine CF, tests | K-means/Ward, tests | Apriori/FP-Growth, tests |
| Tuần 3 | Grid, khóa config, test; nhận CSV, benchmark | Grid, khóa config, test | Grid, khóa config, test; kiểm chứng metric | Grid, khóa config, test; Streamlit đọc CSV |
| Tuần 4 | Benchmark, F4/F5, tổng hợp report, review | Bàn giao, kiểm tra dữ liệu | F2, bàn giao, review metric benchmark | Streamlit local, smoke test, bàn giao |

## Milestones / cổng nghiệm thu

- [ ] **M0 — Ngày 2:** owner, protocol, config, interface, fixture, lịch họp được chốt.
- [ ] **M1 — Cuối tuần 1:** data v1 + manifest, baseline và evaluator bản cơ bản chạy test; bốn role đã bắt đầu code riêng.
- [ ] **M2 — Cuối tuần 2:** bốn module chạy end-to-end trên train/validation; tests pass; chưa dùng test để tinh chỉnh.
- [ ] **M3 — Cuối tuần 3:** tất cả khóa config từ validation trước khi chạy test; CSV, log, hình riêng và nháp Methods & Results.
- [ ] **M4 — Tuần 4:** bảng benchmark do R1 tổng hợp, R3 đã kiểm chứng metric, demo Streamlit local của R4 hoạt động, báo cáo và slide duyệt; dành 2 ngày cuối làm dự phòng/tập bảo vệ.

## Mốc bàn giao cho demo

Ngày 2: chốt schema theo protocol §8. Cuối tuần 1: R4 có stub dùng fixture; R2/R3 công bố interface dữ liệu và metric. Cuối tuần 3: cả bốn bàn giao predictions và artifact riêng; R1 tổng hợp benchmark đầu tuần 4, R3 review. R4 thay fixture bằng artifact thật, kiểm tra local trước hai ngày dự phòng.

## Nhịp phối hợp

Họp ngắn 2 lần/tuần (15–20 phút): đã làm gì, tiếp theo làm gì, bị chặn ở đâu. Nếu blocker > 1 ngày, mở Issue ghi dependency và phương án tạm. Không đổi protocol qua chat riêng mà không ghi lại. Cuối mỗi tuần đối chiếu giờ thực tế và dự báo tải tuần tiếp theo; mục tiêu khoảng 9–11 giờ/người/tuần (ước lượng). Nếu có người quá tải, giảm grid/hình phụ hoặc mở Issue hỗ trợ, không giảm tiêu chí công bằng của benchmark.

## Giảm phạm vi khi thiếu thời gian

Ưu tiên đủ 4 phương pháp và benchmark công bằng. Có thể giảm grid, bỏ NDCG/kiểm định bổ sung, PCA và hình trang trí; giảm Streamlit còn hai tab Gợi ý và So sánh. Chỉ chuyển sang CLI/notebook nếu có blocker và cả nhóm duyệt. Không bỏ kiểm tra rò rỉ dữ liệu, baseline, metric chung hoặc log tham số. Nếu luật quá ít, giữ kết quả và fallback; thay ngưỡng phải dựa trên validation và ghi changelog. Nếu giảm phương pháp bắt buộc, cả nhóm phải duyệt và ghi rõ giới hạn.
