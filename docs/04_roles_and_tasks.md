# 04 — Roles & tasks

Mỗi vai có **Owner** chịu trách nhiệm từ code đến thực nghiệm, kiểm thử, báo cáo và bàn giao. Cả bốn đều phải hiểu toàn bộ pipeline. Reviewer theo cặp R1 ↔ R3 và R2 ↔ R4; khi sửa phần dùng chung cần thêm người sử dụng liên quan review. Mỗi checkbox là một task có thể chuyển thành GitHub Issue; gán owner, reviewer, milestone tuần và label vai trò. Board: To do / In progress / Review / Done.

Không giao toàn bộ tiền xử lý cho một người rồi chờ. Trong 1–2 ngày đầu cả nhóm chốt protocol và interface, R2/R3 xây dựng phần dùng chung song song; mọi người có thể dùng cùng dữ liệu nguồn hoặc fixture nhỏ để phát triển. Chưa có task nào được đánh dấu hoàn thành.

## Cân bằng khối lượng (v1.0)

| Role | Nhiệm vụ chính | Kiêm nhiệm | Tổng giờ dự kiến / 4 tuần |
|---|---|---|---:|
| R1 | Content-based (Cosine, Jaccard) | PM, baseline, tổng hợp benchmark và báo cáo | 36–44 |
| R2 | User-based CF (Pearson, Cosine) | Dataset, EDA, tiền xử lý | 35–43 |
| R3 | Clustering (K-means, Ward) | Evaluator, runner và kiểm chứng metric | 36–44 |
| R4 | Association Rules (Apriori, FP-Growth) | Demo Streamlit đọc CSV tối giản | 36–44 |

Mục tiêu khoảng 9–11 giờ/người/tuần, giả định trình độ Python tương đương và dùng thư viện sẵn có. Đây là ngân sách ước lượng, không phải số giờ đã đo hoặc cam kết bằng nhau. R2/R3 có tải cao hơn ở đầu kỳ, R1/R4 ở cuối kỳ. Cuối mỗi tuần, cả nhóm đối chiếu thời gian thực tế và blocker trong contribution log; nếu quá tải, giảm phần tùy chọn hoặc chia việc hỗ trợ qua Issue. Không chuyển ownership thuật toán nếu chưa thống nhất. Mỗi người tự viết Methods & Results và chuẩn bị slide phần mình; R1 chỉ tổng hợp, không viết thay. Tất cả tự xây dựng đặc trưng, cài đặt phương pháp, kiểm thử, chọn tham số và chạy thực nghiệm. R4 dành khoảng 6–8 giờ trong ngân sách trên cho demo; nếu vượt, giảm tab phụ trước khi chuyển việc.

## R1 — Content-based + Project Manager + Benchmark

**Owner:** ______ · **Reviewer:** R3

### Tuần 1 — chuẩn bị
- [ ] Khởi tạo repo, board, Issues, milestone; mời thành viên, chốt owner và reviewer.
- [ ] Cùng nhóm duyệt protocol, config, schema fixture; ghi quyết định kickoff.
- [ ] Đọc dữ liệu phim; mã hóa multi-hot thể loại; xử lý genre thiếu.
- [ ] Viết baseline popularity bản cơ bản và test tie-break/candidate; bàn giao cho R3 cuối tuần 1.

### Tuần 2 — mô hình
- [ ] Cài Cosine và Jaccard; viết content recommender theo interface chung.
- [ ] Phối hợp R3 kiểm tra baseline trong wrapper fallback với dữ liệu v1; tạo script tổng hợp benchmark trên CSV fixture theo schema chung.
- [ ] Kiểm thử vector rỗng, user không có phim thích và phim đã đánh giá.

### Tuần 3 — thực nghiệm
- [ ] Chạy validation grid, khóa biến thể; chạy test sau khi protocol được duyệt.
- [ ] Phân tích ví dụ gợi ý, điểm mạnh/yếu của nội dung chỉ có genre; chuẩn bị F1 cùng R2.
- [ ] Nhận CSV của từng role khi có; tổng hợp benchmark 4 phương pháp + baseline; kiểm tra split/cohort hash, config, n_users và nguồn artifact. Phân tích RQ2 theo lịch sử ngắn/dài, ghi n và hạn chế; không chờ đủ kết quả để viết script.

### Tuần 4 — bàn giao
- [ ] Nộp CSV, run.json, tests, Methods & Results, hướng dẫn chạy.
- [ ] Hoàn thiện bảng benchmark và F4/F5; nếu đo runtime so sánh trực tiếp, dùng cùng máy/cấu hình hoặc ghi rõ không so sánh được. R3 review metric và số liệu.
- [ ] Review PR, tổng hợp báo cáo/slide từ bốn bản nháp; kiểm tra số liệu và đóng góp; chốt deadline thật.

**Đầu ra:** `src/recsys/content.py`, `src/recsys/common/baseline.py`, `scripts/01_run_content.py`, `tests/test_content.py`, `tests/test_baseline.py`, `results/content/`, `results/popularity/`, `reports/r1_content.md`, `reports/contribution_log.md`, `scripts/05_benchmark.py`, `results/benchmark.csv`, `figures/F4*`, `figures/F5*`, `reports/benchmark.md`.

**Nghiệm thu:** hai độ tương tự được kiểm thử; baseline chung chạy; kết quả đủ cohort, schema hợp lệ, có so sánh validation và giải thích hạn chế; benchmark đủ 5 phương pháp cùng cohort (nếu thiếu, ghi rõ blocker, không điền giả); R3 xác nhận số liệu. Reviewer xác nhận.

## R2 — User-based Collaborative Filtering + Dataset

**Owner:** ______ · **Reviewer:** R4

### Tuần 1 — chuẩn bị
- [ ] Tải MovieLens, kiểm tra schema và hash, tạo fixture chung cùng R3.
- [ ] Viết `00_prepare_data.py`, xử lý dữ liệu, chia train/validation/test theo protocol; phát hành `data v1` và manifest.
- [ ] EDA: phân phối rating, số lượt/user/item, sparsity; ghi log loại dữ liệu.

### Tuần 2 — mô hình
- [ ] Tạo ma trận rating thưa; tìm tập phim cùng đánh giá giữa hai user.
- [ ] Cài Pearson/Cosine, top-N láng giềng và score dự đoán; không dùng rating holdout.
- [ ] Tests cho overlap ít, similarity không xác định, láng giềng không có rating ứng viên; bàn giao runner riêng.

### Tuần 3 — thực nghiệm
- [ ] Chạy grid similarity × số láng giềng trên validation; khóa tham số và chạy test.
- [ ] Phân tích độ thưa, fallback, ảnh hưởng số lượt đánh giá; hoàn thiện F1; cung cấp JSON thống kê và hình cho demo.

### Tuần 4 — bàn giao
- [ ] Nộp đầy đủ artifact theo protocol, Methods & Results, lệnh tái lập.
- [ ] Đối chiếu manifest và split hash với các role; review R4 theo phân công.

**Đầu ra:** `scripts/00_prepare_data.py`, `src/recsys/common/data.py`, `data/processed/v1/manifest.json` (local), `results/data_summary.json`, `reports/data_eda.md`, `src/recsys/user_cf.py`, `scripts/02_run_user_cf.py`, `tests/test_data.py`, `tests/test_user_cf.py`, `results/user_cf/`, `reports/r2_user_cf.md`.

**Nghiệm thu:** dữ liệu tái tạo được, không overlap split; CF trả đúng ứng viên; không điền rating thiếu bằng 0; có đối chiếu Pearson/Cosine và log trường hợp fallback.

## R3 — Clustering + Evaluation

**Owner:** ______ · **Reviewer:** R1

### Tuần 1 — chuẩn bị
- [ ] Cùng R2 chốt fixture và split contract; viết candidate/cohort builder, metric và wrapper gọi baseline (có stub lúc R1 chưa xong).
- [ ] Test metric tính tay, filter seen items và fallback; cung cấp ví dụ CSV/schema cho các role.
- [ ] Xây dựng vector sở thích theo tỷ lệ thể loại phim thích; xử lý vector rỗng.

### Tuần 2 — mô hình
- [ ] Fit K-means và Agglomerative/Ward; gợi ý theo mức phổ biến trong cụm.
- [ ] Tạo Elbow, Silhouette, profile cụm; không buộc dữ liệu có phân cụm rõ.
- [ ] Hoàn thành `common/evaluation.py` và runner; kiểm tra các module dùng chung, không sửa metric riêng.

### Tuần 3 — thực nghiệm
- [ ] Chạy grid số cụm trên validation; khóa mô hình, chạy test; lưu F2 và bảng kích thước cụm.
- [ ] Kiểm chứng evaluator với dữ liệu thật; xuất ví dụ per-user metrics và xác nhận schema, cohort/hash để R1 tổng hợp. Hỗ trợ xử lý lỗi metric chung, không chịu trách nhiệm thu gom kết quả hoặc vẽ F4/F5.

### Tuần 4 — bàn giao
- [ ] Nộp artifacts phân cụm, F2 và Methods & Results; tài liệu hướng dẫn evaluator/runner.
- [ ] Review benchmark do R1 tổng hợp: đối chiếu metric tính tay hoặc tính lại từ predictions, kiểm tra cùng cohort, hash và không trộn validation/test. Không viết lại báo cáo benchmark.

**Đầu ra:** `src/recsys/common/evaluation.py`, `src/recsys/common/runner.py`, `src/recsys/clustering.py`, `scripts/03_run_clustering.py`, `tests/test_evaluation.py`, `tests/test_clustering.py`, `results/clustering/`, `figures/F2*`, `reports/r3_clustering.md`, `reports/evaluation_review.md`.

**Nghiệm thu:** hai thuật toán phân cụm, kiểm thử metric, hình/profile thực tế; evaluator dùng chung có test và hướng dẫn; review benchmark cùng cohort, không trộn validation với test.

## R4 — Association Rules + Demo

**Owner:** ______ · **Reviewer:** R2

### Tuần 1 — chuẩn bị
- [ ] Tạo transactions từ lịch sử fit, mỗi user một tập phim rating ≥ 4; giữ giao dịch rỗng.
- [ ] Kiểm tra sparsity, chọn phim phổ biến từ fit; thử Apriori/FP-Growth trên fixture, tính tay support/confidence/lift.
- [ ] Tạo `app.py` Streamlit tối giản đọc CSV fixture tại `tests/fixtures/demo/`, gắn nhãn synthetic; dựng tab Gợi ý/So sánh bằng dữ liệu mẫu, không chờ mô hình khác.

### Tuần 2 — mô hình
- [ ] Khai phá tập mục phổ biến bằng Apriori và FP-Growth; giới hạn max_len; sinh luật có consequent một phim.
- [ ] Gợi ý bằng luật phù hợp lịch sử user; score max confidence; wrapper bổ sung fallback.
- [ ] Tests hai miner khớp tập mục/luật, lọc seen items và tình huống không có luật.

### Tuần 3 — thực nghiệm
- [ ] Chạy validation grid; ghi runtime, số itemset, luật và coverage; khóa tham số và chạy test.
- [ ] Vẽ F3; phân tích luật có ý nghĩa và trường hợp support thấp; nêu hạn chế không suy diễn nhân quả.
- [ ] Hoàn thiện tab Gợi ý và So sánh theo protocol §8; thêm Tổng quan/Khai phá bằng artifact có sẵn nếu đủ thời gian. Chọn userId, phương pháp, K; hiển thị title, rank và source. Không gọi mô hình live.

### Tuần 4 — bàn giao
- [ ] Nộp kết quả, tests, Methods & Results, hướng dẫn demo.
- [ ] Smoke test demo với cả 5 phương pháp khi có CSV thật; báo rõ nếu thiếu artifact. Gửi R1 ví dụ luật/gợi ý để làm F5; R1 chịu trách nhiệm hình. Chạy local bằng `streamlit run app.py`, kiểm tra thiếu file và chế độ fixture tách biệt. Không bắt buộc deploy, API hay giải thích chi tiết của mọi mô hình.

**Đầu ra:** `src/recsys/association.py`, `scripts/04_run_association.py`, `tests/test_association.py`, `results/association/`, `results/association/mining_grid.csv`, `figures/F3*`, `reports/r4_association.md`, `app.py`, `tests/fixtures/demo/`, `reports/demo_handoff.md` (lệnh chạy, nguồn artifact, smoke test và giới hạn).

**Nghiệm thu:** Apriori/FP-Growth dùng chung dữ liệu/ngưỡng và đối chiếu đầu ra; ghi tỷ lệ fallback; demo Streamlit local đọc CSV thật, hiển thị Top-K và fallback, so sánh benchmark; có hướng dẫn chạy, xử lý thiếu artifact và không trộn fixture với kết quả thật.

## Ma trận phụ thuộc & handoff

```text
Ngày 1–2: cả nhóm chốt protocol + fixture + contract
                    │
     ┌──────────────┼──────────────┬──────────────┐
     R1 Content     R2 User CF     R3 Clustering  R4 Rules
     + baseline     + data v1      + evaluator    + demo stub
     └──────────────┴──────────────┴──────────────┘
          Mỗi role tự chạy và bàn giao artifacts
                    │
          R1 benchmark/report + R4 Streamlit + R3 metric review
```

| Phụ thuộc | Owner cung cấp | Hạn mục tiêu | Nếu trễ |
|---|---|---|---|
| Contract/fixture | Cả nhóm (R2/R3 điều phối) | Ngày 2 | Dùng fixture synthetic theo schema |
| Data v1 | R2 | Ngày 3 | Tải nguồn riêng, chỉ dùng để phát triển; không benchmark chính thức |
| Baseline/wrapper/metric | R1/R3 | Cuối tuần 1 | Module riêng chạy với stub, không dùng số đo stub cho báo cáo |
| CSV kết quả chuẩn | R1–R4 | Cuối tuần 3 | R1 tổng hợp phần có; R4 demo với CSV sẵn có, ghi thiếu rõ; không giả kết quả |
| Benchmark + F4/F5 | R1 (R3 review) | Đầu tuần 4 | Ưu tiên bảng metric chính; bỏ hình phụ nếu thiếu thời gian |
| App Streamlit | R4 | Tuần 4 | Giữ Gợi ý và So sánh; các tab khác chỉ đọc artifact sẵn có |

## Definition of Done (mọi Issue)

- [ ] Code/tài liệu commit đúng thư mục, PR liên kết Issue; có ít nhất một reviewer khác owner.
- [ ] Lệnh chạy lại được từ repo, test liên quan pass; ghi config/version/hash và giới hạn.
- [ ] Nếu là thực nghiệm: artifact thật, cùng schema; không chứa test leakage, không có dữ liệu giả trong report.
- [ ] Cập nhật checklist, contribution log, chuyển Done sau review.

## Phân bổ thuyết trình (dự kiến, chưa có yêu cầu chính thức)

Mỗi người trình bày phương pháp và kết quả riêng; R1 mở đầu, giải thích benchmark và kết luận; R3 trình bày metric/kiểm chứng cùng phần phân cụm. Chia thời lượng sau khi biết quy định của giảng viên. Tất cả cùng viết báo cáo và chuẩn bị hỏi đáp.
