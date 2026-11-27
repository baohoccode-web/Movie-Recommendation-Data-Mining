# 03 — Analysis protocol

**Bản v1.0 — kế hoạch bàn giao, chờ nhóm duyệt tại kickoff.** Sau kickoff, các quyết định chung trở thành bắt buộc. Tham số số học ở [`configs/config.yaml`](../configs/config.yaml). Thay đổi qua Issue + review + changelog; không thay riêng một module để có kết quả đẹp hơn.

## 1. Bài toán và split

Top-K recommendation offline cho người dùng đã có lịch sử rating (warm-start). Phim relevant = rating ≥ 4.0. Phim rating thấp vẫn là phim đã đánh giá, không được gợi ý lại. Không xem phim không có rating là negative thật.

Với mỗi user, sắp xếp tăng dần theo `(timestamp, movieId)` sau làm sạch. Với n rating, lấy `floor(0.70*n)` dòng đầu vào train, từ đó đến `floor(0.85*n)` vào validation, phần còn lại vào test. User có dưới 3 rating sau làm sạch bị loại trước split và được log. Đây là mô phỏng giữ lại các đánh giá về sau của từng user, **không phải** dự báo theo một mốc thời gian toàn hệ thống; có thể có lịch sử của user khác muộn hơn test của user đang xét. Cần ghi giới hạn này trong báo cáo.

| Giai đoạn | Fit | Ground truth |
|---|---|---|
| Chọn tham số | train | validation |
| Đánh giá cuối | train + validation (refit với tham số đã khóa) | test |

Không xem kết quả test để chọn thuật toán/tham số, lọc cohort hay đổi ngưỡng. Cohort test được xác định tự động theo quy tắc cố định ở §2, không theo kết quả mô hình. EDA dùng để thiết kế mô hình chỉ dựa trên train. Các tham số được chọn bằng macro Recall@10 trên validation; hòa điểm chọn cấu hình đơn giản hơn, sau đó theo thứ tự grid đã ghi. Mỗi role lưu bảng toàn bộ grid và cấu hình thắng; chỉ chạy test chính thức sau khi cả nhóm khóa config.

## 2. Candidate set và cohort

Cho mỗi giai đoạn, tập phim ứng viên chung của user = tất cả movieId xuất hiện trong fit, trừ mọi phim user đã đánh giá trong fit. Ground truth `G_u` = phim relevant trong holdout giao với candidate set. Cohort chung = user có lịch sử fit, ít nhất một phim trong G_u và ít nhất 10 ứng viên. Danh sách do module chung xuất, độc lập mô hình. Báo cáo số user được tính và số phim relevant không nằm trong catalog fit; không được loại riêng user vì mô hình dự đoán kém.

Tất cả mô hình trả về Top-10 duy nhất, lấy 5 vị trí đầu để đánh giá Top-5; không lặp, không chứa phim đã đánh giá, thứ tự score giảm dần; hòa điểm theo movieId tăng dần trong phần model. Nếu thuật toán không đủ phim, bổ sung từ baseline popularity chưa nằm trong danh sách. Ghi `source=model` hoặc `source=fallback`; báo cáo tỷ lệ fallback và độ bao phủ trước fallback. Nếu không có luật/người tương đồng/đặc trưng thì fallback toàn bộ, không bỏ user. Baseline có `source=model` cho mọi vị trí (không tự fallback).

## 3. Baseline chung

`popularity`: xếp phim theo số lượt rating ≥ 4 trong fit giảm dần, hòa điểm theo movieId tăng dần. R1 hiện thực; mọi module tái sử dụng đúng logic. Baseline dùng cùng candidate set và cohort. Không dùng số rating validation/test để tính popularity trong giai đoạn chọn tham số.

## 4. Mô hình bắt buộc

| ID | Phương pháp | Thiết kế đề xuất |
|---|---|---|
| content | Content-based | Multi-hot thể loại; tính điểm ứng viên bằng trung bình độ tương tự với các phim user thích trong fit; so sánh Cosine và Jaccard. Vector 0 cho thể loại thiếu; chỉ trả ứng viên có score dương; không có phim thích hoặc vector hợp lệ → fallback. |
| user_cf | User-based CF | Ma trận rating thưa; Pearson/Cosine trên tập phim cùng đánh giá (không điền rating thiếu bằng 0); tối thiểu 3 phim chung; chỉ láng giềng similarity dương. Dự đoán score theo trung bình có trọng số similarity của rating láng giềng cho từng phim; chọn top-N láng giềng toàn user, không đủ → fallback. |
| clustering | Clustering-based | Vector tỷ lệ phim yêu thích theo thể loại: mỗi phim yêu thích đóng góp đều tổng trọng số 1 cho các thể loại của nó, chuẩn hóa vector theo tổng trọng số. Không có genre hợp lệ → vector 0 và fallback. Fit K-means và Agglomerative (Ward/Euclidean) trên vector khác 0. Điểm phim = số user trong cùng cụm thích phim (chỉ fit); phim không có điểm dương → fallback. |
| association | Association rules | Một giao dịch là tập phim rating ≥ 4 của mỗi user trong fit. Chọn top-N phim theo thứ tự baseline popularity từ fit để tránh bùng nổ tập mục; vẫn giữ giao dịch rỗng trong mẫu số support; không loại các hàng all-False khi tạo ma trận giao dịch. Apriori và FP-Growth cùng transaction, minsup, minconf, lift > 1, max_len. Luật có vế phải một phim; antecedent ⊆ tập phim user thích; ứng viên chưa đánh giá. Score lấy max confidence của các luật phù hợp cho từng phim; hòa score theo movieId. |

Mỗi role so sánh biến thể trên validation, chọn một phương pháp đại diện cho benchmark chính. Với cùng giao thức, baseline không có grid cần tối ưu. R4 so sánh thời gian khai phá Apriori/FP-Growth; hai thuật toán chính xác phải cho cùng tập mục và luật khi cấu hình giống nhau (cho phép sai số float). Không coi FP-Growth là một mô hình gợi ý khác về bản chất. Nếu triển khai thư viện có giới hạn `max_len` khác, lọc đầu ra nhất quán và ghi rõ khi đo thời gian.

R3 chọn k bằng validation Recall@10 cho mô hình gợi ý, đồng thời trình bày Elbow (K-means), Silhouette, số lượng/đặc trưng cụm. Không buộc dữ liệu có cụm rõ. PCA 2D chỉ dùng minh họa nếu cần; nếu dùng để fit phải fit trên dữ liệu fit và ghi config.

## 5. Metric và phân tích

K = 5, 10. Với `L_u` là K phim gợi ý và `h_u = |L_u ∩ G_u|`:

- Precision@K = h_u / K.
- Recall@K = h_u / |G_u|.
- HitRate@K = 1 nếu h_u > 0, ngược lại 0.
- NDCG@K (tùy chọn): DCG với relevance nhị phân chia IDCG của min(K, |G_u|) phim relevant đầu danh sách.

Macro-average trên cùng cohort. Các metric ở K=5 lấy đúng 5 vị trí đầu từ danh sách Top-10, không chạy lại thuật toán. Primary metric: Recall@10. Ghi thêm catalog coverage = số phim khác nhau được gợi ý / số phim trong catalog fit; fallback rate = số vị trí fallback / tổng vị trí; raw user coverage = tỷ lệ user có ít nhất một gợi ý không fallback. Đo thời gian fit (gồm xây dựng đặc trưng riêng) và recommend toàn cohort, không tính tải file/dùng chung split/metric; ghi cấu hình máy, số luồng và phiên bản thư viện. Nếu khác máy, không kết luận so sánh tốc độ trực tiếp; ưu tiên benchmark chung trên một máy.

RQ2: chia theo số rating fit ≤ 50 và > 50 (ngưỡng dự kiến), cùng cohort, ghi n từng nhóm; không gán nhóm ít rating thành cold-start thật. RQ3: bảng top genres theo cụm, ví dụ luật có support/confidence/lift và số lần xuất hiện; diễn giải liên hệ, không kết luận nhân quả. Không bắt buộc kiểm định thống kê; nếu thêm paired bootstrap thì resample theo user, dùng seed chung và mô tả exploratory.

## 6. Interface và artifact

Mỗi module cung cấp class `Recommender` (tên class có thể khác, wrapper chung bắt buộc):

```python
model.fit(fit_ratings, movies, config)
items = model.recommend(user_id, candidates, top_k=10)
# items: list[(movie_id, score)] theo thứ tự; chưa fallback
```

Wrapper `common` kiểm tra candidate, deduplicate có log, bổ sung baseline và ghi CSV. Module không đọc test/validation trực tiếp trong fit/recommend; runner quản lý holdout và metric.

| Artifact | Schema/ yêu cầu |
|---|---|
| `results/<model>/validation_grid.csv` | config_id, recall_at_10, precision_at_10, hit_rate_at_10, raw_user_coverage, fit_seconds |
| `results/<model>/predictions.csv` | model, split, userId, rank, movieId, score, source; score là score nội bộ, không so sánh giữa mô hình |
| `results/<model>/per_user_metrics.csv` | model, split, userId, k, n_relevant, hits, precision, recall, hit_rate |
| `results/<model>/summary.csv` | model, split, k, n_users, precision, recall, hit_rate, catalog_coverage, fallback_rate, raw_user_coverage, fit_seconds, recommend_seconds |
| `results/<model>/run.json` | seed, protocol_version, config (gồm tham số đã chọn), dataset hash/version, hash từng split, hash cohort theo giai đoạn, commit, môi trường, thời gian, trạng thái |

`split` là `validation` hoặc `test`. Nếu lưu cả grid predictions thì dùng thư mục con config_id; bảng chính chỉ chứa cấu hình đã chọn. Score fallback dùng điểm popularity và `source=fallback`. Rank là thứ tự cuối (1–10 cho mỗi model/split/user), không sort lại chung hai loại score. `predictions.csv` có một dòng cho mỗi rank; Top-5 lấy rank ≤ 5. `summary.csv` và `per_user_metrics.csv` có dòng riêng cho mỗi K. Cohort hash tính trên danh sách userId tăng dần, UTF-8, mỗi ID một dòng kết thúc LF; R3 công bố quy tắc và kiểm thử. Các model có tham số riêng khác nhau nhưng phải khớp phần config giao thức dùng chung. Dữ liệu đầu ra mẫu fixture có nhãn `synthetic`, tuyệt đối không đưa vào bảng kết quả thật.

## 7. Tests, hình và quyền sở hữu

Phân quyền v1.0: R3 sở hữu evaluator/runner chung và kiểm chứng metric, cohort, provenance; R1 sở hữu script tổng hợp `scripts/05_benchmark.py`, `results/benchmark.csv`, phân tích RQ2, hình F4/F5 và tổng hợp báo cáo. Mỗi role xuất CSV theo §6, tự viết Methods & Results. Ngoài module luật kết hợp, R4 sở hữu app Streamlit đọc artifact theo §8; không yêu cầu inference live, backend hay deploy. R1 và R4 dùng fixture để phát triển script tổng hợp/demo trước khi có CSV thật; fixture không được đưa vào benchmark chính thức.

Tests chung: split không overlap, candidate lọc seen items, ground truth đúng, metric tính tay, fallback không trùng, cùng cohort giữa 5 phương pháp. Tests riêng: similarity với vector/tập rỗng; CF ít overlap; clustering user không có genre; luật kết hợp trên giao dịch nhỏ có support/lift tính tay và so khớp Apriori–FP-Growth.

| Hình | Owner |
|---|---|
| F1 — EDA rating/độ thưa và quy trình | R2 + R1 |
| F2 — phân cụm: Elbow/Silhouette, hồ sơ cụm | R3 |
| F3 — luật kết hợp và thời gian Apriori/FP-Growth | R4 |
| F4 — Recall/Precision/HitRate của 5 phương pháp | R1 (R3 review) |
| F5 — coverage/fallback và ví dụ gợi ý | R1 (R4 cung cấp ví dụ luật) |

Mọi hình phải có nguồn CSV thật, caption, số mẫu và tham số khi cần. Không điền trước số liệu.

## 8. Demo Streamlit

R4 chịu trách nhiệm `app.py` và smoke test, dùng ngân sách dự kiến 6–8 giờ trong tổng khối lượng của R4. Chạy local từ gốc repo bằng `streamlit run app.py`. App chỉ đọc artifact đã tính trước; không fit lại, không gọi `recommend` trực tiếp, không đăng nhập, không dùng API ngoài. Mục tiêu tối giản là tab Gợi ý và So sánh; Tổng quan và Khai phá dùng bảng/hình có sẵn, không làm lại phân tích của các role.

| Tab | Artifact đọc | Owner cung cấp |
|---|---|---|
| Tổng quan | `results/data_summary.json`, F1 nếu có | R2 (F1 cùng R1) |
| Gợi ý | `results/<model>/predictions.csv`, `data/processed/v1/movies.csv` | Mỗi role; R1 thêm popularity |
| So sánh | `results/benchmark.csv`, F4/F5 nếu có | R1; R3 review |
| Khai phá | F2, F3 và/hoặc bảng mô tả cụm/luật đã xuất | R3, R4 |

R1 xuất `results/benchmark.csv` theo các cột summary ở §6, thêm `dataset_version`, `protocol_version`, `cohort_hash`, và chỉ dùng dòng `split=test` trong demo chính. Không biến score nội bộ thành xác suất. Người dùng chọn userId trong cohort test, phương pháp (4 model + popularity) và K=5 hoặc 10; nối movieId với title, hiển thị rank và source. Không khẳng định phim chưa xem, chỉ là chưa đánh giá trong fit. Nếu thiếu kết quả, báo rõ tên model/artifact; không tạo số liệu thay thế. Các bảng và hình có nhãn split, version, và mẫu thực nghiệm nếu cần.

Chế độ phát triển: dùng fixture riêng tại `tests/fixtures/demo/`, có nhãn rõ **SYNTHETIC / DỮ LIỆU MẪU**; không đọc lẫn fixture với artifact thật. App mặc định dùng kết quả thật, không có artifact thì thông báo. Demo chỉ hỗ trợ user/cấu hình đã tính trước, không hỗ trợ cold-start. Smoke test tối thiểu: chọn user, đổi model/K, xử lý thiếu file, hiển thị fallback, đối chiếu rank/title với CSV thật. Nếu thiếu thời gian, chỉ giữ tab Gợi ý và So sánh; vẫn ưu tiên Streamlit local, CLI/notebook chỉ là phương án dự phòng nếu cả nhóm duyệt.

## Changelog

| Version | Nội dung | Trạng thái |
|---|---|---|
| v0.1 | Đề xuất split, candidate, metric, interface và grid | Bản nháp trước |
| v0.2 | Chuyển benchmark, RQ2, F4/F5 sang R1; R3 giữ evaluator/kiểm chứng; giới hạn demo R4. Không đổi split, metric, interface hay grid. | Bản nháp trước |
| v1.0 | Chốt demo Streamlit đọc artifact, đồng bộ quyền sở hữu, schema bàn giao và tiêu chí nghiệm thu; giữ giá trị split, metric, grid v0.2. | Kế hoạch bàn giao; chờ kickoff |
