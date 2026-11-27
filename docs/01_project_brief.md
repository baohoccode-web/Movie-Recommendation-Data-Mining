# 01 — Project brief

**Đề tài:** So sánh các phương pháp khai phá dữ liệu trong gợi ý phim.

**Môn học:** Khai phá dữ liệu · **Nhóm:** 4 người · **Thời gian:** 4 tuần.

**Trạng thái:** Bản kế hoạch v1.0, dùng để bàn giao; chờ nhóm xác nhận Owner, deadline và protocol trong buổi kickoff. Chưa có kết quả thực nghiệm.

## 1. Bài toán

Dựa trên lịch sử đánh giá phim, gợi ý danh sách phim mà người dùng chưa đánh giá và có khả năng yêu thích. Mỗi thành viên xây dựng một phương pháp độc lập trên MovieLens; cuối kỳ so sánh chúng với nhau và với một baseline phổ biến.

## 2. Câu hỏi nghiên cứu

- **RQ1.** Trong bốn phương pháp, phương pháp nào cho chất lượng gợi ý Top-K tốt nhất trên cùng dữ liệu và protocol?
- **RQ2.** Sự khác biệt về độ chính xác, độ bao phủ gợi ý và thời gian xử lý là gì? Phương pháp nào phù hợp với người có ít lịch sử đánh giá?
- **RQ3.** Các cụm sở thích và luật kết hợp phát hiện được có thể diễn giải như thế nào? Chúng giúp giải thích kết quả gợi ý ra sao?

Không giả định trước một mô hình thắng; kết luận dựa trên kết quả đo được, kể cả khi baseline tốt hơn.

## 3. Phạm vi và kiến thức môn học

| Phương pháp | Kiến thức áp dụng | Owner |
|---|---|---|
| Content-based | Mã hóa nhị phân, Cosine, Jaccard | R1 |
| User-based collaborative filtering | Ma trận thưa, Pearson, Cosine, láng giềng tương đồng | R2 |
| Clustering-based | Euclidean, K-means, phân cụm phân cấp, Elbow, Silhouette | R3 |
| Association rule-based | Apriori, FP-Growth, Support, Confidence, Lift | R4 |

Cả nhóm áp dụng hiểu dữ liệu, tiền xử lý, thống kê và quy trình CRISP-DM. Các kỹ thuật Top-K recommendation và metric đánh giá gợi ý là phần ứng dụng bổ sung; không yêu cầu deep learning.

Cơ sở từ slide môn học: `Data-understanding-vi.pdf` (thống kê và CRISP-DM); `Data-preprocessing-and-preparation-vi.pdf` (làm sạch, biến đổi); `Distance-and-similarity_vi.pdf` (độ tương tự); `Data clustering_part1.pdf` và `Data clustering_part2.pdf` (thuật toán, kiểm định); `association-pattern-mining.pptx` (slide 10 về item là phim, slide 20 về ứng dụng gợi ý, phần đánh giá luật).

## 4. Deliverables

- Repository chạy lại được: dữ liệu có phiên bản/hash, cấu hình, scripts, tests và README.
- Bốn module gợi ý và một baseline; mỗi module có kết quả, biểu đồ, Methods/Results và hướng dẫn chạy.
- Bảng benchmark chung; phân tích ưu nhược điểm, lỗi, giới hạn và kết luận cho RQ1–RQ3.
- Báo cáo và slide; mỗi người có đóng góp chuyên môn và hiểu toàn bộ pipeline.
- Demo Streamlit chạy local, đọc kết quả có sẵn: bắt buộc Top-5/Top-10 theo user và phương pháp, so sánh benchmark; nếu đủ thời gian thêm tổng quan dữ liệu và minh họa phân cụm/luật kết hợp từ artifact có sẵn. Không yêu cầu inference live hoặc deploy.

Không làm website xem phim hoàn chỉnh, đăng nhập, backend, crawl phim, hệ thống production hoặc mô hình học sâu. Không bắt buộc kết hợp bốn thuật toán thành một mô hình.

## 5. Tiêu chí thành công

Bốn phương pháp chạy độc lập và dùng cùng split, cohort, candidate set, metric; không rò rỉ test; kết quả tái lập được; có phân tích chứ không chỉ bảng số. Không đặt trước ngưỡng điểm chính xác phải đạt.

Yêu cầu định dạng báo cáo, thời lượng thuyết trình và ngày nộp chính thức: chờ giảng viên xác nhận. Không áp dụng nguyên các quy định chấm điểm của dự án EEG.

**Đọc tiếp:** [Dataset](02_dataset.md) · [Protocol](03_analysis_protocol.md) · [Roles & tasks](04_roles_and_tasks.md) · [Timeline](05_timeline.md).
