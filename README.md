# Movie Recommendation — Data Mining

**So sánh các phương pháp khai phá dữ liệu trong gợi ý phim.** Nhóm 4 người, 4 tuần.

Bộ tài liệu khởi động **v1.0** — phương án bàn giao để nhóm bắt đầu dự án. Chưa chứa code triển khai, dữ liệu, kết quả hay repo GitHub đã cấu hình. Owner, deadline và tham số thực nghiệm cần được nhóm xác nhận tại kickoff.

## Đọc theo thứ tự

| Tài liệu | Nội dung |
|---|---|
| [01 — Project brief](docs/01_project_brief.md) | Mục tiêu, câu hỏi nghiên cứu, deliverables |
| [02 — Dataset](docs/02_dataset.md) | MovieLens, schema, QC, bàn giao dữ liệu |
| [03 — Analysis protocol](docs/03_analysis_protocol.md) | Split, metric, candidate, model, interface, artifact |
| [04 — Roles & tasks](docs/04_roles_and_tasks.md) | Owner, checklist từng tuần, đầu ra, dependencies |
| [05 — Timeline](docs/05_timeline.md) | Milestones và phương án giảm phạm vi |
| [CONTRIBUTING](CONTRIBUTING.md) | Issue, PR, cấu trúc repo, review |
| [Config](configs/config.yaml) | Tham số dự kiến dùng chung |

## Phân công v1.0

| Role | Phương pháp | Trách nhiệm kiêm nhiệm |
|---|---|---|
| R1 | Content-based | PM, baseline, benchmark, tổng hợp báo cáo |
| R2 | User-based CF | Dataset, EDA, tiền xử lý |
| R3 | Clustering | Evaluator/runner chung, kiểm chứng metric |
| R4 | Association Rules | Demo Streamlit đọc kết quả đã tính trước |

Mỗi role tự bàn giao code, tests, artifacts và Methods & Results. Mục tiêu tải khoảng 9–11 giờ/người/tuần, chưa đo thực tế; rà soát cuối tuần. Giữ nguyên các giá trị tham số và thiết kế thực nghiệm v0.2; bổ sung quy ước bàn giao demo và làm rõ các trường hợp biên. Cả bốn người đều lập trình, thực nghiệm và viết phần báo cáo riêng.

## Kickoff (ngày 1–2)

- [ ] Điền owner, reviewer, ngày nộp; xác nhận phạm vi với nhóm.
- [ ] Duyệt protocol, config, fixture và cách đánh giá; khóa version đầu tiên.
- [ ] Tạo Issues và Project board từ checklist; mỗi thành viên bắt đầu module riêng.
- [ ] R2/R3 triển khai data/evaluation contract, R1 baseline, R4 demo Streamlit với fixture; không chờ mô hình khác.

Sau khi giải nén, đưa các file vào gốc repo mới. Nếu repo đã có README, hợp nhất nội dung thay vì ghi đè tùy tiện. Không sao chép dữ liệu, kết quả, tên thành viên hay quy định nộp bài từ repo EEG.

## Demo (sau khi có mã nguồn và kết quả)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Chạy local khi bảo vệ. Demo chỉ đọc CSV/JSON/hình có sẵn, không huấn luyện hoặc gọi mô hình trực tiếp; không bắt buộc deploy. `requirements.txt` và `app.py` là đầu ra dự kiến, chưa có trong ZIP tài liệu. Xem [protocol §8](docs/03_analysis_protocol.md#8-demo-streamlit) để biết phạm vi và tiêu chí nghiệm thu.
