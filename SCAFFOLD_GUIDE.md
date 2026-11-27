# Bộ khung dự án — tương thích Project Docs v1.0

Giải nén vào thư mục gốc repo đã có 8 file của Project Docs v1.0. Gói này không chứa lại README.md, CONTRIBUTING.md, configs/config.yaml hoặc 5 file docs. Nếu đã có `.gitignore`, requirements hoặc code, hãy hợp nhất và review, không ghi đè.

Đây là skeleton, chưa có thuật toán, evaluator, pipeline, benchmark hoặc app hoàn chỉnh. Các script trả lỗi TODO có chủ đích; không coi tests bị skip là đã nghiệm thu. Không có dữ liệu MovieLens thật hoặc kết quả thực nghiệm. File `.gitkeep` để giữ thư mục trên GitHub.

## Bắt đầu (Python 3.11 đề xuất)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

Dependencies chưa pin; nhóm khóa phiên bản sau khi kiểm tra môi trường. `pytest.ini` thêm `src` vào đường dẫn import của tests. Scripts dùng `_bootstrap.py` để import package khi chạy trực tiếp từ repo root.

## Owner và cách chạy dự kiến

| Role | File chính | Lệnh (sau khi owner hoàn thành) |
|---|---|---|
| R1 | `src/recsys/content.py`, `common/baseline.py`, benchmark | `python scripts/01_run_content.py --config configs/config.yaml` |
| R2 | `src/recsys/user_cf.py`, `common/data.py` | `python scripts/00_prepare_data.py --config configs/config.yaml`; `python scripts/02_run_user_cf.py --config configs/config.yaml` |
| R3 | `src/recsys/clustering.py`, `common/evaluation.py`, `common/runner.py` | `python scripts/03_run_clustering.py --config configs/config.yaml` |
| R4 | `src/recsys/association.py`, `app.py` | `python scripts/04_run_association.py --config configs/config.yaml`; `streamlit run app.py` |

R1 chạy `python scripts/05_benchmark.py --config configs/config.yaml` khi có artifact thật. Cả nhóm chốt contract trong protocol §6 trước khi thay stub. Các module nhận fit_ratings, movies, config, trả list (movie_id, score) chưa fallback; R3 quản lý holdout và metric. Không dùng test để tune. Fixture demo hiện chỉ có template header CSV, không phải predictions hay benchmark thật; fixture input synthetic để phát triển độc lập, R2/R3 duyệt và mở rộng theo kickoff. App mặc định chỉ là khung, R4 hoàn thiện đọc artifact và tách chế độ fixture.

## Dữ liệu và bàn giao

- Tải MovieLens theo `docs/02_dataset.md`; không commit raw/processed. R2 tạo manifest từ dữ liệu thật.
- `results/<model>/` để trống cho tới khi chạy thực nghiệm; schema trong protocol §6. Không tạo số liệu placeholder vào results. Hình F1–F5 do owner xuất; báo cáo có mẫu TODO.
- Không thay đổi 8 file v1.0 hoặc config trong gói này. Quyền sở hữu, grid và metric theo tài liệu đã chốt.
- GitHub: tạo nhánh, commit bộ khung, review PR theo CONTRIBUTING. Nếu dùng iPhone, giải nén ZIP rồi upload đúng thư mục (GitHub không tự giải nén ZIP). Không đưa thư mục `.venv` hoặc dữ liệu thật lên Git.
