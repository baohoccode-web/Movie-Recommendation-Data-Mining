# Contribution log
Mỗi thành viên cập nhật sau mỗi task; không quy đổi số giờ thành điểm đóng góp một cách máy móc.

| Ngày | Owner | Issue / PR / commit | Kết quả | Giờ thực tế | Blocker |
|---|---|---|---|---:|---|
| 2026-12-01 | R2 (Vũ Đình Quý) | `feat/r2-data-prep` (`e2fcc7f`) | Cài đặt `data.py`, `00_prepare_data.py`, khóa `dataset.sha256`, tạo Data v1 + manifest + `data_summary.json` và 4 tests pass trong `test_data.py` | 5 | Không |
| 2026-12-02 | R2 (Vũ Đình Quý) | `feat/r2-data-prep` | Sửa trùng key `qc_log`, viết báo cáo `reports/data_eda.md` và chạy hoàn chỉnh notebook `notebooks/01_data_eda.ipynb` trên tập `train` thật | 3 | Không |
| 2026-12-03 | R1 | PR #2, bản sửa chờ review | Rà soát và hỗ trợ sửa mốc chia tập, kiểm chứng SHA-256 và phạm vi EDA. Tái tạo và đối chiếu dữ liệu ứng viên từ ZIP đã xác minh. | — | Chờ xác nhận trạng thái phát hành nội bộ của Data v1. |
| 2026-12-16 | R3 (Trần Hoàng Vũ) | `feat/r3-evaluation-clustering` | Cài đặt `evaluation.py`, `runner.py` (cohort, metric, fallback, artifact) và clustering K-means/Ward + tests; chọn `kmeans_k5` trên validation, test Recall@10 = 0.0578 | 4 | Không |