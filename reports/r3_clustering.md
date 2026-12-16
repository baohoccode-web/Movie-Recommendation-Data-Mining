# Clustering — R3

Trạng thái: **Đã có kết quả validation + test (protocol v1.0, data v1).** Chờ R1 review.

## Methods / quy trình

**Vector sở thích người dùng.** Chỉ dùng dữ liệu fit (validation: train; test: train + validation). Phim "thích" là phim có rating ≥ 4.0. Mỗi phim thích có thể loại hợp lệ đóng góp tổng trọng số 1, chia đều cho các thể loại của nó (ví dụ `Action|Comedy` → 0.5/0.5). Sau đó vector được chuẩn hóa theo tổng trọng số, nên tổng các phần tử bằng 1. Thể loại `(no genres listed)` bị bỏ qua. User không có phim thích nào có thể loại hợp lệ nhận vector 0: user này không được phân cụm và được fallback toàn bộ (§4).

**Phân cụm.** Có hai thuật toán, cùng fit trên các vector khác 0:
- K-means (`n_init=10`, `random_state=42`).
- Agglomerative Clustering, linkage Ward, khoảng cách Euclid.

**Gợi ý.** Điểm của một phim ứng viên bằng số user trong cùng cụm đã thích phim đó trong fit. Model chỉ trả về phim có điểm > 0, sắp xếp theo điểm giảm dần, hòa điểm thì theo movieId tăng dần. Runner chung bổ sung baseline popularity (`source=fallback`) khi model trả về ít hơn 10 phim.

**Chọn tham số.** Grid gồm k ∈ {2, 3, 4, 5, 6, 8} × {kmeans, agglomerative_ward}, xếp theo thứ tự từ đơn giản đến phức tạp. Cấu hình được chọn theo macro Recall@10 trên validation; nếu hòa, giữ cấu hình đứng trước trong grid. Test chỉ chạy một lần, sau khi đã khóa cấu hình.

## Config, version, provenance

- Protocol 1.0, seed 42, dataset `ml-latest-small` v1, ZIP SHA-256 `696d65a3…e436` (khớp `configs/config.yaml`).
- Train CSV SHA-256 `0eee3036…8853`. Hash từng split và cohort hash nằm trong `results/clustering/run.json`.
- **Cấu hình đã chọn: `kmeans_k5`** (K-means, k = 5).

## Results / kiểm chứng

### Validation grid (Recall@10, fit = train)

| k | K-means | Ward |
|---:|---:|---:|
| 2 | 0.0726 | 0.0711 |
| 3 | 0.0713 | 0.0700 |
| 4 | 0.0723 | 0.0680 |
| **5** | **0.0760** | 0.0675 |
| 6 | 0.0702 | 0.0675 |
| 8 | 0.0719 | 0.0675 |

Ở mọi giá trị k, K-means đều cho Recall@10 cao hơn hoặc bằng Ward. Chênh lệch giữa các k khá nhỏ (0.0675–0.0760). Bảng đầy đủ: `results/clustering/validation_grid.csv`.

### Test (fit = train + validation, cohort 585 user)

| K | Precision | Recall | HitRate | Catalog coverage | Fallback rate | Raw user coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.0564 | 0.0316 | 0.2034 | 0.0122 | 0.0051 | 0.9949 |
| 10 | 0.0489 | 0.0578 | 0.3009 | 0.0190 | 0.0051 | 0.9949 |

Thời gian: fit 0.12 s, recommend toàn cohort 1.18 s (máy cá nhân, Windows, Python 3.13.5).

### Chẩn đoán cụm — F2a (`figures/F2a_elbow_silhouette.png`, fit = train)

| k | Inertia (K-means) | Silhouette K-means | Silhouette Ward |
|---:|---:|---:|---:|
| 2 | 22.29 | 0.196 | 0.177 |
| 3 | 18.40 | **0.216** | 0.193 |
| 4 | 16.84 | 0.163 | 0.141 |
| 5 | 15.75 | 0.140 | 0.136 |
| 6 | 14.68 | 0.150 | 0.134 |
| 8 | 13.17 | 0.131 | 0.110 |

Đường Elbow giảm đều, không có "khuỷu" rõ rệt. Silhouette ở mọi cấu hình đều thấp (≤ 0.22), cho thấy dữ liệu sở thích thể loại **không có cấu trúc cụm tách biệt rõ ràng**. Silhouette tốt nhất ở k = 3, còn Recall@10 tốt nhất ở k = 5. Protocol chọn k theo mục tiêu gợi ý (Recall@10), nên chúng tôi giữ k = 5; Elbow và Silhouette chỉ dùng để mô tả.

### Hồ sơ cụm — F2b (`figures/F2b_cluster_profiles.png`, mô hình cuối, fit = train + validation)

| Cụm | Số user | Thể loại nổi bật (tỷ lệ trung bình) |
|---:|---:|---|
| 0 | 151 | Action (0.16), Adventure (0.13), Drama (0.12), Thriller (0.10), Comedy (0.10) |
| 1 | 121 | Drama (0.36), Comedy (0.14), Romance (0.10), Crime (0.06), Thriller (0.06) |
| 2 | 111 | Comedy (0.29), Drama (0.16), Romance (0.09), Action (0.07), Adventure (0.07) |
| 3 | 1 | Documentary (1.00) |
| 4 | 223 | Drama (0.23), Thriller (0.13), Comedy (0.11), Action (0.09), Crime (0.09) |
| vector 0 (fallback) | 3 | — |

Diễn giải: các cụm tương ứng với những nhóm sở thích dễ nhận ra, gồm hành động/phiêu lưu (0), drama/tình cảm (1), hài/tình cảm (2), drama/giật gân (4), và một user chỉ thích phim tài liệu (3). Đây là mô tả mối liên hệ, không phải kết luận nhân quả.

## Hạn chế và blocker

- Vector chỉ dựa trên thể loại, nên các user trong cùng cụm nhận danh sách gần giống nhau (gợi ý theo độ phổ biến trong cụm). Catalog coverage vì vậy rất thấp (1.9% @10).
- Silhouette thấp: cụm không tách biệt rõ, và kết quả nhạy với k (chênh lệch Recall nhỏ giữa các k).
- K-means tạo ra một cụm chỉ có 1 user (Documentary). Vì mọi phim user này thích đều đã đánh giá (không còn là ứng viên), model không có phim nào để gợi ý và user được fallback toàn bộ.
- 3 user có vector 0 được fallback toàn bộ sang popularity (fallback rate 0.5%).
- Split giữ lại các rating về sau của từng user, không phải dự báo theo một mốc thời gian chung toàn hệ thống (§1).
- Blocker: không có.

## Lệnh tái lập, đường dẫn artifact và reviewer

```bash
python scripts/00_prepare_data.py --config configs/config.yaml
python scripts/03_run_clustering.py --config configs/config.yaml
python -m pytest -q tests/test_clustering.py tests/test_evaluation.py
```

Artifact: `results/clustering/{validation_grid,predictions,per_user_metrics,summary,cluster_sizes,cluster_profiles,cluster_diagnostics}.csv`, `results/clustering/run.json`, `figures/F2a_elbow_silhouette.png`, `figures/F2b_cluster_profiles.png`.

Reviewer: R1.
