# Data understanding & QC — R2

**Ứng viên Data v1.** Đã tái tạo split và EDA từ ZIP đã xác minh, chờ review PR #2 và xác nhận trạng thái phát hành nội bộ.

## Methods / quy trình

Quy trình chuẩn bị dữ liệu và kiểm tra chất lượng (QC) được cài đặt trong [`src/recsys/common/data.py`](../src/recsys/common/data.py) và chạy qua [`scripts/00_prepare_data.py`](../scripts/00_prepare_data.py), tuân thủ [`docs/02_dataset.md`](../docs/02_dataset.md) và [`docs/03_analysis_protocol.md`](../docs/03_analysis_protocol.md) (v1.0):

1. **Tải và xác thực nguồn:** Kiểm tra SHA-256 của `ml-latest-small.zip` theo config trước khi đọc hai CSV. Chế độ mặc định khôi phục CSV thiếu hoặc bị sửa từ ZIP đã xác minh. `--no-download` dừng nếu ZIP hoặc CSV thiếu hay sai nội dung.
2. **Làm sạch `movies.csv` (`clean_movies`):**
   - Kiểm tra đủ cột bắt buộc (`movieId`, `title`, `genres`).
   - Giữ `movieId` nguyên dương, `title` không rỗng sau khi cắt khoảng trắng.
   - Chuẩn hóa `genres` thiếu/rỗng thành `(no genres listed)` và **giữ nguyên phim** theo protocol.
   - Dừng ngay bằng `ValueError` nếu phát hiện trùng `movieId` nhưng khác `title` hoặc `genres`; loại bỏ bản ghi trùng khớp hoàn toàn và sắp xếp ổn định (`mergesort`) theo `movieId`.
3. **Làm sạch `ratings.csv` (`clean_ratings`):**
   - Kiểm tra `userId`, `movieId` nguyên dương; `rating` trong `[0.5, 5.0]` với bước `0.5`; `timestamp >= 0`.
   - Loại bỏ các rating không khớp `movieId` trong `movies.csv` đã làm sạch.
   - Dừng ngay bằng `ValueError` nếu tồn tại cùng `(userId, movieId, timestamp)` nhưng khác `rating`.
   - Với cặp `(userId, movieId)` trùng ở các thời điểm khác nhau, giữ bản ghi có `timestamp` mới nhất. Không điền giá trị thiếu bằng `0` hay trung bình.
4. **Chia tập theo thời gian từng người dùng (`split_per_user_chronological`):**
   - Loại user có dưới `min_ratings_per_user = 3` đánh giá sau làm sạch (có ghi log).
   - Sắp xếp tăng dần theo `(userId, timestamp, movieId)` bằng `mergesort`.
   - Với mỗi user có `n` đánh giá: `train` lấy `floor(0.70 * n)` dòng đầu, `validation` lấy từ `floor(0.70 * n)` đến `floor(0.85 * n)`, `test` lấy phần còn lại. Tính các mốc bằng phân số và phép chia nguyên.
   - Kiểm tra tự động không có cặp `(userId, movieId)` giao nhau giữa 3 tập (`_verify_no_split_overlap`).
5. **Nguyên tắc chống rò rỉ dữ liệu:** Thống kê toàn bộ tập chỉ dùng để mô tả chất lượng dữ liệu sau làm sạch (`qc_summary`, `split_counts`). Mọi phân tích EDA phục vụ thiết kế mô hình (`train_eda`) chỉ thực hiện trên `train.csv`.

## Config, version, provenance

- **Dataset:** `ml-latest-small` — phiên bản nội bộ `v1`, `protocol_version = 1.0`, `seed = 42`.
- **Nguồn:** `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`
- **Cấu hình:** [`configs/config.yaml`](../configs/config.yaml) (`min_ratings_per_user = 3`, `train_fraction = 0.70`, `validation_end_fraction = 0.85`, `sort_keys = [timestamp, movieId]`).
- **SHA-256 kiểm chứng (từ `data/processed/v1/manifest.json`):**

| Artifact | SHA-256 |
|---|---|
| `ml-latest-small.zip` | `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436` |
| `raw/movies.csv` | `5a5f32dd9bb3797b8e728a1b98958789d2b13f294a69fdfbc5727f8a9611aa07` |
| `raw/ratings.csv` | `aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646` |
| `processed/v1/movies.csv` | `be3dda9ba4cee318165abc08e09ace6185c9a00abe45f71b17491c39846b4aee` |
| `processed/v1/train.csv` | `0eee30365a9097cfe2b5545032936dc8726e953af87ac57a2186eb39f9938853` |
| `processed/v1/validation.csv` | `19cbe6679fa147de3254825357b5273ac2c286007939753105a590e47e12e90c` |
| `processed/v1/test.csv` | `e9b4b435495b2c39913fcb931c14937b7d91842f6dacf5a9b80dd403776eb513` |
| `results/data_summary.json` | `c147e3341e794953a77e3b46aebfa7a90a660b1f79492bd7966df4a36c7ce402` |

## Results / kiểm chứng

### 1. Tổng hợp sau làm sạch & chia tập (toàn bộ dữ liệu — chỉ mô tả QC)

| Hạng mục | Số lượng | Ghi chú QC |
|---|---:|---|
| `movies.csv` (raw → cleaned) | `9,742` → `9,742` | `0` lỗi ID/title, `0` trùng lặp, `34` phim `(no genres listed)` |
| `ratings.csv` (raw → cleaned) | `100,836` → `100,836` | `0` lỗi schema, `0` unmatched movie, `0` trùng cặp `(userId, movieId)` |
| Số user / phim được đánh giá | `610` / `9,724` | `0` user bị loại (`min_ratings_per_user = 3`); `18` phim chưa từng được đánh giá |
| Tập `train` (~70%) | `70,316` | `610` users, `7,525` phim |
| Tập `validation` (~15%) | `15,098` | Không giao nhau cặp `(userId, movieId)` với `train` và `test` |
| Tập `test` (~15%) | `15,422` | Không dùng cho EDA thiết kế mô hình |

### 2. Khám phá dữ liệu trên tập `train` (`scope = train_only`)

- **Quy mô & độ thưa:** `70,316` đánh giá trên `610` users × `7,525` phim → **độ thưa (sparsity) = `98.47%` (`0.984681`)**. Khoảng thời gian đánh giá từ `1996-03-29` đến `2018-09-17` (UTC).
- **Phân phối điểm rating (lệch về phía tích cực):** Trung bình `3.5217`, trung vị `3.5`, độ lệch chuẩn `1.0366`. Có **`34,453 / 70,316` (`49.00%`)** đánh giá đạt ngưỡng relevant (`rating >= 4.0`).

| Rating | `0.5` | `1.0` | `1.5` | `2.0` | `2.5` | `3.0` | `3.5` | `4.0` | `4.5` | `5.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Số lượt (`train`) | 865 | 1,891 | 1,127 | 5,210 | 3,825 | 14,208 | 8,737 | 18,891 | 5,888 | 9,674 |

- **Số lượt đánh giá theo user (`train`):** min = `14`, Q1 = `24.0`, trung vị = `49.0`, trung bình = `115.27`, Q3 = `117.0`, P90 = `280.2`, max = `1,888`.
  - Theo ngưỡng phân tích RQ2 (`short_history_max = 50`): **`308` users (`50.5%`)** có lịch sử ngắn (`<= 50` rating trong `train`) và **`302` users (`49.5%`)** có lịch sử dài (`> 50`).
  - Có **`3` users** không có phim nào đạt `rating >= 4.0` trong `train` (trung vị `28.0` và trung bình `56.48` phim relevant/user) → các mô hình dựa trên phim relevant cần xử lý lịch sử relevant rỗng và dùng fallback theo protocol.
- **Phân phối đuôi dài theo phim (`train`):** min = `1`, Q1 = `1.0`, trung vị = `3.0`, trung bình = `9.34`, Q3 = `8.0`, P90 = `24.0`, max = `280`. Có **`2,636 / 7,525` (`35.03%`)** phim chỉ xuất hiện đúng `1` lần trong `train`.
  - Top 5 phim nhiều lượt đánh giá nhất trong `train`: *Forrest Gump (1994)* (`280`), *The Shawshank Redemption (1994)* (`264`), *Pulp Fiction (1994)* (`253`), *The Matrix (1999)* (`247`), *The Silence of the Lambs (1991)* (`240`).
- **Thể loại toàn danh mục (QC).** Gồm `19` nhãn thể loại hợp lệ và `34` phim gắn `(no genres listed)` (trong đó `10` phim xuất hiện trong `train`). Các thể loại phổ biến nhất trong danh mục phim: *Drama* (`4,361`), *Comedy* (`3,756`), *Thriller* (`1,894`), *Action* (`1,828`), *Romance* (`1,596`), *Adventure* (`1,263`), *Crime* (`1,199`), *Sci-Fi* (`980`), *Horror* (`978`), *Fantasy* (`779`).

### 3. Kiểm thử tự động

- Kiểm thử dữ liệu đạt **16 passed**. Toàn bộ pytest đạt **21 passed, 6 skipped**. Sáu test skip là placeholder của các module mô hình và evaluator.
- Hai lần chạy trên MovieLens cho cùng SHA-256 của bốn CSV và JSON thống kê. Đối chiếu từng dòng với nguồn đã xác minh cho thấy 610 user có split đúng mốc và thứ tự, điểm hợp lệ, không trùng cặp, khóa ngoại đầy đủ và bảo toàn 100,836 lượt đánh giá.

## Hạn chế và blocker

- **Giới hạn dữ liệu nguồn:** `ml-latest-small` là tập nhỏ (`610` user, dữ liệu tự chọn 1996–2018), không có thông tin nhân khẩu học và không phân biệt được phim chưa xem với phim đã xem nhưng không chấm điểm.
- **Đặc thù của per-user chronological split:** Việc cắt theo từng user chỉ giữ lại các đánh giá về sau của chính user đó, **không phải** mốc cắt thời gian toàn hệ thống; lịch sử `train` của một user có thể muộn hơn `test` của user khác.
- **Độ phủ catalog trong `train`:** Có `7,525 / 9,724` phim được đánh giá xuất hiện trong `train`; các phim chỉ xuất hiện lần đầu ở `validation`/`test` không nằm trong `candidate_catalog = fit_rated_items` khi đánh giá trên tập đó (cần được R3 ghi nhận số lượng phim relevant ngoài catalog fit trong evaluator).
- **Bàn giao và version.** So với bản ở đầu PR #2, 4 dòng chuyển từ validation sang train và hash test giữ nguyên. Nếu nhóm đã phát hành Data v1 hoặc dùng các split cũ cho thí nghiệm chính thức, tăng phiên bản dữ liệu và chạy lại các mô hình theo quy ước dataset. Hình **F1** cho báo cáo/demo vẫn là đầu việc chung của R2 và R1. [Quy ước dataset](../docs/02_dataset.md#3-lấy-dữ-liệu-và-phát-hành-nội-bộ)

## Lệnh tái lập, đường dẫn artifact và reviewer

- **Chạy kiểm thử:**
  ```bash
  python -m pytest -q tests/test_data.py
  python -m pytest -q
  ```
- **Tái tạo dữ liệu v1, manifest và JSON thống kê:**
  ```bash
  python scripts/00_prepare_data.py --config configs/config.yaml
  python scripts/00_prepare_data.py --config configs/config.yaml --no-download
  python scripts/00_prepare_data.py --config configs/config.yaml --verify-only
  ```
- **Chạy lại notebook** trong môi trường có Jupyter, ipykernel và các thư viện dự án.
  ```bash
  python -m nbconvert --to notebook --execute --inplace notebooks/01_data_eda.ipynb
  ```
- **Artifact tạo ra:**
  - Local (gitignored): `data/raw/ml-latest-small/`, `data/processed/v1/{movies,train,validation,test}.csv`, `data/processed/v1/manifest.json`
  - Theo dõi trên Git: [`results/data_summary.json`](../results/data_summary.json), [`reports/data_eda.md`](../reports/data_eda.md), [`notebooks/01_data_eda.ipynb`](../notebooks/01_data_eda.ipynb)
- **Owner:** R2 · **Reviewer:** R4 (R1 và R3 đối chiếu `manifest.json` và `data_summary.json`).
