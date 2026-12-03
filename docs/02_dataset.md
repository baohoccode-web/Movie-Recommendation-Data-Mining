# 02 — Dataset

## 1. Nguồn và phiên bản

**MovieLens Latest Small (ml-latest-small)** — GroupLens, University of Minnesota.

- Tải: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
- README và điều kiện sử dụng: https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html
- Trang dataset: https://grouplens.org/datasets/movielens/

README chính thức mô tả bản sinh ngày 26/09/2018: 100.836 đánh giá, 9.742 phim, 610 người dùng, 3.683 tag; mỗi người dùng có ít nhất 20 lượt đánh giá. Dữ liệu ghi nhận từ 1996 đến 2018. Đây là số liệu nguồn, không phải số liệu đã kiểm tra sau làm sạch của nhóm.

Nguồn trích dẫn báo cáo: Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS. https://doi.org/10.1145/2827872

Dataset phát triển có thể thay đổi; nhóm khóa đúng file tải về bằng SHA-256. Chỉ sử dụng cho học tập/nghiên cứu, ghi nhận nguồn và tuân thủ điều kiện trong README; không commit dữ liệu thô lên Git trong dự án này.

## 2. Data dictionary

| File | Cột | Ý nghĩa |
|---|---|---|
| ratings.csv | userId, movieId | ID người dùng và phim; khóa liên kết |
| ratings.csv | rating | Điểm 0,5–5, bước 0,5 |
| ratings.csv | timestamp | Thời điểm đánh giá (Unix seconds, UTC) |
| movies.csv | movieId, title | ID và tên phim |
| movies.csv | genres | Danh sách thể loại, phân cách `\|` |
| tags.csv | userId, movieId, tag, timestamp | Tag người dùng; không dùng cho benchmark chính |
| links.csv | movieId, imdbId, tmdbId | ID liên kết; không cần cho bài toán chính |

Chỉ `ratings.csv` và `movies.csv` là đầu vào bắt buộc. ID không phải đặc trưng số có ý nghĩa khoảng cách. Không xem phim chưa đánh giá là phim không thích; đánh giá không phải lịch sử xem đầy đủ. Thể loại có thể thiếu (`(no genres listed)`); giữ phim, biểu diễn vector thể loại bằng 0 và ghi cờ.

## 3. Lấy dữ liệu và phát hành nội bộ

R2 chịu trách nhiệm thiết lập script `scripts/00_prepare_data.py`; cả nhóm có thể tải ZIP chính thức ngay từ ngày đầu, làm việc với dữ liệu thô hoặc fixture mẫu trong khi script đang phát triển.

Dự kiến khi script đã được viết:

```bash
python scripts/00_prepare_data.py --config configs/config.yaml
```

Script kiểm tra ZIP theo `dataset.sha256` và đối chiếu hai CSV với nội dung ZIP. Chế độ mặc định dùng lại ZIP hợp lệ và khôi phục CSV thiếu hoặc đã bị sửa từ ZIP đó. Dùng `--force-download` để thay ZIP lỗi bằng bản tải mới đã được xác thực. Với config đã khóa SHA-256, `--no-download` yêu cầu có cả ZIP đúng hash lẫn hai CSV khớp với ZIP.

Trước khi chạy thí nghiệm chính thức, lấy manifest do R2 bàn giao và xác minh bốn CSV cùng JSON thống kê bằng lệnh sau.

```bash
python scripts/00_prepare_data.py --config configs/config.yaml --verify-only
```

Đường dẫn:

```text
data/raw/ml-latest-small/ratings.csv
data/raw/ml-latest-small/movies.csv
data/processed/v1/movies.csv
data/processed/v1/train.csv
data/processed/v1/validation.csv
data/processed/v1/test.csv
data/processed/v1/manifest.json
```

`manifest.json`: version, URL, ngày tải, SHA-256 ZIP và từng file đầu ra, số dòng trước/sau làm sạch, số user/item, số dòng mỗi split, commit tạo dữ liệu. R2 bàn giao manifest cho R3 để kiểm tra provenance và cho R1 để tổng hợp benchmark. Hash chưa có ở bản kế hoạch; phải ghi từ file thật, không điền giả. Khi đổi split/dữ liệu phải phát hành version mới và chạy lại mọi mô hình.

## 4. Làm sạch và QC (chung)

- Kiểm tra schema, ID nguyên dương, rating hợp lệ, timestamp hợp lệ; loại dòng thiếu/không hợp lệ và log lý do.
- Kiểm tra `movieId` duy nhất trong movies; nếu trùng bất nhất thì dừng để review. Loại rating không có movie tương ứng và log.
- Với cặp `(userId, movieId)` trùng, giữ đánh giá mới nhất; nếu cùng timestamp nhưng rating mâu thuẫn, dừng để nhóm xử lý. Không tự điền rating thiếu bằng 0 hoặc trung bình.
- Sắp xếp theo `userId, timestamp, movieId`; loại user dưới 3 rating sau làm sạch (ghi log), chia theo protocol. Kiểm tra không trùng cặp user–movie qua các tập.
- Mô tả phân phối rating, số đánh giá/user và item, sparsity, thể loại; ghi thống kê trước/sau vào `results/data_summary.json` và `reports/data_eda.md`.
- Các thống kê toàn bộ dữ liệu chỉ phục vụ mô tả chất lượng dữ liệu; không dùng để chọn tham số hoặc đặc trưng. Tab tổng quan Streamlit dùng `results/data_summary.json` và F1 đã xuất sẵn, có nhãn phạm vi thống kê (toàn bộ hoặc train). R2 cung cấp artifact, R4 không tính lại EDA. Đặc trưng, lọc phim theo độ phổ biến và tham số mô hình phải học từ tập fit tương ứng.

## 5. Tiêu chí bàn giao v1

- [ ] Hai file nguồn đã tải và hash đã ghi.
- [ ] Script tái tạo đúng split trên máy khác.
- [ ] Tests xác nhận schema, thứ tự thời gian theo user và không giao nhau giữa các split.
- [ ] Manifest có counts và hash thật, log loại bản ghi; PR đã review.
- [ ] Thông báo `Data v1 ready` trên GitHub; tất cả dùng đúng version.

## 6. Giới hạn dữ liệu

Đây là lịch sử đánh giá tự chọn từ một dịch vụ, không đại diện cho toàn bộ khán giả; không có nhân khẩu học và không xác định được phim nào thật sự chưa xem. Dataset cũ và nhỏ; kết quả chỉ là đánh giá offline trên dữ liệu này. Không suy diễn hiệu quả thương mại hoặc thị hiếu hiện nay.

## 7. Đầu vào hiển thị demo

R2 bàn giao `data/processed/v1/movies.csv` (movieId, title, genres), `results/data_summary.json` (dataset_version, scope, n_users, n_movies, n_ratings; số liệu sau làm sạch), và hình F1 nếu có. Nếu thiếu dữ liệu hoặc file sai version, app phải thông báo rõ; không thay bằng số liệu mẫu khi ở chế độ thực tế. Không cần tải poster, gọi API phim hay tạo cơ sở dữ liệu riêng. Dữ liệu và artifact lớn chia sẻ theo CONTRIBUTING; không tự động đưa dataset lên repo công khai.
