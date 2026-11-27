# Contributing — Quy ước làm việc nhóm

1. Mỗi task có Issue, owner, reviewer, milestone và tiêu chí nghiệm thu. Không làm trực tiếp trên `main`; bật bảo vệ nhánh nếu repo/gói hỗ trợ, nếu không thì thực hiện review theo quy ước nhóm.
2. Mỗi người làm trong module riêng, tránh sửa phần người khác mà chưa trao đổi. Thay đổi protocol/config chung phải có Issue và nhóm đồng ý.
3. PR nhỏ, mô tả thay đổi, lệnh test, artifact, hạn chế; ít nhất một reviewer khác owner. Chỉ merge sau review.

```bash
git switch main
git pull --ff-only
git switch -c feat/r1-content-cosine
# làm việc, test, commit
git add <files>
git commit -m "feat(content): add cosine recommender"
git push -u origin feat/r1-content-cosine
```

Branch: `<feat|fix|exp|docs|test>/<r1|r2|r3|r4>-<mo-ta>`; PR ghi `Closes #<issue>` khi phù hợp. Không ép push nhánh main. Mỗi owner cập nhật checklist sau review, ghi `reports/contribution_log.md` với ngày, task, PR/commit, kết quả và blocker.

## Quyền sở hữu phần dùng chung (v1.0)

R1: baseline, benchmark, F4/F5, tổng hợp báo cáo. R2: data/manifest và EDA. R3: evaluator/runner và review metric của benchmark. R4: app Streamlit đọc artifact có sẵn; không phụ trách viết lại mô hình, biểu đồ hoặc metric của các role khác. Mỗi người tự viết phần Methods & Results, tests và hướng dẫn module của mình. R1/R4 phát triển benchmark/demo với fixture, không đợi kết quả thật. Mọi thay đổi schema, config hoặc phần dùng chung cần review từ owner và người sử dụng liên quan.

## Cấu trúc dự kiến (chưa có code)

```text
configs/config.yaml
src/recsys/
  common/{data,baseline,evaluation,runner}.py
  content.py
  user_cf.py
  clustering.py
  association.py
scripts/00_prepare_data.py ... 05_benchmark.py
app.py
requirements.txt
tests/fixtures/  # chỉ fixture synthetic
notebooks/
tests/
data/{raw,processed}/
results/<model>/
figures/
reports/
docs/01_project_brief.md ... 05_timeline.md
```

Python 3.11 đề xuất, NumPy/Pandas/scikit-learn/mlxtend/PyYAML/Matplotlib/pytest/Streamlit. Sau khi cài và smoke test, nhóm khóa phiên bản trong `requirements.txt`; không coi danh sách này là môi trường đã kiểm chứng. Code quan trọng để trong `src/`, notebooks chỉ khám phá/demo; ghi lệnh chạy từ repo root, seed từ config, không hard-code đường dẫn cá nhân. Commit code, test, fixture synthetic có nhãn, bảng nhỏ cần cho báo cáo; không commit raw/processed dataset, cache, môi trường ảo, output lớn. Chia sẻ artifact lớn qua thư mục nhóm kèm hash/commit và link bàn giao. Không commit credential/token.

## Quy ước bàn giao demo

R4 phát triển `app.py` từ fixture tại `tests/fixtures/demo/`; không dùng fixture trong kết quả chính thức. R1–R3 cung cấp đúng artifact trong protocol, R4 chỉ đọc và hiển thị; thay đổi schema phải được người cung cấp và người sử dụng review. PR cuối của demo có lệnh `streamlit run app.py`, hướng dẫn lấy artifact thật và checklist smoke test.

## Mẫu Issue

```md
## Mục tiêu
## Owner / Reviewer
## Milestone
## Checklist
- [ ] ...
## Đầu ra (đường dẫn)
## Tiêu chí nghiệm thu / Lệnh test
## Phụ thuộc / Blocker
```

## Mẫu contribution log

Ghi giờ thực tế để cân đối tải hàng tuần; không quy đổi máy móc số giờ thành điểm đóng góp.

| Ngày | Owner | Issue / PR / commit | Kết quả | Giờ thực tế | Blocker |
|---|---|---|---|---:|---|
| | | | | | |
