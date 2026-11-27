"""R4 — Streamlit skeleton; no model calls or fabricated results."""

def main():
    import streamlit as st

    st.set_page_config(page_title="MovieLens Explorer", layout="wide")
    st.title("MovieLens Explorer")
    st.warning("Bộ khung — chưa có chức năng đọc kết quả thực nghiệm.")
    recommend, compare = st.tabs(["Gợi ý phim", "So sánh"])
    with recommend:
        st.info("TODO R4: đọc predictions.csv và movies.csv; chọn user, model, K.")
    with compare:
        st.info("TODO R4: đọc benchmark.csv; chỉ hiển thị kết quả test thật.")
    st.caption("Protocol v1.0 §8 — chế độ fixture phải tách riêng và ghi nhãn synthetic.")

if __name__ == "__main__":
    main()
