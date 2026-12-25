# Garment Fidelity External Test Dataset (`datasets/garment_fidelity_test`)

- **Tổng số sản phẩm thực tế thu thập**: **300** / 300 ảnh mục tiêu (100% ảnh độc lập không người mặc, đã khử trùng SHA-256 + `dHash <= 5` với tập huấn luyện).
- **Số ảnh người mẫu nam chuẩn tư thế**: **20** ảnh (từ tập giữ lại `real_test_male`).
- **Tổng số cặp kiểm thử cố định (`test_pairs.csv`)**: **900** cặp (300 sản phẩm × 3 người mẫu).
- **Phân tách Dev / Final Test**: `dev = 92` sản phẩm | `final_test = 208` sản phẩm.
