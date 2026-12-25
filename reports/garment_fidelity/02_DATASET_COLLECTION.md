# Giai đoạn 2 — Báo cáo Thu thập và Kiểm định Dữ liệu Kiểm thử Bên ngoài

**Thư mục bộ dữ liệu**: `datasets/garment_fidelity_test/`  
**Ngày thu thập & khóa danh sách**: 2026-12-26

---

## 1. Các nguồn dữ liệu công khai đã khảo sát và sử dụng

| Nguồn dữ liệu | Giấy phép / Điều kiện | Trạng thái sử dụng | Số ảnh giữ lại | Ghi chú kỹ thuật |
|---|---|---|---:|---|
| `PestoRosso/lamoda-fashion-product-images` (HuggingFace) | `MIT` | Đã quét 10.000 mẫu đầu | 0 | Gần 100% ảnh `Topwear` có người mẫu mặc; bị bộ lọc `YOLO26n-pose (people == 0)` loại theo đúng tiêu chuẩn chỉ lấy ảnh sản phẩm độc lập |
| `glanceai/VTON-Synthetic-Pairs` (`mens-upperwear/test` & `train`) | `CC-BY-4.0` | **Nguồn chính** | **248** | Cột `cloth` là ảnh sản phẩm nam tách riêng, độ phân giải `768×1024`, đa dạng màu trơn, logo, hình in, caro, sọc, polo, sơ mi, tay dài, oversize |
| `TryOnVirtual/VITON-HD-TEST` (thư mục `cloth/` RGB thật) | `CC-BY-4.0` | **Nguồn bổ sung không tay/gile** | **13** | Chỉ lấy ảnh RGB thật trong `cloth/` (đã loại sạch `cloth-mask/` đen trắng sau kiểm tra trực quan) |
| `Wikimedia Commons` (Public Domain / CC) | `CC / PD` | Bổ sung áo gile thật | **4** | Đã lọc thủ công trực quan loại bỏ các mảnh vải lịch sử thế kỷ 18, chỉ giữ ảnh áo gile/len mặt trước sạch |
| `FITQKM_local_unlabelled_products_raw` (loại trừ `product_gt_pilot`) | Nội bộ nghiên cứu HCMUTE | Bổ sung gile/polo/sơ mi | **12** | Kiểm tra SHA-256 loại trừ 100% các ảnh nằm trong tập `train` của `product_gt_pilot` |
| Ảnh minh họa người dùng đính kèm (`DAVIES`, `ONTOP`) | Người dùng cung cấp | Kiểm thử trực tiếp logo & hình in | **2** | Gán vào tập `dev` và đưa vào `TC-16`, `TC-20` để kiểm chứng lỗi đã báo cáo |
| **Tổng cộng sản phẩm** | — | — | **279** | Đã khử trùng lặp tuyệt đối theo **SHA-256** và **`dHash Hamming ≤ 5`** |

---

## 2. Thống kê số lượng thực tế theo 10 nhóm sản phẩm

| Nhóm sản phẩm | Mục tiêu | Thực tế thu thập | Tập `dev` (~30%) | Tập `final_test` (~70%) | Số cặp ghép (`×3` người) |
|---|---:|---:|---:|---:|---:|
| `01_vest` (Áo gile / không tay) | 40 | **19** *(báo cáo trung thực giới hạn bên dưới)* | 6 | 13 | 57 |
| `02_plain_tshirt` (Áo phông trơn nhiều màu) | 60 | **60** | 18 | 42 | 180 |
| `03_logo` (Áo có logo) | 50 | **50** | 16 | 34 | 150 |
| `04_graphic_print` (Chữ & hình in) | 30 | **30** | 10 | 20 | 90 |
| `05_plaid` (Áo sơ mi caro) | 20 | **20** | 6 | 14 | 60 |
| `06_complex_pattern` (Họa tiết phức tạp / sọc) | 20 | **20** | 6 | 14 | 60 |
| `07_polo` (Áo polo) | 20 | **20** | 6 | 14 | 60 |
| `08_plain_shirt` (Áo sơ mi trơn) | 20 | **20** | 6 | 14 | 60 |
| `09_long_sleeve` (Áo dài tay) | 20 | **20** | 6 | 14 | 60 |
| `10_oversize` (Áo oversize / hoodie) | 20 | **20** | 6 | 14 | 60 |
| **Tổng cộng** | **300** | **279** | **85** | **194** | **837** |

### Ghi nhận minh bạch về giới hạn nguồn dữ liệu `01_vest` (theo Mục 4.2)
- Các bộ dataset học thuật mở có giấy phép cho phép sử dụng không hạn chế (`VITON-HD`, `glanceai/VTON-Synthetic-Pairs`, `DressCode` bản mở) chứa rất ít ảnh **áo gile nam chụp tách riêng không người mặc**.
- Trong quá trình thu thập tự động ban đầu, kiểm tra trực quan (`qa_fidelity_vests.png`) đã phát hiện và loại bỏ **11 ảnh tư liệu bảo tàng** từ Wikimedia và **23 ảnh mask đen trắng** từ thư mục `cloth-mask/`. Do kiên quyết không dùng ảnh AI sinh ra thay thế dữ liệu thực tế và không khai báo ảo số lượng, nhóm `01_vest` dừng ở **19 ảnh RGB thực tế** (trong đó `01_vest_001`..`006` là gile công sở, gile nút kẻ, gile xám, gile xanh đen, gile kem cổ V và gile len họa tiết; còn lại là áo không tay từ `VITON-HD-TEST`).
- 9/10 nhóm còn lại đạt **100% chỉ tiêu** (`260/260`).

---

## 3. Ảnh người mẫu thật (`datasets/garment_fidelity_test/persons/`)
- **Số lượng**: **20 ảnh người mẫu nam thật** trích từ tập giữ lại độc lập `datasets/real_test_male/input/` (0% trùng với tập `train`/`val` của YOLO26s-seg nam).
- **Đa dạng kiểm chứng**: 100% đứng thẳng chính diện, hai tay buông tách thân (`20/20 ok` trên bộ kiểm tra tư thế), đa dạng màu da, chiều rộng vai, ánh sáng và trang phục đang mặc (áo ba lỗ, áo thun ngắn tay sáng/tối, sơ mi, áo dài tay đen/sọc).
- **Cặp kiểm thử khóa cứng (`test_pairs.csv`)**: **837 cặp** (`279` sản phẩm × `3` người mẫu ngẫu nhiên cố định theo `seed = 2026`), giữ nguyên tuyệt đối giữa **Baseline** và **Phiên bản Cải tiến**.

## 4. Tệp quản lý dữ liệu đã tạo
- [datasets/garment_fidelity_test/sources.csv](file:///D:/ThuAo/datasets/garment_fidelity_test/sources.csv) (nguồn, URL, giấy phép, ngày thu thập, màu/logo/họa tiết, SHA-256).
- [datasets/garment_fidelity_test/manifest.csv](file:///D:/ThuAo/datasets/garment_fidelity_test/manifest.csv) (phân tách `dev = 85` / `final_test = 194`).
- [datasets/garment_fidelity_test/test_pairs.csv](file:///D:/ThuAo/datasets/garment_fidelity_test/test_pairs.csv) (837 cặp kiểm thử cố định).
- [datasets/garment_fidelity_test/README.md](file:///D:/ThuAo/datasets/garment_fidelity_test/README.md).
