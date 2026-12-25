# Báo cáo Giai đoạn 9 — Hoàn thiện Ứng dụng Desktop Offline

- **Trạng thái**: `PASSED` (Ngày: 2026-12-25)
- **Files**: [desktop.py](file:///d:/ThuAo/desktop.py), [controller.py](file:///d:/ThuAo/core/controller.py)

## 1. Kiến trúc MVC tách biệt (Không dùng FastAPI/Web làm kiến trúc chính)
- **User Interface**: `desktop.py` (Native Tkinter offline, 3 tab: `Thử đồ ảo (Try-On)`, `Kiểm tra người mẫu`, `Kiểm tra sản phẩm`).
- **Phân tách 2 chế độ giao diện**:
  - **Chế độ người dùng phổ thông (mặc định)**: Chọn ảnh người/sản phẩm, chọn Replace/Layer Mode & loại áo, chạy thử đồ với thanh tiến trình và nút Hủy, xem Trước/Sau, điểm phù hợp trực quan + cảnh báo size vật lý, lưu kết quả.
  - **Chế độ nghiên cứu / kiểm thử (checkbox góc phải trên)**: Mở thanh chọn thuật toán Warp (4 phương pháp), Inpainting (3 phương pháp), Compositing (7 phương pháp), tinh chỉnh tỷ lệ rộng/dài và hiển thị thêm 3 panel chẩn đoán (Ngữ nghĩa & Mốc áo, Pose & Body Anchors, Mask tái tạo/bảo vệ).
- **Application Controller**: `core/controller.py` (`TryOnController`) quản lý luồng xử lý, cache model singleton (`@lru_cache` / lock), hủy tác vụ an toàn (`request_cancel`), đo độ trễ từng module và RAM/VRAM.
- **CLI tương thích ngược**: Hỗ trợ đầy đủ cả các lệnh kiểm tra cũ (`--person`, `--product`) lẫn lệnh thử đồ trọn quy trình mới (`python desktop.py --tryon --person ... --product ... --wear-mode replace|layer --out ...`).

## 2. Kết quả đo hiệu năng & Độ ổn định trên Windows (RTX 3060 12 GB, offline)
| Chỉ số | Kết quả thực đo | Mục tiêu | Kết luận |
|---|---:|---:|---|
| Cold start (nạp model + chạy lần đầu) | **2,48 s** | — | Tốt |
| Warm inference trung vị (Median) | **1,73 s** | $\le 10$ s | **Đạt vượt mức (>5×)** |
| Warm inference P95 | **2,72 s** | $\le 10$ s | **Đạt vượt mức** |
| Warm inference Max (12 kịch bản) | **2,78 s** | $\le 10$ s | **Đạt** |
| RAM đỉnh tiến trình | **1.599,6 MB** (~1,56 GB) | $< 11$ GB | **Đạt** |
| GPU VRAM đỉnh suy luận | **155,2 MB** | $< 12$ GB | **Đạt** |
| Kiểm thử đường dẫn Windows Unicode (`Thư_mục_Tiếng_Việt_ảnh_thử/người_mẫu_01.jpg`) | **PASS** | PASS | **Đạt** |
| Lưu kết quả (`result.png` + `tryon_report.json`) | **PASS** | PASS | **Đạt** |
| Xử lý lỗi thiếu checkpoint (`FileNotFoundError` rõ ràng, không crash) | **PASS** | PASS | **Đạt** |
| Hoạt động hoàn toàn Offline (không gọi mạng lúc suy luận) | **PASS** | PASS | **Đạt** |

- Số liệu chi tiết: [summary.json](file:///d:/ThuAo/reports/stage_09/summary.json).
