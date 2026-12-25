# FITQKM — Ứng dụng Desktop Thử Trang Phục Ảo Offline (HCMUTE DIP)

Đồ án môn học **Xử lý ảnh số** tại Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE).  
Ứng dụng chạy hoàn toàn **offline dưới dạng Desktop Native (Tkinter)** — không sử dụng FastAPI hay giao diện web.

## Kiến trúc hệ thống

- `desktop.py`: Giao diện Desktop Native (Chế độ người dùng phổ thông & Chế độ nghiên cứu/kiểm thử) + CLI `--tryon`.
- `core/`: Kiến trúc xử lý ảnh modular (Giai đoạn 3–9):
  - `core/garment_analysis/semantics.py`: Phân tích ngữ nghĩa trang phục, phân loại kiểu cổ/tay, dò đường cổ trước bằng RGB+Mask và tách `inner_back_collar`.
  - `core/human_analysis/body.py`: Phân tích tư thế (YOLO26n-pose), bộ kiểm tra điều kiện đầu vào, lấy mẫu da thích nghi CIELAB/YCrCb và tính Body Anchors.
  - `core/warping/align.py`: Biến đổi tọa độ thuận/nghịch và 4 thuật toán biến dạng (`similarity`, `affine`, `piecewise_affine` mặc định, `tps` chuẩn hóa) kèm kiểm tra Jacobian.
  - `core/occlusion/masks.py` & `core/inpainting/restore.py`: 10 mặt nạ trung gian, phân tách **Replace Mode** và **Layer Mode** (vest, blazer, gile), tái tạo da/nền bảo toàn mặt–tóc–bàn tay.
  - `core/compositing/blend.py`: 7 phương pháp ghép ảnh + hài hòa ánh sáng CIELAB (`edge_aware` mặc định).
  - `core/evaluation/visual_fit.py`: Đánh giá mức độ phù hợp trực quan có trọng số (phân biệt rõ với size vật lý).
  - `core/controller.py`: Bộ điều phối pipeline trọn vẹn có luồng nền, hủy tác vụ và đo RAM/VRAM/độ trễ.
- Phân vùng sản phẩm (Giai đoạn 2C): `product_model.py`, `product_seg.py`, `processing.py`, `train_product.py`, `evaluate_product.py`, `product_dataset.py`, `product_labeler.py`, `benchmark_product.py`.
- Phân vùng áo người mặc (Baseline): `upper_core.py`, `mask_refine.py`, `upper_train.py`.
- Kiểm thử & Báo cáo: `tests/test_tryon_pipeline.py`, `test_product.py`, `test_processing.py`, `test_product_stage2b.py`, `reports/`, `PROJECT_STATUS.md`.

## Hướng dẫn chạy trên Windows (Python 3.11)

```powershell
# Mở ứng dụng Desktop Offline
& .\.venv\Scripts\python.exe desktop.py

# Chạy thử đồ qua dòng lệnh (CLI)
& .\.venv\Scripts\python.exe desktop.py --tryon --person real_test\input\01_ao-thun-trang_UzccOMYmrog.jpg --product datasets\products_raw\03_So_mi_tay_dai\shirt_long_013.jpg --out evaluation_runs

# Chạy toàn bộ 34 bài kiểm thử tự động
& .\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b tests.test_tryon_pipeline
```

Xem trạng thái chi tiết và kết quả thực nghiệm tại [PROJECT_STATUS.md](PROJECT_STATUS.md) và thư mục `reports/`.
