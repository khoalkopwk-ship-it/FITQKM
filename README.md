# FITQKM — Ứng dụng Desktop Thử Trang Phục Ảo Offline (HCMUTE DIP)

Đồ án môn học **Xử lý ảnh số (Digital Image Processing)** — Trường Đại học Sư phạm Kỹ thuật TP.HCM (**HCMUTE**).  
Ứng dụng hoạt động **100% offline** dưới dạng **Desktop Native (Tkinter)** cho phạm vi thử trang phục thân trên nam (tư thế đứng thẳng chính diện, hai tay buông tự nhiên), kết hợp chặt chẽ các thuật toán Xử lý ảnh số cổ điển và Học sâu.

---

## 1. Kiến trúc mã nguồn (Clean Modular Architecture)

```text
D:\ThuAo\
├── desktop.py                       # Ứng dụng Desktop Native (4 Tab: Try-On, So sánh A/B Sync Zoom, Kiểm tra Người/SP) & CLI `--tryon`
├── processing.py                    # Dịch vụ đọc/kiểm tra ảnh, phân vùng người & phân vùng sản phẩm (6 chế độ)
├── upper_core.py                    # Wrapper suy luận Male Strict-Pose YOLO26s-seg (97,05% IoU)
├── mask_refine.py                   # Tinh chỉnh biên Narrow-band Morphology + Guided Filter (OpenCV)
├── product_model.py                 # Mạng ResNet18-UNet 384 (Stage 2C Champion — 99,24% IoU)
├── product_seg.py                   # Thuật toán cổ điển (Flood Fill, Lab, GrabCut), Refine & chấm điểm GT-free (Q)
├── core/
│   ├── controller.py                # Bộ điều phối Try-On (CatVTON Offline Hybrid, Classic DIP Baseline & Manual Overrides)
│   ├── desktop_widgets.py           # Khung ảnh Sync Zoom/Pan, Lightbox, Trình sửa Mask Cọ/Đa giác & Sửa Khung xương 17 khớp
│   ├── feedback_dataset.py          # Tích lũy dữ liệu chỉnh tay (Product/Person Mask, YOLO-Seg, YOLO-Pose) vào datasets/human_feedback/
│   ├── garment_analysis/semantics.py# Nhận diện mù kiểu áo/tay/cổ (Gile/Tank/Short/Long) & RGB+Mask Front Neckline
│   ├── human_analysis/body.py       # YOLO26n-pose, Input Pose Validator, Skin Sampling & Body Anchors
│   ├── warping/
│   │   ├── align.py                 # Biến đổi tọa độ thuận/nghịch & 4 thuật toán Warp (Similarity/Affine/Piecewise/TPS)
│   │   └── catvton_engine.py        # CatVTON Offline (Full-Frame 768x1024, Gile Torso Arm-Lock, DIP Post-Guard)
│   ├── occlusion/masks.py           # 10 mặt nạ trung gian & tách biệt Replace Mode vs Layer Mode
│   ├── inpainting/restore.py        # 3 thuật toán tái tạo vùng lộ (Telea, Navier-Stokes, Skin-Aware Hybrid)
│   ├── compositing/
│   │   ├── blend.py                 # 7 thuật toán ghép ảnh (Hard..Edge-Aware) & hài hòa ánh sáng CIELAB
│   │   ├── color_preserve.py        # 5 phương pháp bảo toàn màu CIEDE2000 dùng mặt nạ áo 3D YOLO (`adaptive_cielab`)
│   │   └── detail_preserve.py       # Bảo toàn logo/chữ không bóng ma (In-place 3D Sharpen & Safe Compact Emblem)
│   └── evaluation/
│       ├── visual_fit.py            # Đánh giá độ phù hợp trực quan có trọng số (phân biệt rõ size vật lý)
│       └── fidelity_metrics.py      # Đo chuẩn CIEDE2000 (ΔE00), Logo SSIM/ORB/Edge, Pattern & Gile Sleeve Leak
├── train_product.py / evaluate_product.py / product_dataset.py / product_labeler.py
├── upper_train.py / prepare_upper_male.py
├── tests/test_tryon_pipeline.py, test_processing.py, test_product.py, test_product_stage2b.py
└── reports/
    ├── FINAL_COURSE_TECHNICAL_REPORT.md              # BÁO CÁO KỸ THUẬT TỔNG HỢP PHỤC VỤ BẢO VỆ ĐỒ ÁN CUỐI KÌ
    ├── ORAL_DEFENSE_TEXTBOOK_AND_CATVTON_REPORT.md   # ĐỐI CHIẾU GIÁO TRÌNH C1–C7, GIẢI PHẪU CATVTON & CẨM NANG VẤN ĐÁP
    └── garment_fidelity/                             # 11 báo cáo thực nghiệm, 9 biểu đồ & contact sheet đối chứng 58+ ca
```

---

## 2. Hướng dẫn chạy trên Windows (Python 3.11 · RTX 3060 12 GB)

```powershell
# 1. Mở ứng dụng Desktop Offline
& D:\ThuAo\.venv\Scripts\python.exe desktop.py

# 2. Chạy thử đồ qua dòng lệnh (CLI — luồng tối ưu mặc định CatVTON Hybrid + Adaptive CIELAB + Logo Preserve)
& D:\ThuAo\.venv\Scripts\python.exe desktop.py --tryon `
    --person datasets\garment_fidelity_test\persons\person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg `
    --product datasets\garment_fidelity_test\products\01_vest\01_vest_005.jpg `
    --out evaluation_runs

# 3. Chạy Classic DIP Baseline (~1.5s) để đối chứng
& D:\ThuAo\.venv\Scripts\python.exe desktop.py --tryon --engine classic_dip `
    --person datasets\garment_fidelity_test\persons\person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg `
    --product datasets\garment_fidelity_test\products\01_vest\01_vest_005.jpg `
    --out evaluation_runs

# 4. Chạy toàn bộ 41 bài kiểm thử đơn vị & hồi quy
& D:\ThuAo\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b tests.test_tryon_pipeline
```

---

## 3. Tài liệu báo cáo chính
- **Báo cáo kỹ thuật tổng hợp bảo vệ cuối kì**: [reports/FINAL_COURSE_TECHNICAL_REPORT.md](reports/FINAL_COURSE_TECHNICAL_REPORT.md)
- **Đối chiếu giáo trình C1–C7, giải phẫu CatVTON & cẩm nang vấn đáp**: [reports/ORAL_DEFENSE_TEXTBOOK_AND_CATVTON_REPORT.md](reports/ORAL_DEFENSE_TEXTBOOK_AND_CATVTON_REPORT.md)
- **Trạng thái dự án & tổng kết kết quả**: [PROJECT_STATUS.md](PROJECT_STATUS.md)
- **Bộ báo cáo Garment Fidelity (Gile, Màu, Logo & 58 ca kiểm chứng)**: [reports/garment_fidelity/10_FINAL_REPORT.md](reports/garment_fidelity/10_FINAL_REPORT.md) & [reports/garment_fidelity/11_VISUAL_DEFECT_FIX_REPORT.md](reports/garment_fidelity/11_VISUAL_DEFECT_FIX_REPORT.md)
