# Báo cáo Kiểm thử — Giai đoạn 2C (Hoàn tất 2C.0 → 2C.9)

- **Ngày kiểm thử**: 2026-12-25
- **Môi trường**: `.venv` (Python 3.11.9, PyTorch 2.16.0+cu132, RTX 3060 12 GB, OpenCV 5.1.0)

## 1. Kiểm thử đơn vị & hồi quy (31/31 PASS)
```powershell
& D:\ThuAo\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b test_engine
```
- **Kết quả**: `Ran 31 tests in 1.651s — OK`
- Các test mới bổ sung trong Giai đoạn 2C:
  - `test_augmentation_invariants_and_seed`: kiểm tra đồng nhất kích thước/tọa độ, mask thuần nhị phân `{0,1}`, không rỗng/không phủ toàn ảnh, tái lập tuyệt đối theo seed và không thay đổi dữ liệu gốc.
  - `test_multires_checkpoint_compatibility`: kiểm tra tương thích ngược checkpoint `192×192` và đa độ phân giải `256/384`.
  - `test_loss_functions_backward`: kiểm tra giá trị hữu hạn và lan truyền ngược cho cả 4 hàm loss (`bce`, `bce_dice`, `bce_dice_boundary`, `focal_tversky`).
  - `test_refine_preserves_large_opening_fills_pinhole`: kiểm tra 2C.5 lấp lỗ nhiễu nhỏ và bảo toàn lỗ tay gile/khoảng mở cấu trúc lớn.
  - `test_assess_mask_quality_flags_border_anomaly`: kiểm tra 2C.6 phát hiện mask bất thường chạm biên không cần GT.

## 2. Kiểm thử thực nghiệm (16 cấu hình Ablation × 10 ảnh Pilot Benchmark + 5 cấu hình Validation)
- **Champion 2C.5 (`ResNet18-384 + Boundary Loss + Refinement`)**:
  - Val (5 ảnh): Mean IoU `99,28%`, Min IoU `98,35%`, Mean BF1 `98,23%`, time `0,3438 s`.
  - Observed Pilot Benchmark (10 ảnh): Mean IoU `99,24%`, Min IoU `97,93%`, Mean Dice `99,62%`, Mean BF1 `97,00%`, `0/10` ảnh dưới 85% IoU, time `0,2540 s`.
- **Champion 2C.6 (`ResNet18-384 + Hybrid Quality-Gated`)**:
  - Val (5 ảnh): Mean IoU `99,29%`, Min IoU `98,35%`, Mean BF1 `98,35%`, time `0,9080 s`.
  - Observed Pilot Benchmark (10 ảnh): Mean IoU `99,06%`, Min IoU `97,93%`, Mean Dice `99,52%`, Mean BF1 `97,08%`, `0/10` ảnh dưới 85% IoU, time `0,4994 s`.
- **Trường hợp khó `tshirt_011.jpg`**: tăng từ `26,72% IoU / 10,06% BF1` lên **`97,93% IoU / 91,58% BF1`**.
- **Trường hợp khó `shirt_short_009.jpg`**: tăng từ `93,39% IoU / 44,35% BF1` lên **`98,03% IoU / 83,72% BF1`**.
- **Kết luận**: **PASS** toàn bộ kiểm thử đơn vị, tích hợp và thực nghiệm Giai đoạn 2C.
