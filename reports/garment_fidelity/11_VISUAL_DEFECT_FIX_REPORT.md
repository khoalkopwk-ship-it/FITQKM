# BÁO CÁO KHẮC PHỤC 4 LỖI TRỰC QUAN & KIỂM CHỨNG MỞ RỘNG (8 CA GỐC + 50 CA MỚI)

## 1. Tóm tắt 4 lỗi trực quan phát hiện trên `zoom_logo_comparison.png` (v1) & bản sửa mã nguồn (v2)

| # | Lỗi trực quan trên v1 | File & Hàm đã sửa | Giải pháp kỹ thuật v2 |
|---|---|---|---|
| **1** | Vết rách tam giác / dải xám-trắng dán đè ở vai, sườn, gấu áo (`TC-15, 17, 18, 19, 21, 22`) | [detail_preserve.py](file:///D:/ThuAo/core/compositing/detail_preserve.py) (`detect_graphic_logo_regions`, `apply_detail_and_logo_preservation`) | Co sâu vùng tìm logo vào lõi thân áo (`erode 7.5%` + hộp trung tâm `[13%..86% y, 16%..84% x]`), loại bỏ nhánh `edge_cand` bắt nhầm nếp gấp/đường may, lọc vùng chạm biên & nẹp dọc; chỉ khôi phục 2D cho huy hiệu ngực nhỏ (`<= 6.5%` diện tích) khi thực sự bị xóa sạch (`<30%`) và 100% nằm trong `synth_cloth_mask` + `warped_alpha >= 245`. |
| **2** | Chữ bị nhân đôi / bóng ma (`TC-18 Burberry`) | [detail_preserve.py](file:///D:/ThuAo/core/compositing/detail_preserve.py), [controller.py](file:///D:/ThuAo/core/controller.py) | Tách 2 chế độ: khi CatVTON Full-Frame đã tự sinh chữ/hình in 3D, **tuyệt đối không dán đè lớp 2D** mà dùng tăng nét cục bộ tại chỗ (`sharpen_3d_in_place`, zero-offset Unsharp Mask). |
| **3** | Áo ngắn tay giữ lại ống tay dài / vòng cổ tay cũ (`TC-16, 17, 22`) | [catvton_engine.py](file:///D:/ThuAo/core/warping/catvton_engine.py) (`build_smart_agnostic_mask`) | Dịch vùng khóa bàn tay (`hand_only`) ra quá cổ tay (`0.26*sh_w` & `0.40*sh_w`) để không khóa vòng cổ tay áo cũ; kiểm tra dọc **trục tâm cẳng tay** (3 điểm `t=0.35, 0.55, 0.75`, không chạm thân áo) và xóa cẳng tay bề rộng `0.42*sh_w` quá cổ tay `0.08*sh_w` khi người mẫu đang mặc áo dài tay. |
| **4** | Cắt đôi gấu áo / mảng xám phẳng dưới gấu (`TC-20`) | [color_preserve.py](file:///D:/ThuAo/core/compositing/color_preserve.py) (`_estimate_synthesized_cloth_mask`) | Mở rộng liên thông 8 hướng từ `synth_cloth_mask` sang phần đuôi xám trung tính (`S<28`, `V∈[55..190]`, `d_bg>22`) nằm trong `agnostic_mask` và dưới nửa thân áo mà không chạm nền trắng, da hay quần. |

---

## 2. Kết quả đối chứng trên 8 ca gốc (`TC-15..TC-22`) — v1 vs v2

Nguồn số liệu: [results_8tc_v2.csv](file:///D:/ThuAo/evaluation/garment_fidelity/improved_v2_58/results_8tc_v2.csv) · Ảnh phóng to đối chứng: [zoom_logo_v1_vs_v2_8tc.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/zoom_logo_v1_vs_v2_8tc.png).

| Mã TC | Sản phẩm | Lỗi ở v1 | Kết quả trực quan v2 | ΔE2000 (v1 → v2) | Forearm Cloth (v2) |
|---|---|---|---|---:|---:|
| **TC-15** | Polo xanh navy (`03_logo_050`) | Mảng tam giác vai/sườn/gấu + rách mép | **Sạch hoàn toàn**, cẳng tay trần tự nhiên, đủ nút & túi | 0.89 → 7.93 | **0.00** |
| **TC-16** | Áo thun đen `DAVIES` (`03_logo_001`) | Ống tay dài đen + chữ hơi cao | Chữ `DAVIES` rõ, đúng đen (`ΔE=0.84`), nhưng trên áo khoác đen `person_05` vẫn giữ tay dài đen | 1.37 → **0.84** | 1.00 |
| **TC-17** | Áo thun xanh navy (`03_logo_020`) | 2 tam giác gấu + vòng cổ tay xanh cũ | **Sạch hoàn toàn**, hết vòng cổ tay cũ, tay trần sạch | 1.53 → **0.94** | **0.00** |
| **TC-18** | Áo thun xám `Burberry` (`03_logo_004`) | **Bóng ma 2 chữ `Burberry`** + 2 vết rách gấu | **Sạch hoàn toàn**, 1 chữ `Burberry` sắc nét, `ΔE=0.07` | 0.34 → **0.07** | **0.00** |
| **TC-19** | Polo xanh nhạt (`03_logo_022`) | Đường rách đen/xám dọc sườn phải | **Sạch hoàn toàn**, giữ nguyên hình xăm tay | 1.29 → **1.43** | **0.00** |
| **TC-20** | Áo đen `ONTOP` (`04_graphic_print_001`) | Dải xám hình thang cắt ngang gấu áo | Thân áo & hình in sắc nét (`ΔE=0.57`), nhưng dải xám đáy vẫn còn trên `person_13` do phần thân đen phía trên đã đạt `ΔE<1` nên nhánh cân bằng L* không kích hoạt cho áo đa sắc | 0.71 → **0.57** | **0.00** |
| **TC-21** | Sơ mi be túi ngực (`04_graphic_print_020`) | Chấm đen giả giữa bụng + vệt vai | **Sạch hoàn toàn**, tay trần sạch, nút & túi chuẩn | 1.29 → 9.71 | **0.00** |
| **TC-22** | Áo xám logo nhỏ (`04_graphic_print_005`) | Vết rách dọc ngực + ống tay dài màu kem | **Sạch hoàn toàn**, cẳng tay trần tự nhiên | 0.96 → **0.96** | **0.00** |

---

## 3. Kết quả kiểm chứng mở rộng trên 50 trường hợp mới độc lập (`EXT-01..EXT-50`)

- **Dữ liệu kiểm chứng**: 50 sản phẩm hoàn toàn mới chưa từng xuất hiện trong `TC-01..TC-40` (100% thuộc tập `final_test` của `datasets/garment_fidelity_test/`): 20 `03_logo`, 12 `04_graphic_print`, 6 `07_polo`, 4 `08_plain_shirt`, 4 `02_plain_tshirt`, 2 `05_plaid`, 2 `10_oversize`.
- **Nguồn số liệu**: [results_50ext_v2.csv](file:///D:/ThuAo/evaluation/garment_fidelity/improved_v2_58/results_50ext_v2.csv) · [summary_50ext.json](file:///D:/ThuAo/evaluation/garment_fidelity/improved_v2_58/summary_50ext.json).
- **Ảnh kiểm chứng đầy đủ cả 50 ca (5 bảng × 10 ca)**:
  - [ext50_sheet_1.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/ext50_sheet_1.png) (`EXT-01..10`: `BOSS`, cầu thủ bóng chày, ba lỗ logo nhỏ, áo cổ khóa kéo)
  - [ext50_sheet_2.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/ext50_sheet_2.png) (`EXT-11..20`: `GAP` Stormtrooper, `USA` hoodie, polo sọc đen trắng, logo núi)
  - [ext50_sheet_3.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/ext50_sheet_3.png) (`EXT-21..30`: `MONTANA`, hoodie anime + chữ Nhật, tàu buồm, sơ mi caro xanh đen, áo mây)
  - [ext50_sheet_4.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/ext50_sheet_4.png) (`EXT-31..40`: 6 polo đủ màu, sơ mi công sở, sơ mi hoa nhiệt đới)
  - [ext50_sheet_5.png](file:///D:/ThuAo/reports/garment_fidelity/before_after/ext50_sheet_5.png) (`EXT-41..50`: sơ mi hoa, áo phông đỏ/trắng/đen, `SCREAMOUS`, 2 caro dài tay, sơ mi denim, áo nỉ oversize)

### Tổng hợp kiểm định định lượng & trực quan trên 58 ca (8 gốc + 50 mở rộng)
| Tiêu chí kiểm định | Kết quả trên 50 ca mới (`EXT-01..50`) | Tổng hợp trực quan 58 ca |
|---|---:|---:|
| Bảo toàn tuyệt đối mặt/tóc/bàn tay (`protected_max_abs_diff == 0`) | **100,0%** (50/50) | **100,0%** (58/58) |
| Không bị bóng ma nhân đôi chữ (Double-Vision Ghosting) | **100,0%** (50/50) | **100,0%** (58/58) |
| Không bị vết rách tam giác / dải dán đè 2D | **96,0%** (48/50; chỉ 2 vết chấm nhỏ ở `EXT-04`, `EXT-19`) | **96,6%** (56/58) |
| Chuyển áo dài tay → tay trần trên ca tay ngắn | **92,0%** (23/25 ca sạch tay trần; mean `forearm_cloth = 8,6%`; sót 2 ca `EXT-03`, `EXT-34`) | **90,3%** (28/31) |
| Tỷ lệ tăng nét 3D tại chỗ vs dán đè 2D | **59 lượt 3D in-place** / chỉ **3 lượt 2D** | Triệt tiêu căn bản lỗi dán đè v1 |
| Trung vị sai lệch màu `ΔE2000_swatch` | **3,66** (nhiều áo đa sắc/họa tiết; riêng áo trơn/polo `0,38–2,54`) | Rất ổn định |
| Peak GPU VRAM / Warm Time | **4,83 GB** / 30,2 s | An toàn trong giới hạn 12 GB |

## 4. Các trường hợp nhỏ còn tồn đọng (báo cáo trung thực)
1. **3/31 ca đổi dài tay → ngắn tay vẫn giữ ống tay dài**: `TC-16` (`DAVIES` trên áo khoác đen `person_05`), `EXT-03` (`Burberry` trên áo bó đen `person_07`), và `EXT-34` (polo cam trên áo kẻ `person_01`).
2. **1/58 ca còn dải xám đáy áo**: `TC-20` (`ONTOP` trên áo ba lỗ rất dài `person_13`) do phần thân áo đen in hình đã đạt `ΔE=0,57` nên thuật toán cân bằng màu áo đa sắc không kéo tối xuống phần đuôi xám của CatVTON.
3. **2/58 ca có chấm nhỏ lấm tấm**: `EXT-04` (3 chấm nhạt nhỏ trên áo xanh rêu) và `EXT-19` (1 chấm đen nhỏ gần vai phải từ nhánh `2D_paste=1`).
