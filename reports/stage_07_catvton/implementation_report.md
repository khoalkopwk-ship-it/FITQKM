# Báo cáo thực nghiệm — Nâng cấp Giai đoạn Biến dạng & Ghép Trang Phục bằng Kiến trúc Lai FITQKM DIP + CatVTON Offline

## 1. Mục tiêu
Khắc phục trần chất lượng của biến dạng 2D thuần hình học (`Piecewise Affine` / `TPS` + `Telea Inpainting`) ở Giai đoạn 5–7 bằng cách tích hợp mô hình học sâu **CatVTON (ICLR 2025)** hoạt động **100% offline** trên RTX 3060 12 GB VRAM / 11 GB RAM, được điều khiển chặt chẽ bởi toàn bộ pipeline xử lý ảnh số đã nghiệm thu ở Giai đoạn 2C–4 (giữ `Classic DIP` làm baseline đối chứng và giữ `FitDiT` làm phương án dự phòng).

---

## 2. Cơ sở kiến trúc và lý do lựa chọn CatVTON
- **Nguyên lý hoạt động**: CatVTON (*Concatenation Is All You Need for Virtual Try-On with Diffusion Models*, Zheng Chong et al., ICLR 2025) loại bỏ hoàn toàn Text Encoder (CLIP), ReferenceNet và Cross-Attention (thay bằng `SkipAttnProcessor`). Thay vào đó, ảnh người mẫu đã che mask và ảnh sản phẩm sạch được mã hóa qua VAE (`stabilityai/sd-vae-ft-mse`) rồi **nối không gian theo trục dọc (`dim = -2`)** trước khi đưa qua mạng `UNet2DConditionModel` (9 kênh của SD 1.5 Inpainting) có đúng **16 khối Self-Attention (`attn1`, ~49,6M tham số)** tinh chỉnh cho bài toán thử đồ.
- **Lý do chọn cho FITQKM**:
  - **Không biến đồ án thành "hộp đen AI"**: CatVTON nhận trực tiếp 3 đầu vào do chính hệ thống xử lý ảnh của FITQKM tạo ra: (1) ảnh sản phẩm tách nền sạch từ `ResNet18-UNet 384` (`99,24%` IoU), (2) `Smart Agnostic Mask` tính toán từ `YOLO26s-seg` mẫu nam (`97,05%` IoU) + khung xương `YOLO26n-pose` + ngữ nghĩa cổ/tay/chế độ mặc (`Replace` vs `Layer`), và (3) `DIP Post-Guard` khóa cứng pixel mặt, tóc, bàn tay, cổ áo trong (`Layer Mode`) và nền ngoài mask.
  - **Phù hợp phần cứng local**: không cần `Detectron2/DensePose` (tránh lỗi cài đặt Windows như Leffa), không tràn 11 GB RAM như `IDM-VTON`/`FitDiT`. Thực đo trên RTX 3060: **Peak VRAM = `5,05 GB` / 12 GB**, **Peak RAM = `1,96 GB` / 11 GB**.
  - **Giấy phép**: `CC BY-NC-SA 4.0` (hợp lệ cho đồ án nghiên cứu học thuật tại HCMUTE).

---

## 3. Các cải tiến kỹ thuật quan trọng đã phát hiện và khắc phục trong thực nghiệm
Trong quá trình triển khai và kiểm thử trực quan, đã phát hiện và sửa triệt để 4 nguyên nhân kỹ thuật quan trọng:
1. **Cơ chế khử nhiễu latent `2H` nguyên bản**: khởi tạo nhiễu trên toàn khung `2H` (người + áo) và chỉ tách nửa thân người sau khi hoàn tất toàn bộ bước DDIM (`eta = 1.0`), thay vì đưa latent sạch vào kênh nhiễu.
2. **Sửa lỗi `vae.enable_tiling()` gây đường cắt 2 tông màu `512×512`**: cắt ô VAE làm sai lệch màu dọc/ngang ngay giữa áo; tắt tiling và chạy **`stabilityai/sd-vae-ft-mse` nguyên khung ở `FP32`** đã giảm sai lệch màu trung vị $\Delta E_{ab}$ từ **`12,13` xuống `6,65`** (riêng áo thun trắng `tshirt_011.jpg` giảm từ `8,94` xuống **`1,85`**!).
3. **Giữ đúng độ phân giải huấn luyện `768×1024` kết hợp Upper-Body `3:4` ROI**: cắt tự động vùng từ đầu đến giữa đùi theo tọa độ Pose để tập trung 100% độ phân giải vào thân trên, vừa sắc nét họa tiết/logo vừa không chạm vào quần/giày ở nửa dưới.
4. **Phân biệt `Replace Mode` và `Layer Mode` ngay trên `Smart Agnostic Mask`**:
   - `Replace Mode`: mở rộng hành lang tay áo thích ứng theo `sleeve_type` của áo mới (tạo tay ngắn/tay dài tự nhiên ngay cả khi người mẫu đang mặc áo ba lỗ), hạ vùng bảo vệ bàn tay xuống dưới khớp cổ tay để cổ tay áo phủ trọn.
   - `Layer Mode`: khoét cửa sổ chữ V vùng cổ–ngực (`inner_garment_keep_mask`) để giữ nguyên áo sơ mi trong khi khoác blazer/vest bên ngoài.

---

## 4. Kết quả đối chứng Trước và Sau (Classic DIP vs CatVTON Offline)
Kiểm thử trên **6 kịch bản đa dạng** từ tập mẫu nam chuẩn độc lập [datasets/real_test_male](file:///D:/ThuAo/datasets/real_test_male) qua đúng `TryOnController`:

| Chỉ số thực đo (6 kịch bản mẫu nam sạch) | Classic DIP Baseline (`piecewise_affine` + `edge_aware`) | **CatVTON Offline (`768×1024` ROI, 20 steps, `sd-vae-ft-mse`)** |
|---|---:|---:|
| Thời gian Cold Start | `8,64 s` | `35,58 s` |
| Thời gian Warm (Trung vị / P95) | **`1,60 s` / `2,83 s`** | `30,35 s` / `30,77 s` |
| Sai khác tối đa vùng bảo vệ (Mặt/Tóc/Tay/Nền) | **`0`** (6/6) | **`0`** (6/6) |
| Sai lệch sắc độ CIELAB trung vị ($\Delta E_{ab}$) | — | **`6,65`** (áo thun trắng `1,85`, sọc dài tay `5,69`) |
| Peak RAM hệ thống (trên 11 GB) | `1,98 GB` | **`1,96 GB`** |
| Peak VRAM GPU (trên 12 GB RTX 3060) | `0,16 GB` | **`5,05 GB`** |
| Hoạt động hoàn toàn Offline | Có | **Có (`local_files_only=True`)** |

### Đánh giá trực quan từng kịch bản ([classic_vs_catvton_showcase.png](file:///D:/ThuAo/reports/stage_07_catvton/classic_vs_catvton_showcase.png))
1. **Áo thun trắng có hình in trên mẫu mặc áo ba lỗ (`tshirt_011.jpg`)**: Classic DIP để lộ gấu áo ba lỗ xám và vai phẳng; **CatVTON** tạo áo thun trắng tinh (`ΔE=1,9`), tay ngắn 3D ôm vai tự nhiên, hình in ngực sắc nét, giữ nguyên hình xăm cánh tay.
2. **Sơ mi sọc caro dài tay trên mẫu mặc áo ba lỗ (`shirt_long_013.jpg`)**: Classic DIP nhăn méo tay và lộ áo ba lỗ hồng ở gấu; **CatVTON** phủ kín tay dài tới cổ tay, đường kẻ caro thẳng tự nhiên theo nếp gấp 3D, xóa sạch áo ba lỗ cũ.
3. **Hoodie nâu trên mẫu mặc sơ mi tay ngắn (`hoodie_003.jpg`)**: Classic DIP ép bẹt mũ và lộ viền áo cũ hai bên tay; **CatVTON** dựng đúng mũ, dây rút, túi bụng và hai tay dài bo cổ tay cực chân thực.
4. **Blazer xanh navy chế độ Layer Mode trên mẫu mặc sơ mi kem (`blazer_006.jpg`)**: **CatVTON** giữ nguyên 100% cổ và hàng nút áo sơ mi kem bên trong, phủ ve áo và tay blazer dài ôm dáng tự nhiên.
5. **Hai ca cần lưu ý (đã ghi rõ trong `known_issues.md`)**: Kịch bản 2 (`tay dài → polo ngắn tay`) mô hình còn thiên về giữ tay dài; Kịch bản 4 (`áo nỉ đen → áo len kem`) độ rủ len rất thật nhưng tông màu hơi ấm hơn áo gốc.

---

## 5. File thay đổi & kiểm thử tự động
- Mới tạo: [core/warping/catvton_engine.py](file:///D:/ThuAo/core/warping/catvton_engine.py)
- Cập nhật: [core/warping/__init__.py](file:///D:/ThuAo/core/warping/__init__.py), [core/controller.py](file:///D:/ThuAo/core/controller.py), [desktop.py](file:///D:/ThuAo/desktop.py), [requirements.txt](file:///D:/ThuAo/requirements.txt), [.gitignore](file:///D:/ThuAo/.gitignore), [tests/test_tryon_pipeline.py](file:///D:/ThuAo/tests/test_tryon_pipeline.py)
- Kiểm thử đơn vị & tích hợp: **35/35 PASS** (`2,54 s`), xác minh CLI `desktop.py --help` đầy đủ cờ `--engine` và `--quality`.

## 6. Kết luận nghiệm thu
**PASSED** — Kiến trúc lai **FITQKM DIP + CatVTON Offline** nâng độ chân thực trực quan vượt xa phương pháp biến dạng 2D cổ điển trên RTX 3060 12 GB + 11 GB RAM, bảo toàn tuyệt đối khuôn mặt/danh tính (`protected_max_abs_diff = 0`), giữ nguyên `Classic DIP` làm baseline đối chứng trong ứng dụng Desktop.
