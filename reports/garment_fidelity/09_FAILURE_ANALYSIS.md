# PHÂN TÍCH CÁC TRƯỜNG HỢP THẤT BẠI CÒN TỒN TẠI

Tổng số Test Case chưa đạt trên bộ 40 TCs sau cải tiến: **18/40** (so với **39/40** ở Baseline).

Toàn bộ ảnh các ca FAIL đã được lưu đầy đủ tại [before_after/failed_cases/](file:///D:/ThuAo/reports/garment_fidelity/before_after/failed_cases/) và liệt kê chi tiết trong [failed_cases.csv](file:///D:/ThuAo/reports/garment_fidelity/failed_cases.csv).

## 1. Phân bố nguyên nhân thất bại
| Nguyên nhân | Baseline | Improved |
|---|---:|---:|
| Gile fake sleeve / arm leakage | 8 | **1** |
| Logo / graphic deformation or low SSIM | 9 | **8** |
| Pattern / texture shift (CatVTON 3D redraw) | 9 | **6** |
| Pattern shirt color shift | 4 | **1** |
| Plain shirt color shift | 9 | **2** |

## 2. Chi tiết từng trường hợp thất bại còn tồn tại
- **TC-04** (`01_vest_004` + `person_05_MEN-Jackets_Vests-id_00005528-06_4_full`, `01_vest`): **Gile fake sleeve / arm leakage** | `ΔE2000_sw=1.769`, `LogoSSIM=N/A`, `EdgeRet=N/A`, `PatTex=0.5954`, `FakeSlv=1`.
- **TC-15** (`03_logo_050` + `person_05_MEN-Jackets_Vests-id_00005528-06_4_full`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=0.894`, `LogoSSIM=0.3636`, `EdgeRet=0.9746`, `PatTex=0.781`, `FakeSlv=0`.
- **TC-16** (`03_logo_001` + `person_05_MEN-Jackets_Vests-id_00005528-06_4_full`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=1.367`, `LogoSSIM=0.2092`, `EdgeRet=0.642`, `PatTex=0.6102`, `FakeSlv=0`.
- **TC-17** (`03_logo_020` + `person_08_MEN-Pants-id_00006535-05_1_front`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=1.533`, `LogoSSIM=0.3057`, `EdgeRet=0.7398`, `PatTex=0.7627`, `FakeSlv=0`.
- **TC-18** (`03_logo_004` + `person_11_MEN-Shirts_Polos-id_00001866-07_4_full`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=0.344`, `LogoSSIM=0.4714`, `EdgeRet=0.9471`, `PatTex=0.9491`, `FakeSlv=0`.
- **TC-19** (`03_logo_022` + `person_12_MEN-Shirts_Polos-id_00001866-08_7_additional`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=1.288`, `LogoSSIM=0.4656`, `EdgeRet=1.182`, `PatTex=0.6871`, `FakeSlv=0`.
- **TC-20** (`04_graphic_print_001` + `person_13_MEN-Shorts-id_00003537-02_1_front`, `04_graphic_print`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=0.712`, `LogoSSIM=0.1227`, `EdgeRet=1.1472`, `PatTex=0.6435`, `FakeSlv=0`.
- **TC-21** (`04_graphic_print_020` + `person_04_MEN-Jackets_Vests-id_00002439-02_4_full`, `04_graphic_print`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=1.287`, `LogoSSIM=0.5431`, `EdgeRet=0.9304`, `PatTex=0.4407`, `FakeSlv=0`.
- **TC-23** (`02_plain_tshirt_023` + `person_07_MEN-Pants-id_00006535-01_1_front`, `02_plain_tshirt`): **Plain shirt color shift** | `ΔE2000_sw=5.332`, `LogoSSIM=0.3523`, `EdgeRet=1.5`, `PatTex=0.8592`, `FakeSlv=0`.
- **TC-24** (`05_plaid_008` + `person_13_MEN-Shorts-id_00003537-02_1_front`, `05_plaid`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=3.221`, `LogoSSIM=0.4683`, `EdgeRet=0.9056`, `PatTex=0.5377`, `FakeSlv=0`.
- **TC-25** (`06_complex_pattern_016` + `person_17_MEN-Sweaters-id_00004076-03_7_additional`, `06_complex_pattern`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=7.839`, `LogoSSIM=0.478`, `EdgeRet=1.203`, `PatTex=0.5076`, `FakeSlv=0`.
- **TC-26** (`06_complex_pattern_001` + `person_03_MEN-Denim-id_00000089-44_7_additional`, `06_complex_pattern`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=8.005`, `LogoSSIM=0.0365`, `EdgeRet=0.2155`, `PatTex=0.3754`, `FakeSlv=0`.
- **TC-27** (`06_complex_pattern_014` + `person_05_MEN-Jackets_Vests-id_00005528-06_4_full`, `06_complex_pattern`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=11.371`, `LogoSSIM=0.2633`, `EdgeRet=0.8854`, `PatTex=0.4255`, `FakeSlv=0`.
- **TC-30** (`10_oversize_017` + `person_20_MEN-Sweatshirts_Hoodies-id_00006265-01_4_full`, `10_oversize`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=0.631`, `LogoSSIM=0.6074`, `EdgeRet=0.7541`, `PatTex=0.4378`, `FakeSlv=0`.
- **TC-32** (`02_plain_tshirt_009` + `person_18_MEN-Sweaters-id_00004076-04_7_additional`, `02_plain_tshirt`): **Plain shirt color shift** | `ΔE2000_sw=10.633`, `LogoSSIM=0.6376`, `EdgeRet=0.8672`, `PatTex=0.9334`, `FakeSlv=0`.
- **TC-37** (`03_logo_011` + `person_18_MEN-Sweaters-id_00004076-04_7_additional`, `03_logo`): **Logo / graphic deformation or low SSIM** | `ΔE2000_sw=8.413`, `LogoSSIM=0.4554`, `EdgeRet=0.7452`, `PatTex=0.6974`, `FakeSlv=0`.
- **TC-39** (`09_long_sleeve_012` + `person_12_MEN-Shirts_Polos-id_00001866-08_7_additional`, `09_long_sleeve`): **Pattern shirt color shift** | `ΔE2000_sw=9.582`, `LogoSSIM=0.4166`, `EdgeRet=0.6513`, `PatTex=0.7542`, `FakeSlv=0`.
- **TC-40** (`10_oversize_009` + `person_04_MEN-Jackets_Vests-id_00002439-02_4_full`, `10_oversize`): **Pattern / texture shift (CatVTON 3D redraw)** | `ΔE2000_sw=21.007`, `LogoSSIM=0.3343`, `EdgeRet=0.9487`, `PatTex=0.3287`, `FakeSlv=0`.

## 3. Hạn chế khách quan và hướng khắc phục tiếp theo
1. **Nguồn dữ liệu nhóm `01_vest` (19/40 ảnh)**: Các bộ dataset công khai (Lamoda, VTON-Synthetic, VITON-HD) có rất ít ảnh áo gile nam phẳng độc lập không người mặc (chỉ thu thập được 19 sản phẩm không tay sạch sau lọc ảnh có người mẫu/mask nhị phân, trong đó 6 ảnh là gile nam chuẩn). Cần thu thập bổ sung 21+ ảnh gile nam có khóa kéo/len/công sở khi mở rộng dữ liệu.
2. **Giới hạn chuyển tay dài → tay ngắn trên người mặc áo tay dài sát thân**: Khi người mẫu mặc áo tay dài bó màu đậm và thử áo ngắn tay/logo, diffusion đôi khi vẫn giữ bóng mờ cổ tay cũ nếu không có Human Parsing tách riêng da tay thật.
3. **Họa tiết/logo cực nhỏ hoặc cong mạnh theo nếp gấp 3D**: Khi CatVTON uốn cong hình in 3D khác góc hình học 2D của `piecewise_affine`, chỉ số SSIM từng pixel giảm dù ảnh nhìn tự nhiên bằng mắt thường — cần đánh giá kết hợp điểm kiểm định trực quan của con người.