# BÁO CÁO REGRESSION TESTING (CARO, SỌC, HỌA TIẾT, POLO, SƠ MI, OVERSIZE)

## 1. Kiểm thử đơn vị hồi quy
- `tests/test_tryon_pipeline.py`: **8/8 PASS**
- `test_processing.py` + `test_product.py`: **18/18 PASS**
- **Tổng cộng**: **26/26 unit & integration tests PASS (100%)**.

## 2. So sánh các nhóm Regression trên CatVTON & Classic DIP
| Nhóm Regression | Số SP | CatVTON Pass (Cũ→Mới) | CatVTON TexCons (Cũ→Mới) | CatVTON ΔE2000 (Cũ→Mới) | DIP 837 PatSSIM (Cũ→Mới) | Đánh giá suy giảm |
|---|---:|---:|---:|---:|---:|---|
| `05_plaid` | 20 | 0%→**50%** | 0.399→**0.549** | 23.11→**3.16** | 0.974→**0.993** | Cải thiện mạnh (+50.0 pp) |
| `06_complex_pattern` | 20 | 0%→**0%** | 0.314→**0.436** | 17.22→**8.01** | 0.986→**0.996** | Không suy giảm (+0.0 pp) |
| `07_polo` | 20 | 0%→**100%** | 0.400→**0.635** | 23.76→**1.04** | 0.979→**0.993** | Cải thiện mạnh (+100.0 pp) |
| `08_plain_shirt` | 20 | 0%→**100%** | 0.741→**0.950** | 26.79→**0.87** | 0.986→**0.996** | Cải thiện mạnh (+100.0 pp) |
| `09_long_sleeve` | 20 | 0%→**50%** | 0.746→**0.785** | 31.13→**6.01** | 0.975→**0.993** | Cải thiện mạnh (+50.0 pp) |
| `10_oversize` | 20 | 0%→**0%** | 0.344→**0.383** | 32.52→**10.82** | 0.977→**0.993** | Không suy giảm (+0.0 pp) |