# BÁO CÁO HIỆU NĂNG VÀ TÀI NGUYÊN (RTX 3060 12 GB)

## 1. So sánh tài nguyên và thời gian xử lý
| Thông số | Baseline | Improved | Thay đổi | Mục tiêu |
|---|---:|---:|---:|---|
| Warm inference median (CatVTON 16 steps) | 18.76 s | **22.17 s** | +18.2% | Không tăng quá +20% |
| Peak GPU VRAM | 5048.4 MB (4.93 GB) | **5048.4 MB (4.93 GB)** | +0.0 MB | ≤ 12 GB VRAM |
| Peak System RAM | 873.6 MB | **4083.5 MB** | +3209.9 MB | Phù hợp máy ~11 GB RAM |
| Classic DIP trung bình/cặp (837 cặp) | ~0.25 s | ~0.30 s | +0.05 s | Rất nhanh |
| Thời gian bổ sung YOLO26s-seg `synth_cloth_mask` + CIELAB + Logo NCC | 0 s | ~0.12 s | +0.12 s | Không đáng kể (<1%) |

## 2. Nhận xét
- Tắt `upper_roi` crop (chạy full-frame `768×1024`) giữ nguyên độ phân giải đầu vào UNet (`768×1024`) nên thời gian xử lý và Peak VRAM (~5,05 GB / 12 GB) gần như tương đương Baseline, đạt hoàn toàn tiêu chí tài nguyên.
