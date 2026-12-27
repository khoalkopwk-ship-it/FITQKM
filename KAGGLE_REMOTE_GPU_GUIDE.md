# Hướng Dẫn Kết Nối FITQKM Desktop Local với Kaggle GPU Worker

Tài liệu này hướng dẫn cách chạy **100% giao diện PySide6 Dark Studio, chụp Webcam FaceID 30 FPS, trình sửa Pose/Mask, So sánh A/B và hậu xử lý DIP ngay trên máy tính cá nhân (không cần GPU rời)**, đồng thời đẩy riêng bước sinh ảnh **CatVTON (768×1024)** lên **GPU T4 miễn phí của Kaggle**.

> **Khi dùng máy có GPU NVIDIA (ví dụ máy RTX 3060 lúc bảo vệ đồ án):** Chỉ cần **để trống ô `Kaggle GPU Worker`** trong giao diện → ứng dụng tự động chạy **100% offline trên máy local**, không cần Kaggle hay Internet.

---

## Tổng quan nhanh: Các lần chạy sau cần làm gì?

- **Trên máy tính đã cài lần đầu:** **Không cần cài lại gì cả.** Chỉ mở `desktop.py`, dán link `https://xxxx.trycloudflare.com` **mới** từ Kaggle vào ô **Kaggle GPU Worker** → bấm **Kết nối** → dùng bình thường.
- **Trên Kaggle:** Mỗi phiên Kaggle mới (sau khi tắt/hết phiên) sẽ tạo ra **một đường link `trycloudflare.com` mới** (link cũ không dùng lại được).
  - Nếu bạn bật **Persistence: Files only** trong Kaggle Settings (khuyên dùng), thư mục `/kaggle/working/FITQKM` và ~3,8 GB trọng số CatVTON sẽ **được giữ lại** cho lần sau — bạn chỉ cần chạy 1 cell ngắn (~45 giây) để nạp lại thư viện pip và mở lại server.
  - Nếu dùng phiên Kaggle trắng mới hoàn toàn, chạy lại cell khởi tạo (tải lại trọng số mất ~2 phút), hoặc gắn Kaggle Dataset trọng số CatVTON (chỉ mất ~15 giây).

---

## PHẦN 1: CÀI ĐẶT & KẾT NỐI ĐỐI VỚI MÁY MỚI (LẦN ĐẦU TIÊN)

### 1.1. Thiết lập trên máy tính Windows mới

#### Bước 1: Cài Python 3.11 & tải mã nguồn
1. Cài **Python 3.11 (64-bit)** (từ [python.org](https://www.python.org/downloads/) — nhớ tích **"Add python.exe to PATH"**) và **Git**.
2. Mở **PowerShell** tại thư mục muốn lưu dự án và clone repo:
   ```powershell
   git clone https://github.com/khoalkopwk-ship-it/FITQKM.git
   cd FITQKM
   ```

#### Bước 2: Tạo môi trường ảo `.venv` và cài thư viện
- **Trường hợp A — Máy mới KHÔNG có GPU NVIDIA (chỉ dùng CPU local + Kaggle GPU Worker):**
  Cài PyTorch bản CPU (nhẹ hơn bản CUDA ~2,5 GB) rồi cài các gói còn lại:
  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .\.venv\Scripts\python.exe -m pip install numpy scipy pillow opencv-python ultralytics psutil diffusers accelerate safetensors huggingface_hub PySide6
  ```
- **Trường hợp B — Máy mới CÓ GPU NVIDIA (RTX 3060 / 4060...):**
  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
- **Trường hợp C — Copy nguyên thư mục dự án (kèm sẵn `.venv`) từ máy cũ sang máy mới:**
  Nếu gặp lỗi `No Python at 'C:\Users\...\Python311\python.exe'`, mở file `.venv\pyvenv.cfg` và sửa 3 dòng `home`, `executable`, `command` trỏ về đúng đường dẫn Python 3.11 trên máy mới (và sửa `VIRTUAL_ENV` trong `.venv\Scripts\activate.bat`).

#### Bước 3: Kiểm tra máy local chạy ổn
```powershell
.\.venv\Scripts\python.exe -m unittest -v test_product test_processing test_product_stage2b tests.test_tryon_pipeline
```
Thấy `Ran 43 tests ... OK` là môi trường local đã sẵn sàng 100%.

---

### 1.2. Thiết lập Kaggle GPU Worker (Lần đầu tiên)

1. Truy cập [kaggle.com/code](https://www.kaggle.com/code) → bấm **New Notebook**.
2. Vào menu **Settings** (góc trên hoặc cột phải):
   - **Accelerator:** chọn **`GPU T4 x2`** (hoặc `GPU P100`).
   - **Internet:** bật **ON** (trên menu sẽ hiện nút *"Turn off internet"* là đã bật).
   - **Persistence:** chọn **`Files only`** *(rất khuyến nghị — giúp giữ nguyên `/kaggle/working/FITQKM` và 3,8 GB trọng số CatVTON cho các lần chạy sau!)*.
3. Dán đoạn code sau vào **Cell 1** và bấm **Run** (▶):

```python
!git clone https://github.com/khoalkopwk-ship-it/FITQKM.git /kaggle/working/FITQKM
%cd /kaggle/working/FITQKM
!pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
!python kaggle_catvton_server.py --download-weights --tunnel cloudflare
```

4. Chờ khoảng **2–4 phút** (lần đầu tải ~3,8 GB trọng số CatVTON + nạp model lên GPU T4). Khi màn hình hiện khung sau là thành công:

```text
========================================================================
  FITQKM KAGGLE GPU CATVTON WORKER ĐÃ SẴN SÀNG!
  Dán URL này vào ô 'Kaggle GPU Worker' trên app FITQKM Windows:
  >>>  https://xxxx-xxxx-xxxx.trycloudflare.com  <<<
========================================================================
```

> **Giữ nguyên tab Kaggle đang chạy** (không bấm Stop cell trong lúc đang dùng app trên Windows).

---

### 1.3. Kết nối từ App FITQKM Windows sang Kaggle GPU

1. Trên máy Windows, mở app Desktop Studio:
   ```powershell
   .\.venv\Scripts\python.exe desktop.py
   ```
2. Ở cột **Inspector bên phải** (ngay dưới mục *Động cơ xử lý* đang chọn **CatVTON**):
   - Dán đường link `https://xxxx-xxxx-xxxx.trycloudflare.com` vào ô **Kaggle GPU Worker**.
   - Bấm nút **Kết nối**.
3. Khi thấy dòng xanh **`✓ Kết nối OK · Tesla T4 (15.0 GB · đã nạp sẵn)`** và nhãn góc trên chuyển thành **`Remote · Tesla T4`**:
   - Chọn ảnh người mẫu (hoặc bấm nút **Chụp** để dùng khung quét Webcam FaceID) + chọn ảnh sản phẩm.
   - Bấm **Chạy thử đồ** → mọi tiền xử lý, hậu xử lý, giao diện và lưu kết quả chạy ở máy bạn; riêng bước CatVTON chạy trên GPU T4 Kaggle (~35–50 giây/ảnh).

---

## PHẦN 2: CÁCH CHẠY CÁC LẦN SAU NÀY (MÁY ĐÃ CHẠY LẦN ĐẦU)

### 2.1. Trên Kaggle Notebook

Mở lại đúng Notebook đã tạo ở Phần 1 (kiểm tra `GPU T4 x2` và `Internet ON`), sau đó chạy **1 cell duy nhất**:

#### Cách A — Nếu Notebook đã bật `Persistence: Files only` (Nhanh nhất, ~45 giây)
Trọng số CatVTON đã còn sẵn trong `/kaggle/working/FITQKM/models/pretrained/catvton`, chỉ cần cài lại gói pip (Kaggle luôn reset gói pip ở phiên mới), kéo code mới nhất và bật server:

```python
%cd /kaggle/working/FITQKM
!git pull
!pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
!python kaggle_catvton_server.py --download-weights --tunnel cloudflare
```
*(Cờ `--download-weights` sẽ tự phát hiện trọng số đã có sẵn và bỏ qua bước tải 3,8 GB!)*

#### Cách B — Nếu mở phiên Kaggle trắng hoàn toàn (hoặc Persistence bị tắt)
Chạy lại đúng 1 cell giống lần đầu:
```python
!git clone https://github.com/khoalkopwk-ship-it/FITQKM.git /kaggle/working/FITQKM
%cd /kaggle/working/FITQKM
!pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
!python kaggle_catvton_server.py --download-weights --tunnel cloudflare
```

> **Mẹo siêu nhanh (tùy chọn nâng cao):** Nếu bạn muốn khởi động phiên Kaggle trắng mới chỉ mất ~20 giây mà không cần tải lại 3,8 GB từ Hugging Face, hãy tạo một **Kaggle Dataset riêng tư** chứa thư mục `models/pretrained/catvton` (3 thư mục con: `sd15_inpainting`, `sd_vae_ft_mse`, `mix_48k_1024`), gắn vào phần **Input** của Notebook rồi chạy:
> ```python
> !git clone https://github.com/khoalkopwk-ship-it/FITQKM.git /kaggle/working/FITQKM
> %cd /kaggle/working/FITQKM
> !mkdir -p models/pretrained
> !ln -s /kaggle/input/<ten-dataset-catvton-cua-ban> models/pretrained/catvton
> !pip install -q ultralytics diffusers accelerate safetensors huggingface_hub
> !python kaggle_catvton_server.py --tunnel cloudflare
> ```

### 2.2. Trên máy Windows đã cài sẵn

1. Mở PowerShell trong thư mục dự án (`d:\FitQKM\FitQKM`) và chạy app:
   ```powershell
   .\.venv\Scripts\python.exe desktop.py
   ```
2. Copy đường link `https://xxxx.trycloudflare.com` **mới** vừa in trên Kaggle → dán vào ô **Kaggle GPU Worker** → bấm **Kết nối** → chạy thử đồ bình thường.

*(Tùy chọn chạy CLI trực tiếp qua Kaggle GPU mà không cần mở UI):*
```powershell
.\.venv\Scripts\python.exe desktop.py --tryon `
    --engine catvton --quality fast `
    --catvton-remote-url https://xxxx.trycloudflare.com `
    --person datasets\garment_fidelity_test\persons\person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg `
    --product datasets\garment_fidelity_test\products\01_vest\01_vest_005.jpg `
    --out evaluation_runs
```

---

## PHẦN 3: XỬ LÝ SỰ CỐ THƯỜNG GẶP

| Tình huống / Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `Không kết nối được tới https://...trycloudflare.com` | Phiên Kaggle đã tắt (tự ngắt sau ~40 phút không hoạt động hoặc tối đa 12 giờ), hoặc bạn đang dùng lại link của phiên cũ. | Chạy lại cell `kaggle_catvton_server.py` trên Kaggle để lấy link `trycloudflare.com` mới rồi dán lại. |
| `can't open file '.../kaggle_catvton_server.py'` | Bản clone trên Kaggle là commit cũ trước khi có file server. | Chạy `%cd /kaggle/working/FITQKM` rồi `!git pull`. |
| `No Python at 'C:\Users\...\Python311\python.exe'` | Copy thư mục `.venv` từ máy khác hoặc lỡ sửa nhầm `.venv\pyvenv.cfg`. | Đóng file `pyvenv.cfg` trong editor, sửa `home` và `executable` về đúng đường dẫn Python 3.11 trên máy hiện tại (hoặc tạo lại `.venv` theo Phần 1.1). |
| Muốn chạy nhanh khi KHÔNG mở Kaggle | Không cần bật Kaggle nếu chỉ test nhanh giao diện/phân vùng/chụp ảnh. | Chọn động cơ **`Classic DIP`** (~1,5 giây trên CPU) hoặc để trống ô **Kaggle GPU Worker**. |
| Đem dự án sang máy có GPU NVIDIA (ví dụ RTX 3060) để bảo vệ | Muốn chạy 100% offline không phụ thuộc mạng. | Để trống ô **Kaggle GPU Worker** (và đảm bảo đã có sẵn thư mục `models/pretrained/catvton/` trên máy đó). |
