# FITQKM — Design System & UX Architecture Master File

> **Source of Truth:** Mọi màn hình trong FITQKM Desktop Studio đều kế thừa từ file này và [`tokens.json`](file:///D:/ThuAo/design-system/fitqkm/tokens.json).
> Nếu có file override riêng tại `design-system/fitqkm/pages/<page>.md`, file đó sẽ ghi đè phần tương ứng.

- **Sản phẩm:** FITQKM — Ứng dụng Desktop Thử Trang Phục Ảo AI Offline (HCMUTE DIP).
- **Phong cách thẩm mỹ:** **AI Vision Studio / Precision Tool** (cảm hứng từ *Linear*, *Adobe Lightroom*, *Runway*).
- **Design Dials (`ui-ux-pro-max`):** Variance `4/10` (Cân bằng, kỷ luật lưới) · Motion `2/10` (Tiết chế, phản hồi trực tiếp theo thao tác) · Density `8/10` (Công cụ desktop chuyên sâu).
- **Kích thước mục tiêu:** Mặc định `1320 × 860`, tối thiểu `960 × 660` (không cắt chữ, không mất nút, không tràn ngang).

---

## 1. Định hướng Thẩm mỹ & Tự phản biện (`frontend-design`)

### Tại sao chọn **Neutral Dark Graphite + 1 Màu Nhấn Ice Cyan tiết chế**?
1. **Trung tính màu sắc tuyệt đối cho ảnh trang phục (bài học từ Adobe Lightroom & DaVinci Resolve):**
   - Trong bài toán thử đồ, giữ đúng sắc độ sản phẩm ($\Delta E_{00} \le 1.5$) là yêu cầu sống còn.
   - Nền xanh đậm kiểu web SaaS (`#0F172A`) tạo ảo giác tương phản đồng thời (*simultaneous contrast*), khiến áo trắng/xám/be nhìn bị ám vàng.
   - Bề mặt **Graphite trung tính cực thấp bão hòa** (`#0E1013` → `#13161B` → `#1A1E25` → `#222731`) giúp mắt người đánh giá trung thực màu áo, họa tiết caro và độ tự nhiên vùng da.
2. **Phân cấp bề mặt bằng sắc độ + đường hairline `1px`:**
   - Không lạm dụng đổ bóng mờ hay các khung lồng nhau (*nested boxes* — `rule/structure-before-containers`).
   - Toàn bộ không gian làm việc chỉ dùng **4 nấc bề mặt rõ ràng** phân tách bởi đường hairline `1px solid #2A303C`.
3. **1 màu nhấn duy nhất (`Ice Cyan` `#0284C7` / `#38BDF8`) — Cấm triệt để lỗi khuôn mẫu AI:**
   - **Cấm:** Tím/violet AI cliché (`#7C3AED`), neon glow, gradient cầu vồng, ALL-CAPS eyebrow tràn lan, dùng emoji thay cho icon vector, hoặc chữ trắng tinh `#FFFFFF` gây chói viền (*halation*).
   - **Điểm nhấn duy nhất đáng nhớ (*spend boldness in one place*):** Sân khấu kết quả trung tâm có **Thanh rèm kéo Trước/Sau (Split Curtain)** sắc nét với đường chỉ `Ice Cyan` `1px` + đồng bộ Zoom/Pan.

---

## 2. Hệ thống Token 3 Tầng (`Primitive → Semantic → Component`)

### 2.1. Bảng Màu Semantic (WCAG AA ≥ 4.5:1)

| Token Semantic | Token Primitive | Mã Hex | Tỷ lệ tương phản | Vai trò cụ thể |
|---|---|---|---:|---|
| `--bg-canvas` | `graphite-900` | `#0E1013` | — | Nền sân khấu hiển thị ảnh trung tâm (trung tính màu) |
| `--bg-chrome` | `graphite-850` | `#13161B` | — | Top Bar, Left Media Rail, Right Inspector |
| `--bg-panel` | `graphite-800` | `#1A1E25` | — | Khối thẻ ảnh đầu vào, filmstrip nghiên cứu, bảng so sánh |
| `--bg-elevated` | `graphite-750` | `#222731` | — | Input, Dropdown, nút phụ, mục đang chọn trong Segmented |
| `--border-hairline` | `graphite-700` | `#2A303C` | — | Đường chia bố cục `1px` mảnh |
| `--border-strong` | `graphite-600` | `#394150` | — | Viền input, viền nút hover |
| `--text-primary` | `graphite-100` | `#F1F5F9` | `16.4:1` | Tiêu đề, giá trị chính, nhãn nút (dịu hơn `#FFFFFF`) |
| `--text-secondary` | `graphite-300` | `#A8B2C1` | `8.5:1` | Nhãn trường thông số, mô tả ngắn, phụ đề |
| `--text-muted` | `graphite-400` | `#8994A4` | `5.9:1` / `4.9:1` | Placeholder, nút bị khóa, đơn vị đo (đạt WCAG AA trên mọi bề mặt) |
| `--accent-primary` | `cyan-600` | `#0369A1` | `5.8:1` | Nền nút CTA duy nhất (`Chạy thử đồ`) với chữ `#F1F5F9` |
| `--accent-hover` | `cyan-500` | `#0272AE` | `4.7:1` | Trạng thái hover CTA (đạt WCAG AA ≥ 4.5:1) |
| `--accent-highlight` | `cyan-400` | `#38BDF8` | `9.4:1` | Focus ring, gạch chân tab đang chọn, đường rèm Trước/Sau |
| `--status-ok` | `emerald-500` | `#22C55E` | `8.5:1` | Tư thế đạt chuẩn, đã lưu dataset *(luôn kèm icon + text)* |
| `--status-warn` | `amber-500` | `#F59E0B` | `9.2:1` | Cảnh báo tư thế nhẹ, mask cần kiểm tra *(luôn kèm icon + text)* |
| `--status-error` | `red-500` | `#EF4444` | `5.4:1` | Lỗi đầu vào từ chối, nút Hủy/Xóa *(luôn kèm icon + text)* |

### 2.2. Typography Chuẩn Tiếng Việt Offline

| Vai trò | Font stack (Offline Windows) | Cỡ chữ | Độ đậm | Line-height | Quy tắc sử dụng |
|---|---|---:|---:|---:|---|
| **App Title / Brand** | `Inter`, `Segoe UI Variable`, `Segoe UI` | `15px` | `600` | `20px` | Tên ứng dụng `FITQKM` ở Top Bar |
| **Section Heading** | `Inter`, `Segoe UI Variable`, `Segoe UI` | `13px` | `600` | `18px` | Tiêu đề nhóm trong Inspector (Sentence case, KHÔNG ALL-CAPS) |
| **UI Body / Controls** | `Inter`, `Segoe UI Variable`, `Segoe UI` | `12.5px` | `400/500` | `18px` | Nhãn nút, Dropdown, Segmented, thông báo lỗi tiếng Việt |
| **Caption / Hint** | `Inter`, `Segoe UI Variable`, `Segoe UI` | `11px` | `400` | `15px` | Mô tả phụ dưới ô điều khiển, cảnh báo miễn trừ size |
| **Telemetry / Metrics** | `JetBrains Mono`, `Cascadia Mono`, `Consolas` | `11.5px` | `500` | `16px` | **CHỈ dùng cho số liệu** (`tabular-nums`: `24.6s`, `ΔE00 1.17`, `4.86 GB`, `768×1024`) |

### 2.3. Thang Khoảng cách & Bo góc (Density 8/10)
- **Spacing:** `2px` (`2xs`) · `4px` (`xs`) · `8px` (`sm`) · `12px` (`md`) · `16px` (`lg`) · `24px` (`xl`).
- **Radius:** `4px` (badge, thumbnail nhỏ) · `6px` (nút, input, segmented item) · `8px` (thẻ ảnh, panel nổi) · `10px` (modal editor).
- **Icons:** 100% vector SVG nét mảnh `1.5px` (Lucide/Feather), kích thước `14–16px`, **tuyệt đối không dùng Emoji làm icon** (`ui-ux-pro-max` Pre-Delivery Checklist).

---

## 3. Đặc tả Tương tác & Luồng Sản phẩm (`product-design`)

### 3.1. Ma trận chọn Control chuẩn Cardinality (`rule/control-matches-cardinality`)

| Tham số | Số lựa chọn | Control bắt buộc | Lý do (`product-design`) |
|---|---:|---|---|
| **Động cơ (Engine)** | 3 (`CatVTON` / `Nét cao` / `Classic DIP`) | **Segmented Control** | 3 lựa chọn tĩnh loại trừ nhau — luôn nhìn thấy ngay ước lượng thời gian mà không phải click mở dropdown. |
| **Chế độ mặc** | 3 (`Tự động` / `Thay áo` / `Mặc ngoài`) | **Segmented Control** | So sánh tức thì Replace vs Layer Mode. |
| **Chế độ xem sân khấu** | 3 (`Kết quả` / `Rèm Trước–Sau` / `So sánh A/B`) | **Segmented Control** | Chuyển chế độ trực quan 1 click ngay trên thanh công cụ sân khấu. |
| **Khung hình CatVTON** *(Research)* | 2 (`Full-Frame` / `ROI Crop`) | **Segmented Control** | 2 lựa chọn đối chứng trực tiếp. |
| **Loại áo** / **Phân vùng SP** / **Màu sắc** / **Warp** / **Inpaint** / **Composite** | 4–14 | **Dropdown (QComboBox)** | Danh sách dài >3 mục. |
| **Chế độ nghiên cứu** / **Bảo toàn Logo** / **Đồng bộ Zoom** | 2 (On/Off) | **Toggle Switch** | Trạng thái nhị phân bật/tắt tức thì. |
| **Tác vụ chính** | 1 (`Chạy thử đồ`) | **Single Primary Button** | Duy nhất 1 CTA nổi bật trên toàn màn hình (`rule/one-primary-action`). |

### 3.2. Bảo toàn thao tác, Khả năng đảo ngược & Phím tắt (`rule/*`)
- **Mọi cử chỉ đều có nút bấm & phím tắt tương đương (`rule/gesture-has-control-alternative`, `rule/keyboard-complete-flow`):**
  - Zoom/Pan chuột ↔ Nút `−`, `Fit`, `100%`, `+` và phím `Ctrl + / − / 0`.
  - Kéo thanh rèm Trước/Sau ↔ Giữ phím `Space` để lật nhanh ảnh gốc (chuẩn Lightroom) hoặc bấm tỷ lệ `0% / 50% / 100%`.
  - Kéo thả khớp Pose ↔ Click chọn khớp rồi dùng phím mũi tên dịch chuyển chính xác `1px`.
- **Inline trước Modal (`rule/inline-before-modal`, `rule/no-nested-modals`):**
  - Toàn bộ tham số Research Mode mở rộng *inline* ngay trong Right Inspector.
  - Modal chỉ dùng cho 2 tác vụ tập trung không gian lớn: **Trình sửa Mask** và **Trình sửa Khung xương 17 khớp** — tuyệt đối không mở modal lồng modal.
- **Tính trung thực của Undo & Xác nhận (`rule/destructive-proportional`, `rule/undo-only-when-honest`, `rule/name-object-scope-consequence`):**
  - Xóa chỉnh tay tạm thời: thực hiện ngay không hỏi "Bạn có chắc không?", kèm thanh thông báo **Hoàn tác** khôi phục nguyên trạng 100%.
  - Ghi mẫu đã chỉnh tay vào `datasets/human_feedback/`: hiển thị rõ đối tượng, định dạng đầu ra (`PNG + YOLO .txt + SHA-256`) và không ghi đè dữ liệu gốc.
- **Giữ nguyên đầu vào khi lỗi (`rule/preserve-user-input`):** Ảnh lỗi Pose hoặc bấm Hủy giữa chừng không bao giờ xóa ảnh sản phẩm hay thông số người dùng đã chọn.

### 3.3. Đầy đủ 8 Trạng thái Hệ thống (`rule/cover-reachable-states`)

| # | Trạng thái | Biểu hiện trên Sân khấu & Inspector | Hành động tiếp theo / Khôi phục |
|---|---|---|---|
| 1 | **`Empty`** (Chưa có ảnh) | Sân khấu hiện 2 thẻ kéo-thả (*Người mẫu* + *Sản phẩm*) nêu ngắn gọn điều kiện ảnh + khay mẫu demo nhanh ở Left Rail (`rule/empty-state-action`). | Kéo thả file, bấm `Chọn ảnh`, hoặc bấm 1 ảnh mẫu demo. |
| 2 | **`Partial Ready`** (Mới có 1 ảnh) | Sân khấu xem trước ảnh đã nạp; nút `Chạy thử đồ` tắt kèm chú thích `"Chọn thêm ảnh sản phẩm để chạy"`. | Chọn ảnh còn thiếu. |
| 3 | **`Ready`** (Đủ 2 ảnh) | Sân khấu chia đôi gọn xem trước Người mẫu & Sản phẩm; nút `Chạy thử đồ` sáng màu Ice Cyan kèm thời gian dự kiến (`~25s` hoặc `~1.5s`). | Bấm `Chạy thử đồ` (`Ctrl+Enter`) hoặc mở chỉnh tay Mask/Pose. |
| 4 | **`Running` (25–45s)** | Nhãn nút giữ ổn định (`rule/loading-stable-labels`); sân khấu phủ thanh tiến trình **5 chặng có tên cụ thể** (`1. Tách áo → 2. Khung xương → 3. CatVTON bước k/20 → 4. Màu CIELAB & Logo → 5. Hoàn tất`) + bộ đếm thời gian & ETA (`rule/loading-state-specific`). | Nút **`Hủy tác vụ`** luôn khả dụng; hủy xong quay sạch về `Ready`. |
| 5 | **`Pose Warning`** (Cảnh báo nhẹ) | Banner hổ phách (icon + thông điệp cụ thể góc lệch vai/tay) ở đầu sân khấu; KHÔNG hiện raw exception. | **`Sửa khung xương`** (mở Pose Editor) hoặc **`Vẫn chạy thử đồ`**. |
| 6 | **`Input Rejected / Error`** (Lỗi nặng) | Banner đỏ (icon + nguyên nhân rõ + cách sửa theo `rule/error-states-recovery`); giữ nguyên ảnh còn lại (`rule/preserve-user-input`). | **`Chọn ảnh người mẫu khác`** hoặc **`Mở trình sửa khung xương`**. |
| 7 | **`Completed`** (Có kết quả) | Sân khấu hiển thị ảnh kết quả (mặc định bật **Rèm kéo Trước/Sau**); thanh telemetry đáy hiển thị `Engine · Thời gian · VRAM · ΔE00 · Visual Fit`. | Kéo rèm, Zoom, **`Ghim làm Bản A`**, **`Lưu kết quả`**, hoặc bật *Research Mode* xem filmstrip 6 lớp trung gian. |
| 8 | **`Compare A / B`** | Sân khấu chia đôi `Bản A (Đã ghim)` | `Bản B (Hiện tại)` với **Sync Zoom/Pan 60fps** + bảng đối chiếu chỉ số gọn ngay phía dưới. | Đảo `A ↔ B`, đổi mức zoom `2.5× / 4×`, **`Xuất ảnh so sánh PNG`**. |

---

## 4. Kiến trúc Bố cục Desktop (`1320×860`, tối thiểu `960×660`)

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ [Top Bar · 44px · #13161B · hairline bottom]                                                    │
│  ■ FITQKM   │  [● Studio Thử đồ]  [Kiểm tra Người]  [Kiểm tra Sản phẩm]  │  [Research ●]  RTX   │
├───────────────┬─────────────────────────────────────────────────────────┬───────────────────────┤
│ Left Rail     │ Center Stage (#0E1013 · Color-Neutral Canvas)           │ Right Inspector       │
│ 216px (180px  │ ┌─────────────────────────────────────────────────────┐ │ 304px (272px @960px)  │
│ @960px)       │ │ [Kết quả | ● Rèm Trước–Sau | So sánh A/B]  [− 100% +]│ │ (#13161B)             │
│               │ ├─────────────────────────────────────────────────────┤ │                       │
│ ĐẦU VÀO       │ │                                                     │ │ Động cơ               │
│ ┌───────────┐ │ │                                                     │ │ [●CatVTON|Nét|Classic]│
│ │ Người mẫu │ │ │            ẢNH TRƯỚC     ┃     ẢNH SAU              │ │                       │
│ │  (3:4)    │ │ │             (Gốc)        ┃    (Thử đồ)              │ │ Chế độ mặc            │
│ └───────────┘ │ │                          ◈                          │ │ [●Tự động|Thay|Ngoài] │
│ [Pose][Mask]  │ │                    (kéo rèm 1px)                    │ │                       │
│               │ │                                                     │ │ Loại áo               │
│ ┌───────────┐ │ │                                                     │ │ [ Tự động         ▾ ] │
│ │ Sản phẩm  │ │ │                                                     │ │                       │
│ │  (3:4)    │ │ └─────────────────────────────────────────────────────┘ │ Bảo toàn màu & Logo   │
│ └───────────┘ │ [Telemetry Strip · 32px · Mono]                         │ [ Adaptive CIELAB ▾ ] │
│ [Sửa Mask]    │  CatVTON Full · 24.6s · 4.86 GB · ΔE00 1.17 · Fit 91/100│ [●] Bảo toàn Logo 3D  │
│               │                                                         │                       │
│ MẪU DEMO      │ (Khi bật Research Mode -> hiện Filmstrip 108px tại đây) │ (Khi bật Research ->  │
│ [▪][▪][▪][▪]  │ [Mask SP][Mốc áo][Pose][Agnostic][Bảo vệ][Trước/Sau]   │  mở inline tham số    │
│               │                                                         │  CatVTON / DIP / Phom)│
│               │                                                         │ ───────────────────── │
│ Dataset:      │                                                         │ [  ▶ Chạy thử đồ  ]   │
│ P:0 S:0 N:0   │                                                         │ [Ghim A] [Lưu ảnh]    │
└───────────────┴─────────────────────────────────────────────────────────┴───────────────────────┘
```

### Quy tắc đáp ứng khi thu nhỏ cửa sổ về `960 × 660`
- Left Rail co từ `216px` → `180px` (có nút thu gọn thành thanh icon `44px` để nhường tối đa diện tích cho Center Stage).
- Right Inspector co từ `304px` → `272px` (chỉ bật thanh cuộn dọc khi Research Mode mở rộng; User Mode vừa khít 100% chiều cao `660px` không cần cuộn).
- Center Stage luôn đảm bảo bề rộng tối thiểu `>= 500px` (`960 - 180 - 272 = 508px`).

---

## 5. So sánh & Đề xuất UI Framework Python Desktop

| Tiêu chí | Phương án A: **PySide6 + QSS Token Thuần** *(Khuyến nghị)* | Phương án B: **CustomTkinter** | Phương án C: **Giữ Tkinter + ttk (Dark)** |
|---|---|---|---|
| **Độ tinh xảo Linear / Lightroom** | **Xuất sắc (9.5/10):** Hairline `1px` sắc nét, bo góc anti-aliased, Segmented Control & Switch đẹp chuẩn studio, SVG icon vector sắc nét. | Khá (6.5/10): Bo góc đôi khi răng cưa ở nền tối, ít control dạng studio. | Thấp (4.5/10): Combobox/Scrollbar `clam` vẫn mang dáng thập niên 2000. |
| **Typography tiếng Việt & HiDPI** | **Xuất sắc:** Subpixel rendering mượt, tự nhận Windows scaling 125%–200%, nhúng được font `.ttf` offline. | Trung bình: HiDPI đôi khi hơi mờ trên Windows scaling lẻ. | Trung bình–Kém trên màn hình 125%/150% DPI. |
| **Sân khấu Ảnh (Zoom/Pan, Rèm Trước/Sau, Sửa Mask/Pose)** | **Xuất sắc:** `QGraphicsView` + `QPainter` 60fps, kéo-thả file từ Windows Explorer, giữ `Space` lật ảnh gốc tức thì. | Kém: Vẫn chạy trên `tk.Canvas` cũ, không có Drag&Drop native. | Kém: Vẫn `tk.Canvas`, vẽ rèm kéo Trước/Sau và cọ vẽ sẽ dễ giật trên ảnh lớn. |
| **Tài nguyên trên RTX 3060 / 11 GB RAM** | ~110 MB RAM, 0 MB VRAM (an toàn tuyệt đối, không ảnh hưởng CatVTON 4.9 GB VRAM). | ~65 MB RAM. | ~45 MB RAM. |
| **Cài đặt & Offline** | Cài 1 lần `pip install PySide6` (~150 MB), **chạy 100% offline**, giấy phép LGPLv3. | `pip install customtkinter` (~3 MB), offline. | Có sẵn (0 cài thêm). |
| **Tích hợp kiến trúc hiện tại** | **Rất sạch:** Tái sử dụng **100% backend** (`core/controller.py`, `processing.py`, `core/feedback_dataset.py` không sửa 1 dòng logic!), chỉ viết mới lớp UI `ui_qt/` hoặc thay thế `desktop.py`. | Sửa lại toàn bộ `desktop.py` & `desktop_widgets.py`. | Chỉ đổi màu theme, không đổi được đẳng cấp trải nghiệm. |

> **Lưu ý quan trọng về stack `pyside6-qss` (`ui-ux-pro-max`):** Tài liệu `pyside6-qss` trong `ui-ux-pro-max` cảnh báo nếu dùng thư viện bên thứ ba `qfluentwidgets` thì **không được ghi đè global `setStyleSheet`**. Tuy nhiên, vì FITQKM theo phong cách **AI Vision Studio / Lightroom / Linear** (nền Graphite trung tính + 1 màu Ice Cyan + hairline `1px`) chứ không phải Windows Fluent/Mica, **dùng `PySide6` thuần với 1 bảng `theme.qss` sinh trực tiếp từ `design-system/fitqkm/tokens.json` là lựa chọn tối ưu, nhẹ nhất và kiểm soát thẩm mỹ 100%!**
