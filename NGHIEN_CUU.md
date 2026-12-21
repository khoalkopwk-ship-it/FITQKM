# Thiết kế thí nghiệm và giới hạn của bản thử áo

## 1. Câu hỏi nghiên cứu

Với một ảnh người đứng thẳng và một ảnh áo, biến dạng theo bộ phận và phân vùng phần áo thừa cải thiện bao nhiêu so với co giãn theo hộp bao? Đánh giá riêng trường hợp đổi độ dài tay. Phạm vi gồm áo thun kín thân, cổ tròn, tay ngắn hoặc dài, nền đơn sắc, tay buông tách thân, thấy cổ tay và gấu. Loại áo khoác mở, áo xuyên thấu, crop top, tay bắt chéo, ảnh nghiêng. Không suy ra size thật, độ bó hoặc vật lý vải từ một ảnh.

Ảnh mẫu 331 × 549 có tay gần sát sườn. Nách và mép tay trong chỉ cách nhau vài pixel. Mốc khởi tạo mô phỏng khung này. Sai lệch 5 px có thể kéo nền vào nách. Ảnh mẫu đang mặc tay ngắn nên cần thêm ảnh tay dài để kiểm chứng chiều thay khó nhất.

## 2. Đối chiếu hai repo

- [Mini-U-Net, nhánh pha-agent-v1](https://github.com/khoalkopwk-ship-it/Mini-U-Net/tree/pha-agent-v1), bản đọc 1f4d5a8a2dc18791d9827ded55e5753277382216. processing/segmentation.py có nhánh alpha, tách nền cổ điển và Mini U-Net. processing/target_geometry.py phân tích contour và bám hướng tay theo pose. processing/pipeline.py hỗ trợ nhiều phép warp và kiểm tra lưới. processing/restore.py có ngưỡng phủ 0,85, vùng bảo vệ, lấy mẫu Lab, tạo sắc độ tay, Telea và tùy chọn LaMa. processing/blending.py xử lý alpha và bóng tiếp xúc. docs/LIMITATIONS.md nêu rõ phần da bị che chỉ được ước lượng. Đồ án dùng cách chia vùng tương tự, viết lại phép warp và thay bộ phân đoạn bằng YOLO26s-seg tùy chọn. Bản chạy hiện tại dùng mốc và cọ thay bộ pose/parsing tự động, màu RGB trung vị thay Lab, nền trơn thay LaMa.
- [FitDiT](https://github.com/BoyuanJiang/FitDiT), gradio_sd3.py phối hợp DWPose, parsing và tạo mask trước khi sinh ảnh. [Bài báo](https://arxiv.org/abs/2411.10499) dùng đặc trưng áo, hàm mất mát miền tần số và mask nới rộng khi học để hạn chế kéo áo phủ kín vùng chỉnh sửa. Bài học áp dụng là tách phạm vi được sửa khỏi hình dáng đích và đo riêng chi tiết chữ. Nới mask đơn thuần không tái hiện phương pháp học của FitDiT. Không huấn luyện DiT trong đồ án.
- [Ultralytics](https://docs.ultralytics.com/tasks/segment/) công bố YOLO26s-seg có 10,4 triệu tham số. Checkpoint COCO cần tinh chỉnh cho lớp upper. Áo cũ và áo mới là vai trò của hai đầu vào, cùng một lớp. Vùng cần bù phụ thuộc cả hai ảnh sau căn chỉnh nên tính bằng phép toán mask.

## 3. Thuật toán hiện có

1. Lấy O từ ảnh người, S từ sản phẩm. Mốc thủ công tạo mask dự phòng. Ánh xạ ngược 11 tam giác của cổ, thân, hai tay bằng tọa độ barycentric. Nội suy song tuyến tính RGB nhân alpha trước khi chia lại để giảm quầng. Chặn tam giác đảo hướng và suy biến. Vẫn có thể tự giao giữa các tam giác xa nhau.
2. Với alpha sau warp A và vùng bảo vệ P, đặt N = [A ≥ 0,85] ∖ P. Phần lộ R = O ∖ (N ∪ P). Áo mới vẫn được phép phủ ra ngoài O, nhất là khi đổi tay ngắn sang tay dài. Không xóa toàn bộ O trước khi ghép. R có cả dải biên bán trong suốt.
3. Trong R, dựng trục tay từ trung điểm vai–nách đến cổ tay. Bán kính giảm từ 12,4% xuống 7,5% bề ngang vai, hệ số thực nghiệm cần hiệu chỉnh trên validation. Lấy trung vị RGB cửa sổ 7×7 ở cổ, biến thiên sáng theo tiết diện tròn. Phần cổ dùng hệ số 0,94. Vùng ngoài tay dùng trung vị 5 cột nền gần nhất theo phía trái/phải cùng hàng, giữ pixel gốc ở một phần biên mềm. Mask “Bù nền” là vùng ứng viên. Nếu giữa thân xuất hiện lỗ lớn, web cảnh báo. Phải loại kết quả hở thân khi đánh giá.
4. Lấy độ sáng Y của ảnh người. L = Gaussian(Y·O)/max(Gaussian(O), ε). So với trung vị Y trong O và giới hạn hệ số sáng trước khi nhân cùng một hệ số lên ba kênh áo mới. Làm mềm alpha rồi ghép, chép lại P. Thanh ánh sáng bằng 0 tắt bước truyền sáng. Áo tối có thể làm mất thông tin nếp gấp, logo lớn trên áo cũ có thể in bóng sang áo mới.

## 4. Lỗi cần kiểm tra và hướng cải tiến chưa triển khai

| Hiện tượng | Nguyên nhân cần kiểm chứng | Thử nghiệm tiếp theo |
|---|---|---|
| Tay giống nhựa, lệch màu | Cổ trong bóng, thiếu khuỷu và lông tay | Ưu tiên ảnh tham chiếu cùng người mặc tay ngắn, đăng ký theo vai–khuỷu–cổ tay. Nếu thiếu, lấy mẫu Lab nhiều vùng và đo chênh tại cổ tay |
| Tay quá to hoặc bị cụt | Tay áo rộng hơn tay thật, cổ tay lệch | Thêm mốc khuỷu, đo rộng cổ tay, xem riêng mask da và nền |
| Còn viền áo cũ, quầng trắng | Sai phân đoạn hoặc nền sản phẩm dính biên | So sánh đóng hình thái bán kính 1–3 px với mask gốc, bảo vệ khe nách, khử màu nền viền |
| Sọc gãy, chữ giãn | Hai tam giác kề có độ co khác nhau | Cố định vùng logo bằng biến đổi đồng dạng, so sánh với TPS có điều chuẩn và kiểm tra gập |
| Mất tóc, dây đeo, ngón tay | Thứ tự che khuất | Tô P và kiểm tra sai khác pixel. Tự động hóa bằng parsing nếu còn thời gian |
| Áo trông phẳng | Thiếu bóng dưới tay, thiếu nếp mới | Thử bóng tiếp xúc hẹp theo khoảng cách đến cửa tay, hạn chế bóng trên da và logo |
| Nền lặp hoặc mất quần | Nền nhiều chi tiết, gấu mới cao | Từ chối ca ngoài phạm vi. Dùng inpainting cục bộ cho lỗ nền hẹp, không dùng tô nền để giả da bụng |
| Nhầm áo trắng với nền | Tương phản thấp | Thêm ví dụ khó trong train, tách kết quả theo độ tương phản, cho duyệt mask |
| Màu áo sai | Ánh sáng khác nhiệt độ màu, kênh RGB bão hòa | Dùng bảng màu khi chụp, thử xử lý RGB tuyến tính, so sánh ΔE00 vùng vải đồng nhất |
| Sai tỷ lệ sản phẩm | Thiếu kích thước thật | Ghi rõ ảnh chỉ minh họa kiểu dáng, yêu cầu số đo nếu mở rộng sang tư vấn size |

## 5. Dữ liệu và đánh giá

Giả định 7.000 là tổng ảnh gốc, gồm 5.600 ảnh người đứng đúng tư thế và 1.400 ảnh sản phẩm. Chia dự kiến 5.600 train, 700 val, 700 test, mỗi tập giữ gần tỷ lệ 80% người và 20% sản phẩm. Điều chỉnh số lượng theo nhóm để tránh rò rỉ. Nếu yêu cầu cả 7.000 ảnh đều có người, dùng PNG alpha cho toàn bộ sản phẩm và chỉ huấn luyện trên người. Không dùng YOLO trên ảnh trải phẳng khi chưa đánh giá miền đó.

[VITON-HD](https://github.com/shadow2496/VITON-HD) cung cấp cặp ảnh nữ chính diện và áo phục vụ nghiên cứu. Lọc thủ công tư thế, không giả định đủ ảnh giống mẫu nam. Bổ sung ảnh nam tự chụp có đồng ý, cân bằng màu da, vóc dáng, loại tay, nền và họa tiết. Lưu ID người và mã áo. Giữ mọi ảnh có cùng ID hoặc cùng SKU trong cùng tập, kể cả ảnh tăng cường. Rà ảnh gần trùng và nhãn nách/cổ bằng overlay. Nếu một nhóm liên thông quá lớn, thu lại hoặc loại bớt cặp nối. Gán nhãn phần vải nhìn thấy, loại tóc và da. Không gán vùng da tưởng tượng làm ground truth.

Thiết kế test ghép riêng trong tập giữ lại. Ví dụ 25 người × 4 ca (ngắn–ngắn, ngắn–dài, dài–ngắn, dài–dài). Chụp cùng người mặc áo đích thật, khóa máy và nguồn sáng. Với ca đổi dài sang ngắn, chụp rõ cánh tay làm đối chứng, không đưa ảnh đối chứng vào thuật toán. Đánh giá mốc thủ công và YOLO riêng, ghi thời gian chỉnh tay. Nếu không có ảnh đối chứng, chỉ chấm cảm quan theo thang 1–5 và đo bảo toàn vùng giữ nguyên.

| So sánh cần thực hiện | Chỉ số |
|---|---|
| YOLO trên ảnh người và sản phẩm tách riêng | Mask mAP50–95, IoU, F1 biên với dung sai 2 px cùng độ phân giải |
| A co theo hộp, B lưới, C lưới + bù da, D thêm ánh sáng | Sai số mốc chia chiều rộng vai, tỷ lệ lộ áo cũ, tỷ lệ gập và ca bị từ chối |
| C so với B riêng dài sang ngắn | IoU tay lộ, ΔE00 da sau căn chỉnh và đánh giá tự nhiên mù thứ tự |
| D so với C | Độ rõ logo, tỷ lệ đọc đúng chữ, ΔE00 vải, SSIM vùng áo đã căn chỉnh |
| Tính ổn định | Sai khác tuyệt đối lớn nhất trong P bằng 0, thời gian p50/p95, RAM và VRAM đỉnh |

A–D là kế hoạch đối chứng. Bản web có D và có thể tắt ánh sáng để lấy C. Không dùng SSIM toàn ảnh làm điểm chính vì nền và mặt chiếm tỷ lệ lớn. Không tính ảnh trả về nguyên trạng là thành công. Thử 5 lần làm nóng và ít nhất 30 lần đo cùng kích thước. Tách thời gian xử lý, tải ảnh và thao tác tay. Báo cáo theo từng nhóm, giữ cả ca lỗi. Chưa có chỉ số thực nghiệm trên người thật.

## 6. Phần cứng

Đo VRAM thực bằng nvidia-smi. RAM hệ thống 14 GB và VRAM GPU là hai giới hạn riêng. Ưu tiên CPU cho warp, GPU cho YOLO theo thứ tự hai ảnh. Thử 512 px, batch 1, AMP, workers 0, cache tắt. Nếu ổn mới thử batch 2. Không suy ra mức tiêu thụ bộ nhớ từ số tham số. Theo dõi cả bước validation. Nếu thuê [RunPod](https://docs.runpod.io/get-started), bắt đầu với GPU 16–24 GB cho YOLO khi máy cá nhân thiếu bộ nhớ. FitDiT chỉ nên làm đối chứng tùy chọn sau khi được cấp quyền trọng số, dùng môi trường tách riêng, thử GPU 24 GB với FP16/offload và dự phòng 48 GB nếu thiếu. Đây là mức thử, chưa bảo đảm đủ. Repo giới hạn phi thương mại. Chỉ đưa dữ liệu được phép lên dịch vụ ngoài, tải kết quả về và dừng máy sau khi chạy.
