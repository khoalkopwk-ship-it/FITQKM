# Gói dữ liệu áo cho bản ThuAo đầu tiên

Giải nén trực tiếp vào D:\ThuAo. Gói chỉ thêm dữ liệu, nhãn, trọng số thử nghiệm, công cụ kiểm tra và huấn luyện. Giữ nguyên app.py, engine.py, train.py, index.html và .venv của bạn. Nếu đã có thư mục upper_data, chọn thư mục trống để tránh trộn dữ liệu.

## Nguồn và phạm vi

- [HR-VITON](https://huggingface.co/datasets/SaffalPoosh/HR-VITON/tree/560b679009650ccaa297638279073c915e8456d1) gồm 11.647 ảnh train. Dùng ảnh người và lớp 5 của image-parse-v3, ghép qua tên tệp bỏ phần mở rộng. Các cột trong cùng hàng đôi khi có mã khác nhau. Không dùng mask áo trải phẳng thay cho áo mặc trên người. [VITON-HD](https://github.com/shadow2496/VITON-HD) chỉ dành cho nghiên cứu, thiên về người mẫu nữ.
- [ATR](https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset/tree/db120bb5c18c146a8fbd2160f7575a288269fe7d) gồm 17.706 ảnh. Dùng lớp 4 của mask. Ảnh đa dạng hơn, có phụ kiện và áo nhiều lớp.
- Dùng trong phạm vi nghiên cứu của môn học. Giữ nguồn trích dẫn. Không có xác nhận quyền thương mại hay phân phối lại công khai. Nhãn upper biểu diễn phần áo nhìn thấy, có thể bao gồm áo sát nách, áo khoác hoặc nhiều lớp. Không có nhãn riêng độ dài tay. Tất cả ảnh là người mặc áo. Sản phẩm trên web nên dùng PNG tách nền thật để tận dụng kênh alpha.
- Tách một đường bao ngoài lớn nhất, loại vùng chạm biên, diện tích dưới 2,5% hoặc trên 62%. Giữ polygon có IoU ít nhất 0,95 với mask nguồn. Đây là kiểm tra chuyển đổi nhãn, không phải độ chính xác mô hình. Sau bước này còn 19.826 ứng viên.
- YOLO26n-pose chạy ở cạnh 256, giữ một người có đủ mốc đầu, vai, khuỷu, cổ tay và hông. Kiểm tra tay xuôi, vai tương đối ngang, loại một số ca ngồi khi thấy đầu gối, kiểm tra đường biên ảnh và loại trùng pHash 64 bit trùng khớp. Xếp ưu tiên theo sai lệch tư thế, cộng 0,17 cho ATR để ưu tiên khung hình gần ảnh mẫu. pose_score trong manifest là sai lệch trước khi cộng, càng thấp càng sát mẫu. edge_support là tỷ lệ điểm biên có độ chênh xám cục bộ ít nhất 14 trong cửa sổ 7×7. Không phải tất cả ảnh đều được duyệt thủ công.
- Ảnh JPEG cạnh dài tối đa 512 px. Nhãn TXT có lớp 0 và các cặp tọa độ chuẩn hóa. Tiền tố h là HR-VITON, a là ATR. Chia nội bộ 80/10/10 theo nguồn, duy trì tách biệt các ảnh đã dùng trong thử nghiệm ban đầu. Thiếu ID người mẫu nhất quán giữa hai nguồn, có thể còn cùng người hoặc cùng kiểu áo ở nhiều tập. Không suy rộng kết quả sang mọi vóc dáng. Nên kiểm tra riêng trên ảnh nam chụp đúng tư thế của đồ án.

## Kiểm tra và huấn luyện tiếp

Mở PowerShell tại D:\ThuAo. Chạy kiểm tra tệp trước. Việc kiểm tra chỉ dùng thư viện chuẩn Python.

~~~powershell
Set-Location D:\ThuAo
$python = ".\.venv\Scripts\python.exe"
& $python upper_train.py
~~~

Để train, dùng môi trường đã có PyTorch CUDA. Nếu chưa cài, chọn bản phù hợp tại https://pytorch.org/get-started/locally/. Cài Ultralytics, kiểm tra CUDA. Dừng web trước khi train trên RTX 3060.

~~~powershell
& $python -m pip install ultralytics==8.4.251
& $python -c "import torch; print(torch.cuda.is_available())"
& $python upper_train.py --train
~~~

Chỉ train khi CUDA trả True. Mặc định mở khóa các lớp, 45 epoch tối đa, batch 1, workers 0, 512 px, AMP. Nếu thiếu VRAM thử thêm --size 416. Lệnh ghi kết quả dưới upper_runs. Nếu chưa có best.pt ở gốc, script sẽ cài checkpoint tốt nhất. Nếu đã có, script giữ nguyên tệp cũ và in đường dẫn mới. Khi đã chốt mô hình, đánh giá một lần trên test bằng đường dẫn thực tế của checkpoint.

~~~powershell
& $python upper_train.py --test .\best.pt
& $python -m uvicorn app:app --port 8000
~~~

Mở http://127.0.0.1:8000, bật YOLO26s-seg. Giao diện gốc vẫn cần căn mốc áo. Mô hình chỉ xác định mask, không tự sinh vùng da hay chỉnh lưới. Chế độ YOLO yêu cầu đúng một vùng áo với ngưỡng 0,35.

## Trọng số và kết quả thử nghiệm


Tập chính gồm 5.464 HR-VITON và 1.536 ATR. Trong 5.600 ảnh train có 4.372 HR-VITON và 1.228 ATR. Mỗi tập val và test có 546 HR-VITON và 154 ATR. Đã xác nhận đủ 7.000 cặp bằng verify_image_label của Ultralytics. Khi so các tập, không thấy ảnh có khoảng cách Hamming giữa hai pHash nhỏ hơn hoặc bằng 3. Chỉ số này có thể bỏ sót ảnh gần trùng.

upper_pilot.pt là trọng số sau fine-tune thử trên CPU, khởi tạo từ yolo26s-seg.pt của Ultralytics v8.4.0. Dùng Python 3.12, torch 2.9.1+cpu và ultralytics 8.4.251. Kích thước 192, batch 16, AdamW, lr0=0,002, freeze=23, 3 epoch. Tập thử nghiệm được lấy trong quá trình lọc, trước khi kiểm tra bổ sung tư thế và trùng ảnh. Trong 1.024 ảnh train và 128 ảnh val thử có 1.017 và 126 ảnh tương ứng được giữ ở train và val chính. 9 ảnh còn lại bị loại ở vòng lọc cuối. Không dùng test chính để chọn trọng số. pilot_split.csv ghi mã ảnh thí nghiệm, pilot_results.csv ghi kết quả theo epoch.

Muốn thử trọng số này trước khi train lại, chạy lệnh sau ở thư mục chứa app.py. Lệnh chỉ thay cách nạp trọng số trong phiên chạy hiện tại, không thay tệp gốc.

~~~powershell
& $python upper_demo.py
~~~

Dùng ảnh người thật, PNG áo có nền trong suốt và đánh dấu YOLO26s-seg. Kích thước mặc định 192 tương ứng huấn luyện thử. Có thể thử --size 512 để so với kích thước gốc. Không dùng điểm của mô hình thử để báo cáo như kết quả huấn luyện đủ 5.600 ảnh. Dự án Ultralytics và trọng số tham chiếu tại https://github.com/ultralytics/ultralytics và https://github.com/ultralytics/assets/releases/tag/v8.4.0, kèm LICENSE_Ultralytics.txt.

## Kết quả thực đo

Chọn epoch 2, mask mAP50 = 0,90947, mask mAP50–95 = 0,64772 trên 128 ảnh validation của lượt thử. Với cùng 128 ảnh sau khi thu nhỏ cạnh dài còn tối đa 512, kiểm tra ngưỡng 0,35, retina_masks bật, tính IoU trung bình và gán 0 nếu số mask khác 1. Ở 192 px, 118/128 ảnh cho đúng một mask, IoU trung bình 0,7668. Ở 512 px chỉ có 54/128 ảnh cho đúng một mask, IoU trung bình 0,0623. Phép đo dùng dự đoán theo lô 8, có thể khác chạy từng ảnh. Giữ mặc định 192 khi chạy upper_demo.py. Không đổi tên upper_pilot.pt thành best.pt cho app.py gốc vì app.py dùng 512. Huấn luyện lại ở 512 trước khi sử dụng luồng web gốc. Đây là kết quả phân đoạn, chưa đo độ tự nhiên của ảnh sau khi ghép.
