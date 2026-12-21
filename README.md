# Thử áo trên ảnh tĩnh bằng phân đoạn và biến đổi hình học

Đồ án Xử lý ảnh số. Bản web cục bộ, xử lý từng yêu cầu. Có thể chạy ngay bằng mốc thủ công. Chưa kèm bộ dữ liệu, checkpoint, FitDiT hoặc dịch vụ công khai. Xem NGHIEN_CUU.md trước khi thiết kế thí nghiệm.

## Chạy trên Windows (Python 3.11, PowerShell trong thư mục chứa app.py)

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Mở http://127.0.0.1:8000. Dừng bằng Ctrl+C. Chạy một worker để tránh nạp nhiều bản mô hình. Web gửi ảnh đến máy chạy FastAPI, không có lệnh lưu ảnh người dùng trên máy chủ. Chỉ dùng cục bộ. Nếu đưa lên mạng cần giới hạn dung lượng trước khi đọc request, xác thực, HTTPS, giới hạn tần suất, hàng đợi và chính sách xóa ảnh.

1. Chọn độ dài tay trước khi kéo mốc. Đổi loại tay sẽ đặt lại mốc tương ứng. Tải ảnh người có cùng khung hình với mẫu (đầu tới giữa đùi) và áo trải phẳng, mặt trước, không có móc. Cạnh dài tối đa sau thu nhỏ là 960 px. Với ảnh nhỏ, phóng to cửa sổ không tạo thêm chi tiết.
2. Căn viền áo cũ. Mốc vàng đặt giữa một vùng da đều màu rộng ít nhất 7×7 pixel. Đặt hai mốc xanh vào giữa cổ tay. Kiểm tra cả hai mốc sát nách. Đặt mốc trong cửa tay thấp hơn nách.
3. Trên sản phẩm, căn 13 mốc cùng thứ tự. Theo chiều kim đồng hồ từ cổ bên trái ảnh, qua đáy cổ, cổ phải, vai, hai đầu cửa tay, nách, hai góc gấu, nách, hai đầu cửa tay, vai. Khi tay dài, kéo mốc cửa tay về sát cổ tay áo.
4. Chọn “Áo mới trên người” để chỉnh lưới đích màu cam, nhất là vai, nách, độ rộng và độ dài. Nút sao chép viền chỉ phù hợp nếu hai áo có kiểu gần nhau. Dùng cọ tô phần tóc, tay, phụ kiện cần giữ. Đổi chế độ trước khi chạy lại.
5. Nhấn Thử áo, xem từng mặt nạ trắng, chọn lại Ảnh ghép rồi tải PNG. Nếu có dải nền giữa bụng, tăng độ dài gấu mới hoặc loại ca này. Chế độ mốc chỉ lấy polygon nên có thể lẫn nền quanh áo cong. Chế độ YOLO thay mask cũ và mask sản phẩm ảnh đục, vẫn cần căn lưới. PNG có bất kỳ pixel trong suốt nào sẽ dùng alpha sản phẩm thay YOLO cho ảnh đó.
6. Hình khởi động là đồ họa tự vẽ dùng kiểm tra chức năng. Không dùng hình đó để báo cáo chất lượng YOLO.

## Chuẩn bị và huấn luyện tùy chọn

Tạo manifest.csv UTF-8 với tiêu đề sau. Đường dẫn tính từ CSV. Các dòng minh họa phải thay bằng dữ liệu thật.

~~~csv
image,label,person,sku,split
photos/p01.jpg,labels/p01.txt,P01,A01,train
photos/a01.png,labels/a01.txt,,A01,train
photos/p02.jpg,labels/p02.txt,P02,A02,val
photos/p03.jpg,labels/p03.txt,P03,A03,test
~~~

Mỗi TXT một dòng lớp 0 và các cặp x y chuẩn hóa trong [0,1] bao quanh phần áo nhìn thấy. Ví dụ cú pháp 0 0.2 0.1 0.8 0.1 0.8 0.9 0.2 0.9. Không dùng hộp chữ nhật làm nhãn thật. Một ảnh một áo liền vùng. Chuẩn hóa EXIF trước khi gán nhãn. Chuyển ảnh sản phẩm sang nền đục đồng nhất khi train. Tách nhóm người và mã áo trước khi ghi CSV. Không để trống person trên ảnh người. Script kiểm tra trùng file theo SHA-256 và trùng ID giữa tập, không tự phát hiện ảnh gần giống hoặc lỗi ngữ nghĩa. Dùng thư mục dataset mới cho mỗi lần chuẩn bị.

Cài PyTorch hỗ trợ CUDA theo https://pytorch.org/get-started/locally/ trong cùng môi trường. Lệnh dưới đây dùng Python của .venv.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py train.py --prepare manifest.csv
& $py -m pip install -U ultralytics
& $py -c "import torch; print(torch.cuda.is_available())"
nvidia-smi
& $py train.py --epochs 1 --size 512 --batch 1
& $py train.py --epochs 45 --size 512 --batch 1
~~~

Chỉ chạy huấn luyện khi CUDA trả True. Lần đầu cần mạng để lấy yolo26s-seg.pt. Lấy đường dẫn Checkpoint in cuối lần huấn luyện chính, chép file đó thành best.pt cạnh app.py, khởi động lại web. Chỉ dùng trọng số tin cậy của dự án. Sau khi chốt mô hình, chạy một lần trên tập test.

~~~powershell
& $py train.py --test best.pt --size 512 --batch 1
& $py -m pip freeze > versions.txt
~~~

Nếu hết VRAM, đóng web, giảm size xuống 416, giữ batch 1 và workers 0. Sửa imgsz trong app.py nếu muốn suy luận cùng kích thước. Nếu vẫn thiếu, chuyển train lên GPU thuê, chỉ mang best.pt về. Không chạy đồng thời train và demo. Chưa đo RAM, VRAM hay tốc độ trên RTX 3060.
