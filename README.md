# PlateAI

Ứng dụng web nhận diện biển số Việt Nam từ ảnh, video và camera. Đã kèm model phát hiện,
OCR và phân loại màu/bố cục; người dùng không cần huấn luyện lại để sử dụng.

## Tải và chạy trên Windows

1. Cài và mở [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/).
2. Trên trang GitHub này, chọn **Code → Download ZIP**, rồi giải nén.
3. Mở thư mục **PlateAI** bên trong gói đã giải nén, nơi có file `START_WINDOWS.cmd`.
4. Nhấp đúp **START_WINDOWS.cmd** và chờ thông báo `PlateAI is ready`.
5. Mở **http://localhost:8000**. Tài khoản/mật khẩu riêng cho máy được hiển thị trong cửa sổ lần đầu;
   thông tin này cũng nằm trong file `.env` được tạo trên máy bạn.

Lần đầu cần Internet để tải Docker images và thư viện. Dữ liệu được lưu riêng trên máy người dùng.
Gói không chứa ảnh/video, database hay tài khoản của tác giả. Không cần VPS hoặc GitHub Pages.

## Chạy bằng Git

```sh
git clone https://github.com/pmhieu2004/PlateAI.git
cd PlateAI/PlateAI
```

Windows: chạy `START_WINDOWS.cmd`. Linux/macOS: chạy `sh start.sh` sau khi cài Docker Compose và OpenSSL.
Nếu cổng 8000 đã có ứng dụng khác, đổi `APP_PORT` trong `.env` thành 8080 và chạy lại.

Xem [hướng dẫn đầy đủ](PlateAI/README.md) để tắt/mở, giữ dữ liệu và xử lý lỗi.
Thông tin nguồn model và giấy phép nằm trong [THIRD_PARTY_MODELS.md](PlateAI/THIRD_PARTY_MODELS.md).
Kết quả và giới hạn đánh giá: [báo cáo model](PlateAI/docs/MODEL_CARD.md).
