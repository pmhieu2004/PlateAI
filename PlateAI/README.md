# PlateAI — Chạy nhận diện biển số trên máy của bạn

Web nhận diện biển số Việt Nam từ ảnh, video và camera. Có sẵn model phát hiện,
OCR và phân loại màu/bố cục đã huấn luyện; không cần train lại để sử dụng.
Mỗi nguồn nhận diện chỉ lưu một kết quả tốt nhất. Dữ liệu của mỗi máy được tạo riêng.

## Cài đặt trên Windows

1. Cài và mở [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/).
   Dùng Linux containers/WSL 2 theo hướng dẫn của Docker. Máy cần đáp ứng yêu cầu Docker Desktop;
   nên có RAM từ 8 GB và dung lượng trống cho Docker, ảnh/video và model. Không bắt buộc GPU.
2. Trên GitHub chọn **Code → Download ZIP**, giải nén vào một thư mục riêng; hoặc `git clone` repository.
3. Nhấp đúp **START_WINDOWS.cmd** trong thư mục đã giải nén.
4. Lần đầu script tạo `.env` và in tài khoản/mật khẩu riêng cho máy này. Giữ cửa sổ để đọc mật khẩu.
   Sau này có thể mở `.env` để xem lại. Không đưa file này lên GitHub hoặc gửi cho người khác.
5. Khi thấy `PlateAI is ready`, mở **http://localhost:8000** và đăng nhập.

Lần đầu cần Internet để tải Docker images và thư viện. Các model ONNX đã có trong `models/`.
Việc nhận diện không gọi dịch vụ AI trên đám mây. Không cần tự cài Python, Tesseract hay PostgreSQL trên máy.

## Linux / macOS

Cài Docker Engine + Compose hoặc Docker Desktop và OpenSSL, rồi chạy:

```sh
sh start.sh
```

Script Linux/macOS có cùng cấu hình Docker với bản Windows; chưa được kiểm thử trên mọi máy/kiến trúc.

## Tắt và mở lại

Trong thư mục ứng dụng:

```sh
docker compose stop
docker compose up -d --wait
```

Database và ảnh lưu trong Docker volumes. `stop` hoặc `down` thông thường giữ dữ liệu;
**không dùng `docker compose down -v` nếu muốn giữ lịch sử**. Giữ nguyên `.env` sau lần đầu:
đổi `ADMIN_PASSWORD` trong file không tự đổi mật khẩu tài khoản đã tạo trong database.

## Nếu cổng 8000 đang được sử dụng

Mở `.env`, đổi `APP_PORT=8000` thành `APP_PORT=8080`, chạy lại script và mở `http://localhost:8080`.
Ứng dụng mặc định chỉ lắng nghe trên máy đang chạy; bản này dành cho chạy local.
Webcam trình duyệt phải được người dùng cấp quyền. Camera RTSP phải truy cập được từ môi trường Docker.

## Model đi kèm và giới hạn

- Detector YOLOv11n; OCR SVTR26 Tiny; classifier PlateAI Real Appearance v3.
- Kết quả đánh giá bộ crop của dự án với cơ chế dự phòng: bố cục 98,98% (683 ảnh), màu 97,09% (103 ảnh).
  Đây không phải cam kết độ chính xác trên mọi camera; xem [báo cáo](docs/MODEL_CARD.md).
- Màu xanh/đỏ/ngoại giao còn thiếu dữ liệu kiểm chứng cho classifier mới và tiếp tục dùng bằng chứng màu ảnh.
- `MODELS.json` chứa SHA256 từng model/metadata để kiểm tra tính toàn vẹn.
- Gói dành cho nhận diện, không kèm giao diện huấn luyện và không kèm ảnh, database hay tài khoản của tác giả.
- Thông tin nguồn và giấy phép model: [THIRD_PARTY_MODELS.md](THIRD_PARTY_MODELS.md).

## Đưa gói này lên GitHub

Tạo một repository rỗng trên GitHub, rồi mở Terminal **ngay trong thư mục gói này**:

```sh
git init -b main
git add .
git commit -m "Add runnable PlateAI application and models"
git remote add origin https://github.com/TEN_GITHUB/PlateAI.git
git push -u origin main
```

Thay URL bằng repository của bạn. `.gitignore` đã bỏ qua `.env`, dữ liệu phát sinh và môi trường Python;
các model cần thiết vẫn được đưa lên Git. Không chạy `git add .` ở thư mục tài liệu/dự án gốc của tác giả.

GitHub dùng để chia sẻ mã nguồn; người tải phải chạy Docker trên máy họ. Không cần GitHub Pages hay VPS.
Các model hiện tại đều nhỏ hơn giới hạn file Git thông thường. Có thể đính kèm gói ZIP này vào GitHub Releases.

Chủ repository quyết định giấy phép cho mã ứng dụng trước khi công khai. Gói giữ riêng văn bản giấy phép
AGPL của model bên thứ ba; không tự gán giấy phép mới cho mã ứng dụng của bạn.
