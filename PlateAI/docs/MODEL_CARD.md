# PlateAI Real Appearance v3 — 27/11/2026

Đã huấn luyện và kích hoạt model phân loại màu nền và bố cục 1 dòng / 2 dòng.
Hai đầu ra có ngưỡng tin cậy riêng; web giữ cơ chế dự phòng khi model chưa đủ bằng chứng.

## Dữ liệu và huấn luyện

- Nguồn chính: [Vietnam License Plate Segment Datasets, hoanglvuit](https://huggingface.co/datasets/hoanglvuit/Vietnam_License_Plate_Segment_Datasets).
  4.578 ảnh xe với polygon BSD/BSV; cắt được 5.146 vùng biển sau khi bỏ crop trùng hoàn toàn.
  Nhãn bố cục lấy từ annotation gốc, không dùng dự đoán của model làm nhãn.
- Bổ sung 7 ảnh biển thật từ [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:License_plates_of_Vietnam).
  Tên file, trang nguồn, giấy phép CC và nhóm cùng biển số nằm trong `split-manifest.json`.
  Ảnh lịch sử nền xanh lá bị loại khỏi bộ màu hiện hành.
- 640 crop nguồn chính được trợ lý kiểm tra màu trực quan trên contact sheet; thêm 7 ảnh Commons có nhãn màu.
  Đây **không phải nhãn được chuyên gia độc lập thẩm định**. Các crop mờ hoặc màu không rõ bị bỏ nhãn màu.
- 3.518 crop thật dùng huấn luyện, 952 crop xác thực, 683 crop kiểm tra cuối.
  Có thêm 3.000 ảnh tổng hợp thuộc tập **train** của lần huấn luyện trước để bổ sung màu hiếm;
  ảnh tổng hợp không được tính vào các tỷ lệ kiểm tra ảnh thật bên dưới.
- Nhóm ảnh bằng SHA256 ảnh nguồn, pHash crop và chuỗi OCR tin cậy trước khi chia tập.
  Không có giao nhau giữa các **nhóm tự động phát hiện**. Cách nhóm này không bảo đảm nhận ra mọi ảnh cùng xe:
  kiểm tra bổ sung phát hiện biển xanh 51A4032 ở cả train và validation do OCR đọc khác nhau.
  Vì thế không dùng kết quả màu xanh để phê duyệt đầu màu xanh của model. Hai ảnh xanh trong test là hai bố cục
  của một biển Commons khác (65A00450), được giữ chung một nhóm test.
- CNN nhỏ, đầu màu và đầu bố cục riêng; đầu bố cục sử dụng thêm tỷ lệ crop.
  Khởi tạo từ CNN huấn luyện tổng hợp trước đó. AdamW, seed 1227, batch 96, CPU 4 luồng.
- Chạy 12 epoch, dừng khi điểm xác thực không tăng trong 5 epoch; chọn checkpoint epoch 7.
  Tập kiểm tra cuối không được dùng để chọn checkpoint hoặc điều chỉnh ngưỡng.

## Kết quả trên cùng tập kiểm tra ảnh thật

| Cách phân loại | Màu: 103 ảnh có nhãn | Bố cục: 683 ảnh |
|---|---:|---:|
| Pixel màu + tỷ lệ crop trước đây | 98/103 — 95,15% | 653/683 — 95,61% |
| Đầu ra trực tiếp của CNN mới | 103/103 — 100% | 682/683 — 99,85% |
| **Cơ chế đang triển khai: model + ngưỡng + dự phòng** | **100/103 — 97,09%** | **676/683 — 98,98%** |

Phần màu kiểm tra gồm 77 biển trắng, 24 biển vàng và 2 ảnh biển xanh (cùng một đăng ký).
Không có mẫu kiểm tra thật biển đỏ hoặc trắng ký hiệu đỏ NG/QT. Con số 100% của CNN
không phải cam kết chính xác cho mọi màu, mọi camera hay điều kiện ngoài thực tế.
Nhãn và thiết bị chụp thuộc phạm vi nguồn dữ liệu này; chưa có đánh giá tại một bãi xe độc lập.

Bộ 10 crop cũ của ứng dụng được kiểm tra riêng: màu 10/10, bố cục 9/10.
Một crop biển xanh rất nhỏ và mờ (008.jpg) vẫn bị nhầm bố cục; bộ này không phải test độc lập
và nhãn xuất từ trạng thái xác nhận của ứng dụng, không được thẩm định lại toàn bộ.

## Cơ chế đã đưa vào web

- Đầu màu mới chỉ được chấp nhận với lớp trắng/đen hoặc vàng/đen và xác suất ≥ 0,90.
  Giữ bằng chứng pixel khi màu xung đột rõ; đánh dấu cần kiểm tra khi có xung đột.
- Đầu bố cục được chấp nhận độc lập khi xác suất ≥ 0,85; nếu không đủ, giữ dự phòng.
- Xanh, đỏ và ngoại giao tiếp tục dùng bằng chứng màu ảnh cùng ký hiệu OCR.
  Không ghi đè chữ đỏ NG/QT bằng dự đoán chữ đen của đầu màu nền trắng.
- Nhận diện ảnh/video/camera và thao tác sửa bounding box đều dùng cơ chế mới.
- Trang **Cấu hình AI** hiển thị tỷ lệ **vận hành có dự phòng**; không dùng tỷ lệ CNN thô để mô tả kết quả web.
- Quy tắc chỉ lưu một kết quả tốt nhất của mỗi lần nhận diện được giữ nguyên.

## Kiểm chứng và tệp

- ONNX 459.561 byte; sai khác logits PyTorch/ONNX tối đa 9,54e-7.
- Thời gian riêng suy luận classifier đo tại máy phát triển khoảng 0,60 ms trung vị;
  không phải thời gian phát hiện + OCR của toàn bộ video.
- 28 kiểm thử ứng dụng đạt, gồm đầu ra độc lập, fallback khi lỗi, giữ ký hiệu ngoại giao và chỉ lưu kết quả thắng.
- `report.json`: confusion matrix, dự đoán từng crop, kết quả CNN thô.
- `deployment-evaluation.json`: đánh giá đúng cơ chế chấp nhận/dự phòng đang chạy.
- `activation-receipt.json`: xác nhận nhập model qua API và runtime đang hoạt động.
- `split-manifest.json`, `history.json`, `best.pt`, `plate_appearance.onnx`, `plate_appearance.json`:
  truy xuất nguồn, lịch sử và trọng số.
- SHA256 archive nguồn: `0bda89d129502a4c0f05e7b693b639f655b7eda0a85d2ee6639a0227fd968865`.
  Nguồn Hugging Face không kèm giấy phép cụ thể trong dataset card; không coi đó là giấy phép
  tái phân phối ảnh. Các ảnh nguồn được giữ tại workspace phục vụ đợt huấn luyện này.

Để cải thiện tiếp màu hiếm, cần thêm ảnh xanh/đỏ/NG/QT từ nhiều xe và camera, có người xác nhận
màu nền, màu chữ, số dòng, rồi đánh giá lại theo nhóm xe và camera.
