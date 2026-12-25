# Kiểm tra sai số attribution local, 26/12/2026

Phạm vi: đồ thị xác định và OpenCLIP nhỏ khởi tạo ngẫu nhiên trên CPU. Không tải checkpoint, không đọc dataset, không chạy MetaCLIP2 thật trên GPU.

## Phát hiện và sửa

Lấy mẫu Gauss–Legendre trên toàn đường tích phân có thể bỏ sót đoạn gradient biến đổi rất gắt. Tăng lưới cố định tới 128 bước vẫn không bảo đảm hội tụ. Tái hiện bằng hàm chuẩn hóa `z / sqrt(z² + epsilon²)` với z đi qua 0; đây là ví dụ số học có nghiệm, không phải bằng chứng nguyên nhân của ảnh Kaggle.

Giữ lưới hiện tại ở 16/32 bước. Nếu nhãn chưa đạt ngưỡng, từ lượt ngân sách 64 bước dùng chia đoạn thích nghi: so chênh lệch điểm tại hai đầu đoạn với tổng tích phân gradient trong đoạn, chia đôi đoạn có sai số cục bộ lớn nhất. Tính gradient thật, không cộng bù sai số vào vùng hoặc từ. Nửa lượt chia đoạn bị hết giờ bị loại, giữ đoạn cha hoàn chỉnh. Giữ ngưỡng hiển thị và điểm phân loại.

## Kết quả tái hiện

| epsilon | Sai số lưới cố định 128 | Sai số bản sửa | Số điểm gradient trong bản giữ lại |
|---|---:|---:|---:|
| 0,01 | 0,133409 | 0,003221 | 60 |
| 0,003 | 1,377998 | 0,004235 | 84 |
| 0,001 | 1,913029 | 0,007672 | 84 |

Điểm dự đoán không đổi. Số điểm trong bảng là lượt giữ lại, không phải tổng chi phí mọi lượt 16/32/64/128. Chia đoạn cần thêm forward để đo hai đầu đoạn, chưa đo tốc độ hoặc bộ nhớ trên GPU thật.

Kiểm tra: 15 attribution, 7 demo explanation, 6 contextual, 4 serving, 9 worker = 41 test Python đạt; DOM và Ruff đạt. Hai cấu trúc OpenCLIP native/CustomTextCLIP nhỏ đều được kiểm. Runtime đóng gói có mã khớp và SHA256 hợp lệ.

## Giới hạn

Không bảo đảm hội tụ với mọi ảnh; ngân sách 30 giây vẫn giữ nguyên. Không tuyên bố nguyên nhân ảnh thực đã xác nhận. Chưa commit, push, deploy hoặc chứng nhận độ trung thực của heatmap. Cần thử runtime trên đúng ảnh và GPU Kaggle; xem `integration_diagnostic` để phân biệt hết giờ và hết ngân sách bước. Khớp tổng đóng góp không tự chứng minh giải thích nhân quả.

## Kiểm tra mở rộng ảnh, tiêu đề và vị trí vùng

Lệnh tái hiện: `.venv/bin/python tools/check_attribution_matrix.py`.
480 trường hợp: hai cấu trúc OpenCLIP nhỏ (native CLIP/CustomTextCLIP), hai seed (7/19), mười ảnh (bốn ảnh tự tạo và sáu raster mẫu của web), hai caption fixture (Anh và Việt có emoji), ba head × hai task. Không có checkpoint; tokenizer fixture; preprocessing resize 28×28 của fixture, không phải preprocessing MetaCLIP2 production. Thời gian một lượt trên máy local khoảng 28,3 giây; không phải ước lượng cho GPU thật.

Kết quả: 480/480 hoàn tất, không có exception/vi phạm hợp đồng; mọi lớp đạt ngưỡng hiển thị. Kiểm tra score parity, offset từ, ảnh raster, bốn ô 14×14, cleanup hook. Các số này không đo accuracy/phát hiện ảnh giả, không chứng nhận chất lượng ngữ nghĩa của heatmap.

Kiểm tra có đáp án tọa độ: ảnh 43×29, vùng trái trên +3, vùng phải giữa −2, các vùng khác 0; emoji +4, từ tiếng Việt −1. Điểm phân bổ khớp độ đổi điểm khi bỏ từng vùng/từ trên scorer cộng tuyến tính. Kiểm tra phủ pixel đúng một lần và bảo toàn tổng ở kích thước 1×1, 17×13, 28×28, 224×224, 229×225, gồm ô sát mép không đủ 14 pixel. Quan hệ deletion bằng attribution chỉ được bảo đảm trong fixture cộng tuyến tính này.

Chưa thể xếp hạng mẫu demo live trên MetaCLIP2. Sáu bản ghi demo có sẵn đều là `saved_result`, evidence chưa tính; không dùng chúng chứng nhận runtime mới. Hai mẫu để ưu tiên chạy xác nhận trên Kaggle: `58wpoj` (ảnh nhà tù, câu ngắn, đối chứng Real/True), `cq1fpso` (ảnh chiếc thang ghép, Fake/Manipulated Content, dễ mô tả trực quan). Đây là ứng viên, chưa phải mẫu được chứng nhận hội tụ hay giải thích đúng trên mô hình thật.

Kết quả chi tiết: `outputs/attribution_local_validation_20261226/matrix-results.json` và `numerics-results.json`. Script chỉ dùng ảnh đóng gói web và ảnh tự tạo, không đọc dataraw/data_process hoặc trọng số. Báo cáo không cam kết heatmap phải tập trung vào vật thể người xem mong đợi.

## Cập nhật chạy live: thích nghi ngay và 120 giây

Theo xác nhận của người dùng: ưu tiên sửa luồng hết giờ, sau đó tăng thời gian. Đường live gọi `refine_integral(..., adaptive_first=True)`, dùng chia đoạn từ lượt đầu (16), không đợi hết lượt cố định 16/32 để đến 64. Engine cấp 120 giây mỗi phương pháp; InferenceService mặc định và giới hạn tối đa 120; capability worker báo 120. Không thay ngưỡng sai số, checkpoint, trọng số hoặc điểm phân loại.

Heartbeat worker mỗi 10 giây tiếp tục gia hạn lease 120 giây; kiểm thử đồng hồ giả 400 giây giữ phiên web và worker hoạt động, kết thúc job thành công. Không tăng lease để che worker chết. Kiểm thử không mô phỏng nghẽn mạng hoặc hành vi CUDA thực.

18 test attribution, 8 demo explanation, 12 broker đạt; DOM và Ruff đạt. Runtime có adaptive-first và 120s ở đúng mã đóng gói, source parity/SHA256 hợp lệ. Chưa triển khai hoặc chạy lại ảnh Kaggle. Khi cập nhật phải khởi động lại worker; ba phương pháp có thể cần khoảng 6 phút cộng thời gian phân loại và trao đổi dữ liệu.
