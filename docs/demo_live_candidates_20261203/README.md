# Ảnh và tiêu đề ứng viên để chạy demo mới

Sau lượt tiếp tục đã có 11 ảnh, chỉ còn Misleading. Bộ hiện có tổng 32 ứng viên, gồm 5 đầu vào Misleading mới ở cuối. Chạy lại lệnh resume sẽ giữ nguyên 11 ảnh và chỉ thử tối đa 5 đầu vào mới này; có một dự đoán mới đúng Misleading thì dừng ngay. Đã kiểm hash, nhãn từ kết quả đã lưu và xem ảnh đầu vào; chưa bảo đảm model native hiện tại dự đoán đúng.

Đã thêm 9 ứng viên mới cho Satire/Parody, False Connection và Misleading, tổng 27. Dùng `--resume outputs/demo_live_selected_20261203_214049 --pause-seconds 5` để giữ 9 ảnh đã có, không thử lại mẫu cũ, không chụp lại mô hình. Các ứng viên bổ sung được kiểm từ kết quả đã lưu; phần `historical_proof` ghi rõ nguồn từng mẫu. Worker vẫn giữ nguyên cấu hình và phải dự đoán mới đúng trước khi chụp.

Bộ này có 18 trường hợp: 2 mẫu binary đã chạy đúng trong phiên demo; 16 ứng viên six-way (tối đa 3/lớp, riêng Manipulated giữ mẫu đã chạy đúng). Ảnh/tiêu đề giữ nguyên. Các mẫu đều có dự đoán đúng trong kết quả final dev hôm trước ở seed 11 của Contextual Zero-shot và Few-shot; không đồng nghĩa worker fusion hiện tại sẽ đúng.

Chạy `.venv/bin/python tools/capture_live_candidates.py` từ root dự án. Script tự upload ảnh và điền tiêu đề qua giao diện, chọn cụm đã rà soát và chạy Kaggle thật. Chụp 4 khung mô hình và toàn trang web cho mỗi mẫu/phương pháp dự đoán mới đúng nhãn gốc. Khi đủ một mẫu đúng của lớp đó, bỏ qua các ứng viên dự phòng của lớp đó. Các job sai được giữ JSON/CSV nhưng không chụp thêm PNG. Dừng khi đủ hoặc hết 18 trường hợp, không lặp vô hạn hay đổi nhãn.

Kết quả lưu ở `outputs/demo_live_selected_<thời gian>/`. Nếu thiếu lớp, manifest và terminal ghi rõ; không bảo đảm tìm đủ với mô hình fusion khác phương pháp hôm trước. Worker hiện chỉ chạy fusion và few-shot 6-way khi có bundle; không dùng kết quả lịch sử thay endpoint Contextual/StatA.
