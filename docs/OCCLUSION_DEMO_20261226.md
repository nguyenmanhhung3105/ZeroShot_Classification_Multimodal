# Giải thích demo bằng che vùng và xóa cụm chữ

Luồng live chuyển từ Integrated Gradients sang `occlusion_deletion_v1`.
Mặc định che lần lượt 36 vùng (6×6), có thể chọn 4×4 hoặc 8×8;
đồng thời xóa từng từ/cụm hai từ của tiêu đề (tối đa 24 cụm tự động).
Mỗi phép đo gọi lại pipeline phân loại và lưu điểm trước/sau của mọi nhãn.
Không đổi checkpoint, trọng số hoặc cấu hình thí nghiệm.

Màu xanh: vùng/cụm đang nâng điểm nhãn được chọn; màu cam: đang hạ điểm.
Đây là độ đổi điểm khi che/xóa, không phải phát hiện vị trí chỉnh sửa,
không bảo đảm trùng vật thể người xem mong đợi. Điểm các vùng không cộng
thành điểm dự đoán vì các phép che/xóa có thể tương tác.

UI bỏ mục “Quy ước đọc kết quả”, bảng phân rã và chẩn đoán IG ở kết quả mới.
Chọn vùng hoặc cụm chữ để xem điểm trước/sau và nhãn có thay đổi không.
Bản ghi IG cũ vẫn được đọc theo định dạng cũ, không chuyển thành kết quả mới.

Ngân sách hiện tại vẫn là 120 giây mỗi phương pháp. Nếu chưa đo xong,
chỉ hiển thị vùng đã đo và báo tiến độ; không gán 0 cho vùng chưa đo.
Đây không phải cam kết chạy hết mọi ảnh trong 120 giây.

Kiểm thử CPU: 5 test phép che/xóa với đáp án biết trước, 8 test đường demo
(gồm truyền tùy chọn 8×8/cụm hai từ), DOM tương tác và 3 test đồng bộ nguồn
với web/runtime đạt. Build web thành công. Không nạp mô hình thật hoặc bật
GPU local trong lượt sửa này; chưa chứng nhận chất lượng heatmap trên
MetaCLIP2 pretrained. Runtime đã đóng gói mã mới; cần khởi động lại worker
Kaggle với runtime mới khi triển khai, không chỉ cập nhật giao diện Vercel.
