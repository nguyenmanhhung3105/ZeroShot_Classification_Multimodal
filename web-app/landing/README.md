# Trang chủ công khai (landing)

Trang tĩnh HTML/CSS/JS thuần, không build, không gọi mạng. Mọi tài nguyên nằm trong thư mục này.

## Triển khai lên Vercel
1. Import repo, đặt **Root Directory = `landing`**, Framework Preset = *Other*, để trống Build Command và Output Directory.
2. `vercel.json` đã đặt `cleanUrls`, header bảo mật (CSP chỉ cho phép tài nguyên cùng nguồn) và cache cho phông chữ/ảnh.
3. Xem thử cục bộ: `python -m http.server 8080 --directory landing` rồi mở http://localhost:8080.

## Nội dung
- `config.js`: `DEMO_URL` của nút mở VLM Classifier (https://... hoặc đường dẫn bắt đầu bằng `/`). Để trống khi chỉ đưa trang lên Vercel. Gateway Docker tự ghi đè file này thành `/classifier`.
- `cases.js`: 8 ca mẫu lấy từ kết quả đã lưu của web demo (softmax thô, chưa hiệu chỉnh).
- `results.js`: số liệu đánh giá cuối (trung bình ± độ lệch chuẩn, 5 seed) trích từ `experiment-final-v3-{dev,test}-{2way,6way}.json`. Sửa số thì sửa file này.
- `assets/samples/`: 6 ảnh duy nhất của 8 ca (một số ca 2-way và 6-way dùng chung ảnh), ~320 px nên hơi mờ khi phóng.
- `fonts/`: Be Vietnam Pro (SIL Open Font License 1.1), tự host, gồm tập con latin, latin-ext, vietnamese.

## Lưu ý trước khi công khai
- Ảnh và tiêu đề ca mẫu thuộc bộ dữ liệu Fakeddit (bài đăng công khai trên Reddit); trang ghi rõ nguồn và mục đích học tập.
- Trang không chứa tên thành viên, mã số sinh viên, email hay thông tin kết nối. Liên kết GitHub trỏ tới repo hiện tại: kiểm tra repo đã public và chấp nhận hiển thị tên tài khoản chủ repo.
- Đây là bản tĩnh; không thay thế web demo Docker và không chạy suy luận.
