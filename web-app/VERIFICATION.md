# Kiểm tra luồng kết nối ngày 04/12/2026

Mã đã qua kiểm tra local với dịch vụ giả lập. Chưa cấu hình tài khoản hoặc kiểm thử Vercel, Upstash và Kaggle thật.

## Tương thích với src

`tests/test_compatibility.py` đối chiếu trực tiếp với src nghiên cứu hiện tại:

- Catalog, phương pháp và validator ảnh/tiêu đề giữ nguyên.
- HTML ngoài popup kết nối khớp bản mới lấy từ GitHub; CSS giữ nguyên phần gốc, chỉ nối thêm style cho popup.
- Runtime gồm 21 module Python đúng bản nguồn hiện tại cùng schema/template/config; không chứa trọng số hoặc dataset.

Luồng demo native hỗ trợ zero-shot 2-way/6-way và few-shot 6-way khi có bundle. Không chứng nhận tương đương runner đánh giá cuối hoặc contextual StatA.

## Kết quả

| Kiểm tra | Kết quả |
|---|---|
| 39 unit/integration test | Đạt |
| Line coverage backend | 90% (557/622 dòng thực thi) |
| Ruff cho backend, notebook bootstrap, công cụ và test mới | Đạt |
| Build wheel Python | Đạt; file ở `/tmp/fakeddit-web-dist` |
| Build tài nguyên public và kiểm checksum runtime | Đạt |
| Browser Chromium ở 1365, 768, 390 px | Đạt, popup không tràn ngang |
| Chưa bấm kết nối thì không khởi chạy | Đạt trong API/browser test |
| Tiến trình queued, loading, ready và tự đóng | Đạt trong browser test |
| Đóng/mở lại popup, lỗi có nút thử lại | Đạt trong browser test |
| Reload gửi disconnect beacon | Đạt trong browser test |
| Phiên cuối đóng/mất heartbeat thì supervisor dừng | Đạt với thời gian và tiến trình giả lập |
| Tách lịch sử, ảnh đầu vào và ảnh kết quả theo phiên | Đạt trong integration test |
| Bootstrap dùng một lần; notebook private không chứa key tài khoản | Đạt với launcher giả lập |
| Vercel build/deploy, Redis REST thật, GPU và notebook thật | Chưa chạy |
| Docker build | Chưa chạy |

Ảnh lớn được gửi theo phần. Ảnh dùng để hiển thị bằng chứng cũng đi theo phần, tránh vượt giới hạn response khi có nhiều phương pháp. Browser ghép lại trước khi đưa cho giao diện, giữ dữ liệu gốc. API lịch sử chỉ trả thông tin tóm tắt; khi mở một kết quả, frontend lấy bản đầy đủ của phiên đó.

Ảnh chụp popup trong lần kiểm tra local nằm ở `/tmp/fakeddit-connection-preview/`, không đưa vào Git. Browser test chặn mọi API và trả fixture; không có tác vụ GPU được tạo.

## TDD và lệnh kiểm tra

Test broker được viết trước module và thất bại vì thiếu `backend`. Test API tiếp tục thất bại vì thiếu adapter và `connection.js`, rồi đạt sau triển khai. Không tạo checkpoint commit vì quy tắc dự án chỉ cho commit khi người dùng yêu cầu.

Chạy từ repo cha:

```sh
PYTHONPATH=web-app:web-app/src python -m coverage run --source=web-app/backend -m unittest discover -s web-app/tests
python -m coverage report
python tools/prepare_cloud_worker.py
python web-app/build.py
python web-app/tools/check_deploy.py
python web-app/tests/browser_connection.py
```

Dùng môi trường Python có các dependency dev. Đã kiểm bằng venv riêng ở `/tmp`; giữ môi trường nghiên cứu hiện tại.
Không có type checker riêng được cấu hình; đã kiểm cú pháp Python/JavaScript. Không coi kiểm cú pháp là kiểm kiểu.

## Cấu hình còn thiếu

Chưa có `PUBLIC_ORIGIN`, `KAGGLE_KERNEL_ID`, credential Kaggle, Redis REST URL/token và signing key trong môi trường triển khai. Vì vậy API chưa thể tự chạy notebook thật. Các tên biến và cách nhập trong Vercel có ở `.env.example` và `DEPLOY.md`.

## Tự đánh giá

Đã dùng agent-self-evaluation để rà kết quả và humanizer để sửa câu chữ trong README/DEPLOY (13 mục).

| Tiêu chí | Điểm | Bằng chứng và phần cần bổ sung |
|---|---|---|
| Chính xác | 4/5 | 39 test đạt; chưa xác minh hành vi dịch vụ thật |
| Đầy đủ | 3/5 | Đã có code xuyên suốt, còn bước cấu hình và nghiệm thu tài khoản thật |
| Rõ ràng | 4/5 | Hướng dẫn có biến môi trường và giới hạn; người triển khai vẫn cần tạo Redis |
| Dùng được | 4/5 | Có bộ deploy, test và hướng dẫn; chưa có domain/key để chạy thật |
| Ngắn gọn | 4/5 | Tách hướng dẫn vận hành và bằng chứng kiểm tra; một số cảnh báo cấu hình lặp để tránh push key |

Trung bình 3,8/5. Ưu tiên là nhập cấu hình phía Vercel rồi kiểm một lượt GPU thật; sau đó mới dọn bản nguồn và tài liệu nộp. Người dùng có thể kiểm tra trực tiếp phần code đã xong, nhưng chưa nên coi hệ thống đã vận hành public.
