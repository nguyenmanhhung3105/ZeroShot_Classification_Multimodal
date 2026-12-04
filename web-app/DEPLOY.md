# Triển khai Vercel + Kaggle

## Chuẩn bị và GitHub

Cần tài khoản GitHub, Vercel, Kaggle có quyền GPU/Internet và Upstash Redis REST.
Đưa riêng nội dung `web-app/` lên repo web mới (private vẫn được), hoặc dùng monorepo.
Không dùng `git add .` ở repo nghiên cứu vì còn nhiều báo cáo/artifact ngoài phạm vi web.

Kiểm `git status`, `git diff --cached` và danh sách file trước khi push. Không đưa `.env`,
`kaggle.json`, `.vercel/`, key thật hoặc output notebook đã chạy lên Git.
Nếu key từng được commit, xóa file không đủ: cần thu hồi/đổi key.

Runtime đã đóng gói tại `kaggle/runtime.zip`, chỉ có code và config công khai. Không cần
upload dataset huấn luyện hoặc trọng số lên GitHub. Kaggle tải model/tokenizer từ nguồn
công khai, kiểm SHA-256 theo manifest của dự án.

## Upstash Redis

Tạo database, lấy `UPSTASH_REDIS_REST_URL` và `UPSTASH_REDIS_REST_TOKEN` đọc/ghi từ
trang quản trị. Đây là kho trạng thái bắt buộc; trình duyệt không gọi Redis trực tiếp.
Lưu hai biến trong backend Vercel, không đưa vào JS.

## Vercel

Import repo, Root Directory `web-app` (monorepo) hoặc gốc repo (repo web riêng).
Chọn Framework **FastAPI**, Build Command `python build.py`, Output Directory mặc định.
`vercel.json` đặt function 60 giây. Không dùng preset Other của bản landing-only.

Có thể deploy UI lần đầu để lấy domain production, sau đó cấu hình environment và redeploy.
API kết nối sẽ báo chưa cấu hình cho đến khi đủ các biến sau:

| Biến | Giá trị |
|---|---|
| `PUBLIC_ORIGIN` | `https://ten-web.vercel.app`, không có path hoặc dấu `/` cuối |
| `KAGGLE_KERNEL_ID` | `username/private-web-worker`, dùng notebook riêng cho web |
| `KAGGLE_API_TOKEN` | Token từ API settings Kaggle |
| `UPSTASH_REDIS_REST_URL` | HTTPS origin REST database |
| `UPSTASH_REDIS_REST_TOKEN` | Token đọc/ghi Redis |
| `SESSION_SIGNING_KEY` | Chuỗi ngẫu nhiên ít nhất 32 ký tự |
| `REDIS_KEY_PREFIX` | `fakeddit-web:production:v1:`, tách riêng preview/test |
| `MAX_KAGGLE_STARTS_PER_DAY` | `3` mặc định |

Có thể tạo signing key bằng `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Nếu dùng Kaggle key kiểu cũ: để `KAGGLE_API_TOKEN` trống, điền `KAGGLE_USERNAME` và `KAGGLE_KEY`.
Không dùng tên biến frontend như `NEXT_PUBLIC_*`. Không cấp key production cho preview không tin cậy.
Chỉ `.env.example` không có key thật được lưu trong Git. App không tự nạp file `.env`.

Key tài khoản Kaggle chỉ ở backend. Notebook luôn private; mỗi lần chạy chỉ nhận bootstrap
grant dùng một lần, hết hạn sau 20 phút, rồi đổi lấy token chỉ dành cho worker phiên đó.
Grant có mặt trong source notebook private, không nằm trong template/GitHub, và vô hiệu sau
khi dùng. Không đổi notebook thành public hoặc chia sẻ phiên riêng tư.
Username, kernel id, key và log Kaggle không được trả về giao diện người truy cập.

Không phụ thuộc Secrets gắn thủ công: quyền Secrets có thể không đi theo phiên API push.
Không cần chép URL/token và bấm chạy notebook thủ công cho từng lần kết nối nữa.

## Nghiệm thu thật sau cấu hình

1. Mở `/classifier`: chưa có popup và chưa khởi chạy notebook.
2. Bấm Kết nối: popup báo gửi yêu cầu, chờ Kaggle, chuẩn bị/tải mô hình.
3. Nếu lỗi: quản trị viên kiểm log notebook private, API key, Internet và hạn mức GPU.
4. Worker ready thì popup tự đóng. Thử ảnh nhỏ/tiêu đề, cả task 2-way/6-way và mẫu có sẵn.
5. Thử ảnh lớn qua upload từng phần.
6. Mở phiên trình duyệt thứ hai: không thấy lịch sử/ảnh của phiên đầu.
7. Đóng một phiên: không ngắt người còn dùng. Đóng phiên cuối: worker tự thoát sau khoảng chờ README.

Các bước nghiệm thu trên dùng tài nguyên Kaggle thật. Hiện chưa chạy lượt này hoặc cấu hình key thật trên dịch vụ.
Kaggle có thể xếp hàng/từ chối GPU; không cam kết kết nối tức thời hoặc chạy 24/7 miễn phí.

## Few-shot tùy chọn

Mặc định worker zero-shot native của src, giữ nguyên model/prompt và validator. Few-shot 6-way
cần bundle có protocol/runtime/checksum tương thích trong dataset Kaggle private.
Đặt `KAGGLE_DATASET_SOURCES=["owner/dataset"]` và
`KAGGLE_FEWSHOT_BUNDLE_PATH=/kaggle/input/dataset/duong-dan-bundle` trong environment.
Worker dùng kiểm tra bundle gốc, không bỏ checksum hoặc ép tương thích.
Few-shot 2-way/contextual theo runner cuối chưa nằm trong hợp đồng demo này.

## Tài liệu nền tảng

- [Vercel FastAPI](https://vercel.com/docs/frameworks/backend/fastapi)
- [Giới hạn payload Vercel](https://vercel.com/kb/guide/how-to-bypass-vercel-body-size-limit-serverless-functions)
- [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)
- [Kaggle CLI kernels](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- [Upstash Redis REST](https://upstash.com/docs/redis/features/restapi)
