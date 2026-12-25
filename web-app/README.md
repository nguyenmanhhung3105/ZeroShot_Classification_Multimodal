# Web Fakeddit: Vercel + worker Kaggle

Web giữ bố cục frontend hiện có và thêm popup kết nối từng giai đoạn.
FastAPI nhận yêu cầu, Redis lưu trạng thái giữa các lần gọi API, còn mô hình chạy trên Kaggle.

## Luồng kết nối

Bấm **Thiết lập kết nối** → popup gửi yêu cầu → backend dùng key Kaggle chạy notebook
private → notebook chuẩn bị runtime/mô hình → worker báo ready → popup tự đóng.
Sau đó nhập ảnh và tiêu đề hoặc chọn mẫu có sẵn. Truy cập trang không tự chạy notebook.
Nhiều người dùng chia sẻ một worker, nhưng lịch sử và ảnh được tách theo mã phiên từng tab.

Khi đóng tab, trình duyệt gửi beacon để ngắt phiên. Khi phiên cuối cùng ngắt, worker dừng sau khoảng 30 đến 40 giây.
Nếu trình duyệt chết/mất mạng: heartbeat hết hạn sau 90 giây, cộng 30 giây chờ và chu kỳ
kiểm tra 10 giây, tổng cộng khoảng 120 đến 130 giây. Nếu backend không liên lạc được 90 giây,
supervisor cũng dừng tiến trình worker. Trần notebook là 4 giờ.
Đóng popup chỉ ẩn tiến trình; có nút **Ngắt phiên của tôi** riêng.
Đóng tab của một người không ngắt người khác đang dùng.

Notebook còn trong hàng chờ Kaggle không thể dừng tức thời bằng beacon. Khi bắt đầu,
nó kiểm tra phiên và thoát nếu không còn người dùng. Kaggle quản lý việc thu hồi tài nguyên.

## Cấu trúc

- `app.py`, `backend/`: FastAPI, phiên, Redis CAS, adapter Kaggle CLI.
- `src/fakeddit_v3/web/`: classifier với popup mới; `landing/`: trang giới thiệu.
- `kaggle/`: supervisor, notebook template và runtime chỉ chứa code/config công khai.
- `build.py`: tạo thư mục CDN `public/`, không sao chép secrets/notebook.
- `tests/`: backend/launcher giả lập và browser test không gọi Kaggle.

Không xuất đè bằng `tools/export_web_app.py`; bộ web này là nguồn phát triển sau bước tách.
Để cập nhật mã suy luận từ repo nghiên cứu, chạy `python tools/prepare_cloud_worker.py`
ở repo cha. Lệnh đóng gói module theo dependency, không đọc dataset/trọng số hoặc gọi Kaggle.

## Chạy local

Tạo môi trường Python riêng, sau đó trong thư mục này:

```sh
python -m pip install '.[dev]'
uvicorn app:app --host 127.0.0.1 --port 8765 --no-access-log
```

Mở http://127.0.0.1:8765; classifier ở `/classifier`.
Hoặc `docker build -t fakeddit-web .` rồi chạy
`docker run --rm --env-file .env -p 127.0.0.1:8765:8765 fakeddit-web`.
Environment cần cấu hình theo `.env.example`. App không tự đọc/in file chứa key.
Notebook cần HTTPS origin public; HTTP local chỉ dành cho kiểm UI/test.

## Vercel

Xem [DEPLOY.md](DEPLOY.md). **Root Directory = `web-app`**, Framework **FastAPI** nếu
dùng monorepo; chọn gốc repo nếu tạo repo riêng từ nội dung thư mục này.
Không chọn `web-app/landing` khi muốn cả API và classifier.

Backend yêu cầu Redis để giữ trạng thái giữa các lần gọi Vercel Functions.
Gateway local cũ vẫn được giữ cho tương thích; entrypoint deploy mới là `app.py`.
Các JSON kết quả/ảnh mẫu là tài nguyên trình diễn nhỏ, không phải dataset huấn luyện.

## Kiểm tra không dùng Kaggle

```sh
PYTHONPATH=.:src python -m unittest discover -s tests
python tests/browser_connection.py
python build.py
python tools/check_deploy.py
```

Browser test cần Chromium Playwright. Fixture không bật trong production.
Kiểm tra local không chứng nhận suy luận GPU hoặc kết nối dịch vụ thật.

## Giới hạn

Web hỗ trợ zero-shot trực tiếp, contextual zero-shot và few-shot cho cả 2-way/6-way.
Bundle `final_serving_v1` cung cấp head cuối seed 11 riêng cho từng task và trạng thái
contextual đã đóng băng. Hai phương pháp này dùng chung encoder GPU với zero-shot.
Contextual online ghép query với 149 (2-way) hoặc 74 (6-way) feature train cố định,
không dùng nhãn query hoặc lịch sử người dùng. Cách ghép này khác batch benchmark;
điểm online chưa được hiệu chuẩn bằng calibration của benchmark.

Upload nội dung `dist/kaggle-complete-serving.zip` thành một version mới của
Kaggle Dataset riêng tư đang dùng. Giữ thư mục `bundle/` ở gốc dataset. Hai biến
`KAGGLE_DATASET_SOURCES` và `KAGGLE_FEWSHOT_BUNDLE_PATH` tiếp tục trỏ đến dataset
và thư mục đó; không đổi token. Dừng worker cũ sau khi triển khai code rồi kết nối lại.
Bundle chỉ có head 6-way định dạng cũ vẫn nạp được để tương thích, nhưng không cung
cấp contextual hoặc few-shot 2-way. UI chỉ bật phương pháp/task worker đã nạp.
Ảnh tối đa 8 MB như trước, ảnh lớn gửi từng phần, không resize làm đổi đầu vào.
Mỗi phiên: 20 job lưu, 20 lượt gửi/giờ, 4 ảnh lớn/30 phút. Tối đa 20 phiên đồng thời;
mặc định 3 lần khởi chạy Kaggle/ngày toàn hệ thống.
Redis giữ ảnh chia phần 30 phút, job/kết quả tối đa 1 giờ từ cập nhật gần nhất.
Đóng phiên mất quyền xem lịch sử; dữ liệu vật lý còn chờ TTL, không xóa tức thời.
Gói miễn phí có hạn mức. Chưa deploy hoặc chạy notebook thật trong bước viết code này.

## Đưa lên GitHub

Có thể dùng toàn bộ nội dung thư mục này làm gốc repo web riêng.
Không cần thư mục src nghiên cứu, outputs, reports, bundles hay trọng số từ repo cha.
Không đưa API key hoặc token vào Git. Chưa tự tạo Git repo, commit, push hoặc deploy.

Khởi chạy worker không giới hạn số lần mỗi ngày ở gateway. Biến cũ `MAX_KAGGLE_STARTS_PER_DAY` không còn được sử dụng. Quota Kaggle vẫn áp dụng; chống khởi chạy trùng, cooldown và tự dừng phiên không hoạt động được giữ nguyên.
