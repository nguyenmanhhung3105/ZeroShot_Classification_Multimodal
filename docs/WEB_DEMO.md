# Web v3 dùng lại web và kết nối Kaggle của v2

Giữ trực tiếp `app.js`, HTML/CSS, analytics, controller và phần vẽ mô phỏng, hàng đợi lease và worker client của bản `archive/legacy_v2_20261129`. Chỉ chuyển tên package, catalog v3, prompt fusion theo logit và adapter inference. Không dùng ảnh đã gây khó chịu trong bộ mẫu mới.

## Chạy web và tạo kết nối

```sh
docker compose up --build -d web
```

Mở **http://127.0.0.1:8765** → **Thiết lập kết nối**. Web ở 8765; gateway worker ở 8766 chỉ bind loopback bên trong container. Cổng 8766 không publish ra máy chủ. Server local không nạp model hoặc dùng encoder giả.

Khởi động tunnel HTTPS đến **gateway worker**, không đến web:

```sh
docker compose --profile kaggle up -d tunnel
docker compose logs --tail=40 tunnel
```

Lấy URL `https://…trycloudflare.com` trong log. Trong Kaggle notebook, Add-ons → Secrets, đặt và cấp quyền:

- `DEMO_BROKER_URL`: URL HTTPS của tunnel.
- `DEMO_WORKER_TOKEN`: nút **Lấy mã kết nối phiên này** trên web. Không viết token vào code, báo cáo, ảnh chụp hoặc Git.

Token tự tạo khi server khởi động; restart web thì cần cập nhật Secret. URL Quick Tunnel có thể đổi khi restart tunnel. Hộp kết nối xóa giá trị token khỏi DOM khi đóng.

## Worker Kaggle

Notebook sẵn sàng import: `bundles/demo_kaggle_explanations_20261203/worker.ipynb`. Tạo lại từ code mới bằng:

```sh
.venv/bin/python tools/prepare_demo_notebook.py --output bundles/demo_kaggle_v3_new
```

Import notebook vào Kaggle, bật **GPU + Internet**, cấp quyền hai Secrets rồi chạy cell. Notebook tải checkpoint/tokenizer từ nguồn và revision đã pin, kiểm SHA-256, tạo runtime-lock ngay trên Kaggle, mã hóa prompt native rồi chạy worker. Không tải dataset, train head hoặc dùng ground truth của đầu vào. Không upload notebook/chạy GPU tự động từ máy local.

Worker hiển thị Loading → Ready; hộp kết nối trên web báo GPU sẵn sàng khi heartbeat đến. Khi đó ảnh/tiêu đề mới gửi từ web được chạy suy luận thật, không tra cứu kết quả cũ. Model chỉ resident trên Kaggle. Task 2-way dùng hai anchor/logit độc lập, không collapse dự đoán 6-way.

Catalog phục vụ zero-shot fusion ảnh–tiêu đề 0,75/0,25 theo logit và few-shot khi có bundle; không liệt kê các nhánh đối chứng thành mô hình độc lập. Few-shot hiện chỉ chạy 6-way khi người dùng cấu hình bundle đã seal qua `demo_worker.run(..., bundle=...)`; thiếu bundle sẽ có dòng Không thực thi, không thay bằng fake head. Contextual/StatA chỉ là mô phỏng tham khảo trong web; không tuyên bố endpoint native tương đương final contextual runner.

## Tự demo và chụp báo cáo

1. Mở **Cấu hình suy luận**. Nút **2-way · 2 mẫu** có Real/Fake; **6-way · 6 mẫu** có mỗi lớp một mẫu.
2. Bấm thẻ ảnh để điền file và tiêu đề gốc, hoặc tự chọn ảnh/nhập chữ mới.
3. Chọn phương pháp. Nếu cần giải thích, bật **Phân tích vùng ảnh và cụm chữ**, chọn ngôn ngữ và tối đa 8 cụm nguyên vẹn (bấm từ hoặc bôi đen trong ô tiêu đề rồi Thêm cụm). Bấm **Chạy phân loại**. Web tạo job → Kaggle claim lease → chạy encoder/head và các phép đo đã yêu cầu → gửi rows và trạng thái Complete. Worker cũ cần cập nhật notebook để có capability explanations.
4. **Kết quả suy luận** xem điểm, thời gian, phương pháp, task, Chi tiết và JSON record có execution_mode live_inference. Tải JSON để đính kèm bằng chứng. Softmax thô chưa phải confidence đã calibration.
5. **Lịch sử** mở lại các job trong phiên. **Hủy** vô hiệu lease: kết quả đến muộn không ghi đè yêu cầu đã hủy.
   **Vùng ảnh & cụm chữ ảnh hưởng** hiển thị 16 vùng occlusion và các cụm thực sự đã đo. Bấm vùng/cụm để xem điểm trước/sau và Δ của nhãn cố định; xanh nghĩa là che/bỏ làm giảm điểm, cam nghĩa là làm tăng điểm. Các tọa độ dùng ảnh đã xoay EXIF đúng hướng; ảnh truyền về được thu nhỏ tối đa 1024 px, overlay vẫn dùng kích thước raster gốc. Nếu thiếu thời gian/đối chứng hoặc quy tắc chưa kiểm định, web báo chưa xác nhận bằng chứng và vẫn cho xem các phép đo có thật. Không gọi occlusion là attention hoặc kiểm chứng sự thật. CSV chứa cả đối chứng; JSON chứa toàn bộ record và trạng thái. Bỏ chọn cụm chữ thì chỉ đo ảnh.
6. **Mô phỏng phương pháp** dùng controller và SVG responsive của web cũ: đầu vào → embedding → prompt/head → điểm → tổng hợp → nhãn; có chạy/dừng/timeline/case. Chỉ mô phỏng ba pipeline trong dự án: zero-shot cố định (zero_demo.py), contextual zero-shot (zero_context.py) và few-shot prior/shared covariance (block_heads.py). Không đưa mô hình/pipeline bản cũ vào danh sách. Điểm ở đây là fixture giáo dục, không phải model inference.
7. **Kết quả thực nghiệm** dùng 4 snapshot v3 dev/test × 2-way/6-way, xuất từ runs.json có checksum: summary, confusion, từng lớp và seed. Không dùng các số này thay accuracy của demo native.

Bộ file tải về: `docs/demo_samples.zip`, ảnh/tiêu đề/JSON nguồn trong `docs/demo_samples/`. Mẫu được chọn dựa trên dự đoán đúng của **final contextual runner** trên dev; native worker vừa khởi tạo prompt trên runtime khác có thể cho nhãn khác. Không sửa nhãn/điểm để ép demo đúng. Có sẵn kết quả đã lưu để đối chiếu, nhưng nút Chạy trên gateway luôn tạo một job mới.

## Kiểm tra và phạm vi xác nhận

### Chụp bộ ảnh demo thật tự động

Để chọn lại đầu vào từ các mẫu đã đúng trong kết quả hôm trước rồi **chạy Kaggle thật qua web**, dùng:

```sh
.venv/bin/python tools/capture_live_candidates.py
```

Tiếp tục đúng thư mục kết quả đã có, giữ ảnh và bỏ qua mọi đầu vào đã thử:

```sh
.venv/bin/python tools/capture_live_candidates.py --resume outputs/demo_live_selected_20261203_214049 --pause-seconds 5
```

Bộ đầu vào đã bổ sung 9 ứng viên cho ba lớp còn thiếu (tổng 27). Khi resume phiên trên, chỉ tối đa 9 ứng viên mới này được chạy; không chụp lại 4 mô hình hoặc chạy lại những lớp đã đủ. Giữ nguyên cấu hình worker, mặc định nghỉ 5 giây và luôn chờ job hoàn tất. Nếu hết ứng viên mà còn thiếu thì báo rõ, không tự lặp lại.

Bộ đầu vào ở `docs/demo_live_candidates_20261203/`: 18 ứng viên giữ nguyên ảnh/tiêu đề, có hash và cụm chữ đã rà. Script tự upload file, điền tiêu đề, chọn cụm, chờ từng job; chỉ lưu một ảnh demo mới khớp nhãn gốc cho mỗi lớp/phương pháp được worker hỗ trợ, bỏ qua ứng viên dự phòng của lớp đã đủ. Giữ JSON/CSV của cả lượt sai. Dừng khi đủ hoặc hết bộ 18 ứng viên, in các lớp còn thiếu; không bảo đảm native fusion sẽ đúng như Contextual hôm trước. Chờ tối đa 1200 giây mỗi job và nghỉ 20 giây giữa hai lượt. Kết quả mới ở `outputs/demo_live_selected_<thời gian>/`. Đây là chạy trình duyệt local, không cần build Docker lại để nạp các file đầu vào này.

Cả hai script chụp **4 ảnh mô hình chỉ trong khung sơ đồ `#sim-visual`**, bỏ phần tiêu đề trang và nút điều khiển. **Ảnh demo mặc định chụp toàn trang web kết quả** (`full_page=True`), gồm sidebar/header và bảng dự đoán/ảnh/cụm chữ. Không dùng ảnh/kết quả replay để thay kết quả mới.

Khi web Docker đã cập nhật và worker báo **GPU sẵn sàng**, chạy trên máy đang mở web:

```sh
.venv/bin/python tools/capture_live_demo.py
```

Script không khởi động web/tunnel, không lấy token và không dùng model kiểm thử. Nó gửi mới 2 mẫu 2-way + 6 mẫu 6-way qua web hiện tại, tự chọn các cụm nguyên vẹn đã rà trong tiêu đề mẫu. Mặc định lưu **4 ảnh mô hình + 8 ảnh demo zero-shot = 12 ảnh**. Mỗi ảnh demo gộp bảng dự đoán, ảnh đầu vào, tiêu đề và phân tích vùng ảnh/cụm chữ trong trang kết quả. Chỉ chọn few-shot cho 6-way nếu worker báo đã nạp, khi đó có thêm 6 ảnh demo, tổng 18 ảnh. Bộ mẫu phủ nhãn tham chiếu; không bảo đảm worker native dự đoán đúng/đủ mọi nhãn. Kết quả khác nhãn vẫn giữ nguyên. Contextual/StatA hiện chỉ có sơ đồ mô phỏng, chưa có endpoint native nên không chụp thành kết quả suy luận thật.

Bốn sơ đồ kiến trúc được lưu riêng và ghi rõ là minh họa. Thêm `--all-steps` nếu muốn chụp từng bước của cả bốn sơ đồ; thêm `--details` để xuất riêng đầu vào/bảng dự đoán/các góc phân tích; thêm `--headed` để xem trình duyệt thao tác. Hai tùy chọn đầu làm tăng số lượng ảnh; để lấy bộ báo cáo gọn, không thêm chúng.

Các mẫu chạy tuần tự: gửi một job, chờ toàn bộ phương pháp hoàn tất, chụp xong rồi nghỉ 10 giây; worker phải báo sẵn sàng trước khi gửi mẫu tiếp theo. Mặc định chờ tối đa 600 giây cho mỗi job. Có thể tăng bằng `--timeout 1200 --pause-seconds 20`. Việc kiểm tra trạng thái chỉ đọc kết quả, không chạy lại model. Hết thời gian thì script giữ `job.json`, dừng và không gửi mẫu khác; job cũ có thể vẫn xử lý trên Kaggle.

Ảnh PNG nét gấp đôi, CSV và `job.json` được lưu trong `outputs/demo_capture_YYYYMMDD_HHMMSS/`. `manifest.json` ghi kết quả thực tế, kể cả dự đoán khác nhãn tham chiếu và trạng thái bằng chứng insufficient. Script từ chối dùng record replay/synthetic làm ảnh suy luận thật, dừng khi lỗi và không tự gửi lại job. Nếu không còn kết nối hoặc model chưa hỗ trợ giải thích, nối worker/cập nhật notebook trước rồi chạy lại. Không dùng riêng bộ mẫu demo để tính accuracy/Macro-F1 của tập đánh giá.

```sh
.venv/bin/python -m unittest tests.test_kaggle_demo tests.test_zero_demo -q
.venv/bin/python tests/web_gateway_e2e.py
```

Kiểm thử dùng worker QA được ghi rõ là fixture, kiểm tra token, claim/update, hủy/stale lease, hai task, 2+6 mẫu, SVG responsive và biểu đồ. Không phải bằng chứng đã chạy GPU thật. Chỉ xác nhận kết nối Kaggle thực tế khi heartbeat từ notebook thật đến và một job live_inference hoàn tất. Không chụp trạng thái worker QA làm bằng chứng GPU thật.

Dừng demo:

```sh
docker compose --profile kaggle down
```

## Sơ đồ và chế độ trình chiếu

Trang **Mô phỏng phương pháp** mở tổng quan dự án trước, sau đó có zero-shot, contextual và few-shot. Mỗi sơ đồ chia thành vùng chức năng chứa nhiều ô phụ, với hình dạng/icon theo vai trò. StatA giữ diễn biến từng bước trong ô nhỏ. Có chạy/dừng, tốc độ và trình chiếu. Các mô phỏng là minh họa; phép đo vùng ảnh/cụm chữ trong trang kết quả lấy từ worker thực thi.
