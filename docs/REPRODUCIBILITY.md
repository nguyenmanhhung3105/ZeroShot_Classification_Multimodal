# Tái lập nghiên cứu

## Phạm vi mã được giữ

Luồng cuối là `tools/final_engine.py`, chạy qua `tools/final_kernel.py` trên Kaggle.
Giữ nguyên phép tính, seed, vai trò train, support và cách đọc split của bản đã chạy.
Chỉ chuẩn hóa đường dẫn manifest model công khai sang `configs/fakeddit_v3/model_assets.json`.

## Tài nguyên ngoài Git

Một checkout mới chưa đủ để chạy lại đánh giá GPU. Cần:

1. Cohort Fakeddit final v3.6, fingerprint trong `results/final/plan.json`, gồm ảnh và
   samples/labels theo split, đúng 3.000 mẫu mỗi split và 500 mẫu mỗi lớp nguồn.
2. Checkpoint MetaCLIP2 Worldwide và tokenizer, kiểm hash theo `model_assets.json`.
3. Gói frozen scorer: `final_plan.json`, `frozen_zero.json`, `frozen_zero.npz`, `prior.npz`.
4. Nếu tự xây lại frozen scorer bằng `setup_final_kaggle.py`: cần các reference/prototype,
   cache và kế hoạch support lịch sử được config tham chiếu. Những tài nguyên này vẫn
   giữ ở local, không được coi là đã có trong repo rút gọn.

Các tài nguyên ngoài Git chưa có link tải công khai trong bộ source này.
Người tái lập cần quyền truy cập dữ liệu và artifact tương ứng.

## Chạy từ gói frozen đã chuẩn bị

Trong thư mục payload có dataset, tài nguyên frozen và source:

```sh
python -m pip install -e '.[encoder,research]'
python final_engine.py /duong-dan/runtime-lock.json /duong-dan/output-moi
```

Lệnh trên thực hiện encode và đánh giá GPU trên dataset. Chỉ chạy khi chủ động muốn
tái lập thí nghiệm; các script release/test không tự gọi lệnh này.
`final_kernel.py` chuẩn bị runtime và kiểm tài nguyên trên Kaggle. Launcher có quota,
receipt và chống gửi lặp; đọc mã và cấu hình tài khoản của mình trước khi dùng.

## Kết quả đã lưu

`results/final/summary.json` và `plan.json` được sao chép nguyên nội dung từ lượt
final9000 ngày 02/12/2026. `provenance.json` ghi đường dẫn nguồn và SHA-256.
Không kèm feature cache, trọng số head, prediction từng mẫu hoặc toàn bộ log cũ.
Muốn xác minh toàn bộ seal gốc cần artifact đầy đủ còn ở local.

## Tổ chức tham khảo

Repo công bố giữ source, test, config và tài liệu chạy như
[FastAPI template](https://github.com/fastapi/full-stack-fastapi-template),
[Vercel FastAPI example](https://github.com/vercel/examples/tree/main/python/fastapi)
và [OpenCLIP](https://github.com/mlfoundations/open_clip).
Phần web dùng cấu trúc FastAPI; phần nghiên cứu giữ package src, config và runner riêng.
