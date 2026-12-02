# Kiểm tra trước khi chuyển dữ liệu và chạy dev

Ngày kiểm tra: 29/11/2026. **Dữ liệu đã đạt; gói chuyển train/dev đã kiểm local; phương pháp zero-shot chính chưa sẵn sàng đánh giá.** Chưa upload, gửi job, encode backbone trên cohort mới hoặc tính metric test.

Biên bản máy đọc: [preflight/report.json](../artifacts/fakeddit_v3/preflight_20261129/report.json). Đây là kiểm tra kỹ thuật, không phải kết quả nghiên cứu.

## Dữ liệu đã xác minh lại

- Cohort `fakeddit_balanced500_ctx77_v3.2`: 9.000 mẫu; train/dev/test mỗi split 3.000, mỗi lớp 500.
- Decode/hash đủ 9.000 ảnh; đối chiếu từng mẫu với ID/nhãn/clean_title/hàng nguồn chính thức, schema và checksum nguồn.
- Tiêu đề normalized ≥5 từ theo quy tắc đã công bố; token count khớp audit tokenizer, không mẫu giữ lại vượt 77 token. Không nạp tokenizer/weights lại trong lượt preflight này.
- ID, tiêu đề casefold và pixel hash không trùng trong cohort; không tuyên bố đã loại mọi ảnh gần giống về ngữ nghĩa.
- Support 64/lớp × 6 = 384/seed; năm seed 11/23/37/53/71, union 1.501 mẫu. Support và dev roles tái tạo khớp bitwise biên bản trước.
- Dev_model 1.500; cal_fit 600; cal_eval 450; dev_review 450. Test chỉ audit dữ liệu, chưa dự đoán.

Fingerprint cohort: `3e128cdab7818fb0d4a6466e02c22a36841ed8a30c6dda46026f0729a7e1fde7`.

## Gói chuyển đã chuẩn bị

[fakeddit_v32_train_dev.zip](../artifacts/fakeddit_v3/preflight_20261129/upload/fakeddit_v32_train_dev.zip): **432.766.978 bytes**, khoảng **432,77 MB**; SHA256 `58e4f680c698437db839dc62a2820c6924f8251b4f1dda16bec72cb35686f04a`.

Chỉ chứa 3.000 train + 3.000 dev, ảnh tương ứng, sidecar nhãn riêng, manifest cohort nguyên bản, support, dev roles, transfer manifest và checksums. Không chứa file test, pool tải cũ, backup, credentials, checkpoint hoặc môi trường ảo. Manifest nguyên bản vẫn ghi identity và hash của ba split; `TRANSFER.json` ghi rõ gói chuyển chỉ có train/dev. Không dùng gói này để chạy test.

Code đi riêng bằng [wheel vừa kiểm](../artifacts/fakeddit_v3/preflight_20261129/build/fakeddit_v3-3.0.0.dev1-py3-none-any.whl). Config [pilot.json](../configs/fakeddit_v3/pilot.json) hiện là **few-shot**, không phải config zero-shot.

[Kiểm chuyển máy](../artifacts/fakeddit_v3/preflight_20261129/portability.json): giải nén sang thư mục mới, import trực tiếp package từ wheel, xác minh toàn bộ hash, đọc đủ train/dev, tạo/replay cache cho bốn mẫu bằng encoder giả. Manifest cohort không đổi; reader test bị từ chối. Chưa kiểm GPU/Linux/Kaggle thật.

## Code đã sửa và kiểm

1. Reader cohort có ảnh đi kèm dùng `image_relative` dưới dataset root mới; không dùng đường dẫn Mac được giữ trên đĩa làm provenance. Chặn đường dẫn tuyệt đối, thoát thư mục và fingerprint manifest sai. Builder cũ có image_root bên ngoài vẫn giữ hành vi cũ.
2. Cache từ chối ảnh có bytes khác `image_sha256` đã khai báo trước khi gọi encoder hoặc xuất cache.
3. CLI encode nhận `--device cpu|cuda|mps` và `--batch-size`; mặc định CPU/batch 1, không tự chọn GPU hoặc đổi batch khi lỗi.

47/47 unittest đạt; coverage khoảng 87%. Ruff check/format, compile, JS syntax, wheel/sdist build, pip check và diff whitespace đạt. Các test mới đã thất bại đúng nguyên nhân trước sửa rồi đạt sau sửa. Bộ test HTTP chạy trên loopback với quyền sandbox phù hợp. Chưa cấu hình static type checker; rà soát an toàn chỉ trong source liên quan, không phải audit bảo mật đầy đủ.

## Thứ tự thực thi tiếp

1. Có thể chuyển **gói train/dev** lên vùng lưu riêng của lượt chạy. Giữ test local tới lúc khóa phương pháp. Không upload toàn thư mục dự án.
2. Chuẩn bị wheel, config và checkpoint/tokenizer thành các input riêng; checkpoint hiện có 7.435.369.778 bytes, không nằm trong ZIP dữ liệu. Khớp SHA256 checkpoint và bộ tokenizer của runtime lock nguồn. Lượt này chỉ xem kích thước checkpoint, không hash lại/nạp weights.
3. Tạo runtime lock mới tại môi trường đích để ghi đường dẫn, dependency, preprocessing và dtype thật. Không dùng nguyên đường dẫn/dependency lock Mac cho Linux; không bỏ kiểm checksum/version để chạy cho qua.
4. Chạy smoke tổng hợp, rồi kiểm tích hợp thật nhỏ trên train/dev với batch 1 và device được chọn rõ. Chỉ sau khi môi trường này đạt mới encode cohort theo ngân sách được duyệt.
5. **Hoàn thiện và khóa runner zero-shot, bank mô tả sáu lớp, đối chứng và quy tắc fusion trước chạy đánh giá phương pháp.** Hiện chưa có CLI/config zero-shot hoàn chỉnh; learned head/gate hiện có chỉ phục vụ few-shot. Chưa đưa StatA vào phạm vi chính.
6. Chạy zero-shot trên dev_model; sau đó few-shot cùng query/support đã khóa. Calibration/threshold dùng đúng các dev role riêng. Chỉ sau lựa chọn và niêm phong đầy đủ mới thực thi test bằng bước được cho phép riêng.

Lệnh prepare-only hiện có chỉ tạo kế hoạch few-shot offline, không gọi encoder/dataset:

```sh
fakeddit prepare-only --config configs/fakeddit_v3/pilot.json --output /path/to/new/plan
```

Sau khi có runtime lock tại môi trường đích và được phép encode, CLI hỗ trợ:

```sh
fakeddit encode --dataset /path/to/extracted/train-dev --split dev --runtime-lock /path/to/runtime-lock.json --device cuda --batch-size 1 --output /path/to/new/dev-cache
```

Lệnh encode trên mã hóa cả split được chỉ định, **không phải smoke nhỏ**; chưa thực thi trong preflight. Không có lệnh zero-shot giả để thay bước còn thiếu. Chưa có kết quả chứng minh fusion/gate hoặc few-shot cải thiện dự đoán.
