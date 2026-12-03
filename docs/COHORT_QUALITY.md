# Revision chất lượng train/dev v3.3

Quy tắc mới `english_words_v2` giữ điều kiện **ít nhất 5 từ**. Chuỗi ≥3 chữ cái đơn ASCII nối bằng khoảng trắng được tính bảo thủ thành một đơn vị; không đoán cách ghép hoặc sửa văn bản. Dấu nháy nội bộ giữ nguyên contraction; dấu nối tách từ; dấu câu và số riêng không tính. Chữ viết tắt giãn như `F B I` cũng tính một đơn vị; `I` và `a` đứng riêng vẫn tính một từ. Đây là định nghĩa vận hành, không bảo đảm từ có nghĩa trong từ điển. v1 giữ nguyên để replay.

Đã rà 3.000 train và 3.000 dev của `balanced500_ctx77_v32`: 5 mẫu thay đổi số đếm, trong đó `7ivm3o` (train) và `8pyik3` (dev) xuống dưới 5. Ba mẫu còn lại vẫn đạt ngưỡng. Hai quảng cáo đã được nhìn trực tiếp, `4lvkum` và `1d7nh7` (dev), được loại theo `NON_CONTENT_AD_IMAGE`, có hash biên bản. Các thumbnail chỉ nghi lệch chủ đề chưa tự động loại; không lọc cosine, cảm xúc hoặc bất đồng nhãn.

Cấu hình: `configs/fakeddit_v3/cohort_quality_v33.json`. Sản phẩm: `data/sources/fakeddit_v3/balanced_ctx77_quality_v33/`. Revision chỉ đọc train/dev của cohort được chuẩn bị trước, kiểm hash/giải mã ảnh, tạo bản ảnh độc lập và manifest mới. Không đọc TSV/raw/test; không tải thêm, mã hóa, huấn luyện hoặc gửi job.

```sh
.venv/bin/python -m fakeddit_v3.cohort_quality \
  --config configs/fakeddit_v3/cohort_quality_v33.json \
  --output data/sources/fakeddit_v3/balanced_ctx77_quality_v33
```

Lệnh từ chối thư mục đã tồn tại. Không chạy lại vào đường dẫn này để ghi đè. `audit.json` lưu số trước/sau theo lớp, thay đổi cách đếm và mọi lý do loại; `rejections.jsonl` lưu các ID loại. Không tự trám mẫu: train còn 2.999, dev còn 2.997. Đây là số sau kiểm chất lượng, không còn quota cố định 500/lớp. Manifest ghi `study_ready=false`; chưa coi là sẵn sàng job/protocol test mới. Nếu cần khôi phục quota, phải lập danh sách ứng viên/budget thay toàn mẫu riêng và tạo revision tiếp theo.

`validate_roles.json` giữ vai trò của các ID còn lại từ phân vai cohort cha. `feature_block` xác minh hash trước khi dùng vai trò này; không chia lại khi loại mẫu. Cache cũ phải bị từ chối do ID/cohort khác, cần cache mới khi thực thi thí nghiệm được cho phép. Chưa mở hoặc sửa test; kết quả trước revision vẫn thuộc cohort cũ.

Đợt kiểm thủ công trước đây đã xem 224 mẫu thuộc các vai trò dev ngoài chọn mô hình. Phải công bố việc này khi báo cáo calibration/review, không gọi các phần này là chưa từng được xem. Các vòng kiểm thủ công tiếp nối dùng v3.3 và chỉ lấy `dev_model`, lưu nhận định trước mở nhãn, ghi rõ cohort trong plan. Thống kê khớp nhãn thủ công không phải metric MetaCLIP2 hoặc tỷ lệ lỗi nhãn toàn dataset.

Kiểm tổng hợp bao gồm chữ giãn, contraction, dấu nối, offset; ảnh/TSV giả; không đọc test; từ chối overwrite/evidence đổi; không bù quota; giữ vai trò và từ chối cache cũ. Một test HTTP cũ bị sandbox chặn bind loopback, không liên quan thay đổi bộ đếm. Xem hồ sơ kiểm tra ở `artifacts/fakeddit_v3/quality_v33_verification/`.

## Lượt đối chứng sau sửa

Đã chuẩn bị local tại `artifacts/fakeddit_v3/quality_v33_study/`: ZIP train/dev 432.862.629 byte, wheel mới và bundle Kaggle. Đã upload riêng tư data và code; chưa xác minh ready hoặc gửi job. `zeroshot_quality_v33.json` giữ scorer/prompt v2 để đo tác động cohort, khóa fingerprint v3.3 và 1.497 query; không tự bù mẫu hoặc gọi đây là 1.500 mẫu. Runner kiểm cohort/role trước nạp encoder, tạo cache mới, xuất `results/zero_shot/<method>/dev_n1497/<run_id>/`. Test đóng; không tự chọn phương pháp. Đây là kiểm dev sau khi đã xem dữ liệu, không phải đánh giá độc lập.

Sau khi upload riêng tư đúng hai dataset trong `kaggle/preparation.json`, người dùng tự khởi chạy bằng:

```sh
.venv/bin/python tools/run_kaggle.py --kernel-folder artifacts/fakeddit_v3/quality_v33_study/kaggle/kernel_zero_shot
```

Lệnh này gửi job thật, in quota trước và theo dõi/thu kết quả; không chạy khi bundle chưa upload. Không dùng lệnh mặc định vì vẫn phục vụ bundle v2 cũ. Nhánh quan hệ và routing vẫn là đối chứng chưa chứng minh hiệu quả. Chỉ xác định tác động sau khi có kết quả mới.

## Final v3.6 — 3.000 mẫu mỗi split

Cohort cục bộ: `data/sources/fakeddit_v3/balanced_ctx77_quality_v36_final9000`.
Fingerprint: `b5645613eec243b94c5e46a2fd6ec8481568f4e7b856e15fa1abae6e97ce2a45`.
Train thêm Satire `di2c9c` từ official train. Dev giữ3.000. Quality-only audit9.000ảnh decode/hash; test có `72wq1p`, `dorrk4u` dưới5từ v2, thay whole source rows cùng lớp bằng `7z23kv`, `d9iyd6c`. Ảnh thay thế được xem trực tiếp, giữ nhãn nguồn. Bản mới đủ500/lớp/split; ID/text/pixel exact dedup cả ba split đạt. Không train/inference hoặc đo test metric. Manifest/seal được kiểm lại.

Scripts: `tools/complete_train3000.py`, `audit_final_split_quality.py`, `fetch_test_refill.py`, `package_final_cohort.py`. Audit cũ trong `artifacts/fakeddit_v3/result_audits/final_split_quality/report.json` ghi2lỗi trước thay thế; audit cuối trong cohort ghi cặp thay và duplicates0. Các phiên bản trước giữ nguyên. Dataset chưa upload và chưa dispatch Kaggle. Runner cũ chỉ hỗ trợ dev; chưa có final-test executor hoặc cache cho fingerprint mới. Không dùng kết quả2997như kết quả3000.
