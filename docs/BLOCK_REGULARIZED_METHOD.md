# Ứng viên cải thiện few-shot bằng regularization theo nhóm

Ngày01/12/2026. Đây là điều chỉnh có kết quả dương đầu tiên sau các vòng hierarchy/kernel/margin/anchor; chưa là phương pháp vượt trội được xác nhận trên test độc lập. Giữ ảnh+tiêu đề gốc, MetaCLIP2 Worldwide đóng băng, sáu nhãn, cohort,64 support/lớp và năm seed. Zero-shot không đổi.

## Điều chỉnh và lý do

Head nhận năm block `[v,t,abs(v-t),v*t,cosine(v,t)]`. Độ lớn/variance của Hadamard product và cosine khác các vector còn lại. Một mức L2 chung trên feature raw có nghĩa là prior khác nhau giữa các block; đây là lựa chọn regularization cần kiểm chứng, không kết luận code raw trước đây sai toán.

Chỉ trên384 support train của từng seed, tính mean mỗi coordinate và centered RMS norm của từng block. Chuẩn hóa mỗi block bằng RMS norm đó, floor1e-6. Ứng viên thắng dùng hệ số1/2 cho ba block quan hệ sau chuẩn hóa (`block_rms_relation_half`), L-BFGS multinomial C100. C và family được chọn bằng dev, không dùng nhãn dev để fit weight/scaling. Đã thử ba family, sáu C mỗi family theo config lưu trước khi chạy.

`x'=(x-mean)/scale`, với scale của block quan hệ nhân2. Sau fit, gộp về `W=W'/scale`, `b=b'-W*mean`. Vì vậy inference không cần tính mean/std từ query và không tăng số coefficient học được: vẫn6×4097+6=24.588. Tác động là thay penalty theo nhóm, không phải thêm thông tin/nhãn hoặc tự cho mismatch=Fake.

Đã xuất lại `HeadModel(method=fixed)` hiện có: ba nhánh ảnh, tiêu đề, quan hệ, alpha cố định1/3. Nhân coefficient mỗi nhánh3 và chia đóng góp qua alpha bảo toàn logits. Bias chung được phân bổ đều là quy ước; không coi đây là attribution nhân quả duy nhất. Không gọi alpha là xác suất modality đúng. Không thêm gate học hoặc cascade.

## Kết quả cùng64-shot

| Phương án | Macro-F1 dev_model, mean±std qua năm seed |
|---|---:|
| RawVTR C100, mốc cũ |74,13±0,80%|
| Block RMS, quan hệ×1/2, C100 |**75,18±0,76%**|

Tăng trung bình1,052 điểm phần trăm; thắng cả năm seed, lần lượt khoảng+1,539/+1,014/+0,297/+0,845/+1,567 điểm. Không chọn seed tốt nhất. Default seed11 là seed đầu trong danh sách khóa từ trước.

| Recall theo lớp | Mốc cũ | Ứng viên |
|---|---:|---:|
|True|64,02%|67,15%|
|Satire|76,56%|74,72%|
|False Connection|59,52%|59,28%|
|Imposter|68,96%|76,88%|
|Manipulated|98,56%|97,60%|
|Misleading|78,55%|76,79%|

Không tốt hơn ở mọi lớp. Mức mất recall lớn nhất1,84 điểm, trong giới hạn3 điểm đặt trước; lợi ích chính là Imposter và True. False Connection vẫn là điểm yếu. Ứng viên qua screen: mean gain≥1 điểm, thắng5/5 seed, không lớp nào mất>3 điểm recall. Chưa tự coi qua screen là xác nhận vượt trội.

Bootstrap theo group, cùng lượt draw cho hai phương án và năm seed,1.000 lượt, cho khoảng mô tả95% của gain khoảng[+0,178;+1,875] điểm. Khoảng này **không hiệu chỉnh tìm kiếm nhiều cấu hình trên dev**, không thay kiểm định độc lập.

## Kiểm tra bổ sung sau khi đóng băng ứng viên

Không đổi C/phương pháp sau bước chọn. Với mỗi seed, loại toàn bộ group trong support khỏi official train, còn2.615 mẫu; đánh giá hai model mà không fit thêm bằng các nhãn này:

- Mốc:73,61±0,72% Macro-F1.
- Ứng viên:75,70±0,66%; thắng cả năm seed, tăng trung bình2,09 điểm.

Đây là robustness check trong train pool, **không phải untouched holdout**: pool từng được dùng bởi các chẩn đoán/all-train control trước đây. Không đưa nhãn ngoài support vào fit classifier của ứng viên. Không dùng kết quả bổ sung để retune.

Đã lưu/nạp lại năm model qua loader hiện tại; logits float32 khớp hệ số float64 với sai số tối đa khoảng1,18e-5, nhãn khớp toàn bộ14.985 dự đoán trên dev_model/cal_fit/cal_eval/dev_review. Các hệ số/đóng góp nhánh cộng lại đúng logit. Cache/checkpoint/tokenizer không thay.

## Confidence và bằng chứng

Mỗi seed fit temperature chỉ bằng600 `cal_fit`; đánh giá450 `cal_eval`, chọn ngưỡng review bằng450 `dev_review`. Cả mốc và ứng viên được fit temperature riêng cùng quy tắc. Không dùng cal_eval để quyết định giữ/bỏ temperature sau khi xem số; không tuyên bố accuracy tăng do temperature.

Trung bình qua seed trên cal_eval, sau temperature: NLL mốc0,6748→ứng viên0,6108; Brier0,3445→0,3162; ECE0,0508→0,0427. Đây là so sánh model, không chứng minh temperature luôn giúp: trên chính ứng viên, NLL sau scaling xấu nhẹ ở hai seed, ECE cũng không cải thiện ở mọi seed. Role đã có một phần tiếp xúc ở các rà soát trước; không gọi là tập hoàn toàn chưa thấy.

Ngưỡng review đạt coverage khoảng59–62% trên chính dev_review dùng chọn ngưỡng; không hứa risk này đúng trên test hoặc tiếng Việt. Chưa xác nhận calibration đa ngôn ngữ, không ghi tất cả ngôn ngữ vào `validated_languages`.

Chưa chạy lại can thiệp ảnh/cụm hàng loạt cho head mới và chưa xác nhận semantic grounding tốt hơn. Evidence giữ `not_computed` khi chưa chạy, `insufficient` nếu audit chưa đạt; không dùng calibration tốt hơn để nâng evidence_status. Zero-shot vẫn là mốc45,23% trên dev và chưa được cải thiện ở đợt này.

## Sử dụng và nơi lưu

- Encoder/backbone không đổi. `src/fakeddit_v3/block_heads.py` fit scaling support-only, fold coefficient và export ba nhánh.
- Search: `configs/fakeddit_v3/block_regularization_v1.json`; `tools/try_block_heads.py`.
- Kiểm tra/export/calibration: `tools/review_block_heads.py`.
- Head đã xuất: `artifacts/fakeddit_v3/classifiers/block_regularized_v1/seed_<seed>/head/`; mỗi seed có calibration riêng, không dùng calibration của mốc cũ.
- Config trỏ seed11: `configs/fakeddit_v3/block_regularized_candidate_v1.json`. Đây là candidate configuration; không âm thầm chuyển live demo hoặc protocol test cũ sang head mới.
- Artifact tìm kiếm: `artifacts/fakeddit_v3/diagnostics/block_regularization_v1/`.
- Bảng gọn và ví dụ output đã lưu: `results/few_shot/block_regularized_vtr/metaclip2_worldwide/dev_n1497_shot64/block_regularized_v1/`. Ví dụ ghi `saved_result`, không trình bày như inference ảnh mới.

```bash
# Replay bằng loader hiện có, không cần sklearn khi inference head:
.venv/bin/python -c 'from fakeddit_v3.models import load_head; m=load_head("artifacts/fakeddit_v3/classifiers/block_regularized_v1/seed_11/head"); print(m.method, m.dim)'

# Tái lập tìm kiếm từ feature cache, output mới:
.venv/bin/python tools/try_block_heads.py --output artifacts/fakeddit_v3/diagnostics/block_regularization_replay

# Kiểm tra và xuất lại từ artifact đã khóa, không fit lại classifier:
.venv/bin/python tools/review_block_heads.py --output artifacts/fakeddit_v3/classifiers/block_regularized_replay
```

56 kiểm thử liên quan qua,90 bộ metric của lượt search replay khớp file, checksum và export kiểm tra đạt. Chưa mở test, không đọc dataraw/data_process, không gửi job, không tăng support của classifier hoặc tải model mới. Bước tiếp theo là xác nhận ứng viên sau khi khóa cấu hình và kiểm tra evidence của chính head này, không tiếp tục chọn tham số trên cal_eval.
