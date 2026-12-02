> Cập nhật02/12: ứng viên binary mới chọn C/balance bằng377 mẫu train giữ riêng, dùng384 support/seed;79.46%±0.99% Macro-F1 trên2997 validate. Chưacalibration/serving; xem `NEW_DIRECTION_REVIEW.md`, mục `train_selected_v1`. Các bảngdev_model bên dưới là lịch sử; không dùng làm mô tả protocol của runner `tools/run_train_selected.py`.

# Hai task Fakeddit độc lập:2-way và6-way

Yêu cầu người dùng01/12/2026 ưu tiên hơn đặc tả ban đầu chỉ direct six-way. Cả hai task nhận ảnh và tiêu đề gốc, dùng cùng encoder MetaCLIP2 Worldwide đóng băng/tokenizer chính xác. Mỗi task có zero-shot trước và few-shot sau. Không có cascade2-way→6-way trong phương án hiện tại.

| Thuộc tính | Task2-way | Task6-way |
|---|---|---|
| Nhãn output |Real,Fake|Sáu nhãn Fakeddit|
| Supervision head |Binary support labels|Six-way support labels|
|64-shot/lớp|64Real+64Fake=128|6×64=384|
| Seed |11,23,37,53,71|Cùng năm seed|
| Chọn model |Mean Macro-F1 dev_model|Mean Macro-F1 dev_model|
| Calibration/ngưỡng |Phải riêng task; chưa fit bản mới|Đã fit riêng từng model6-way|
| Evidence |Chưa tính/kiểm chứng bản mới|Chưa xác nhận cải thiện ngữ nghĩa|

Label binary dùng mã nội bộ0=Real,1=Fake; chuyển từ nhãn sáu lớp nguồn trước khi học (True→Real, năm lớp khác→Fake). Không khẳng định mã nội bộ bằng mã numeric2_way_label của TSV. Nhãn sáu lớp không đi vào loss head binary. Sampling64Fake phân gần đều năm subtype có sẵn để bảo đảm coverage; đây là thiết kế sampling có sử dụng tầng nhãn nguồn, không phải thêm annotation mới. Thiếu quota/group thì dừng, không thay mẫu/đổi quota âm thầm.

Giữ nguyên cohort min5/ảnh/context đã khóa; không gộp rồi chia lại split hoặc chọn mẫu vì model đoán sai. Cùng1.497 dev_model nhưng sau collapse có249Real/1.248Fake: luôn đo Macro-F1, Balanced Accuracy, recall Real/Fake và confusion matrix. Accuracy của baseline đoán mọi mẫu là Fake đã83,37%; không được xem Accuracy80% như bằng chứng model tốt. Không cân bằng lại dev sau khi thấy điểm. Cùng cohort không có nghĩa cùng phân bố lớp hoặc độ khó giữa hai task.

## Đã triển khai và chạy

`src/fakeddit_v3/binary.py` có sampling/fit/predict/metrics tách riêng. `fit_prompt_prior`/`fit_shared_covariance` hỗ trợ hai hoặc sáu lớp liên tiếp; kiểm thử sáu lớp cũ giữ nguyên. Binary log-odds d xuất hai logit trung tâm `[-d/2,+d/2]`; raw logits chưa gọi là calibrated confidence.

Runner `tools/run_two_tasks.py`, config `configs/fakeddit_v3/two_tasks_v1.json`:

- Mặc định prepare-only, không truy cập cohort/cache/model; từ chối test-enabled và output có sẵn.
- Execute dùng cache đã khóa, fit6 family×6C×5seed=180 binary heads trên128 support/seed. C grid0.1/1/10/100/1.000/10.000; cùng ID/C budget trong task. Prototype prior dùng bank cũ và co covariance/hệ số đã thử ở6-way; đây là chuyển cấu trúc từ dev nghiên cứu trước, không phải giả thuyết hoàn toàn độc lập.
- Zero-shot2-way có3 đối chứng hai prototype: image/title/weightedVT0.75/0.25. Real prototype từ True, Fake từ trung bình năm prototype lớp fake rồi unit norm; không dùng support để fit. Đây là chuyển thể từ bank6-way, chưa phải bank2-way được tối ưu hoặc xác nhận ngữ nghĩa mới.
- Six-way trỏ classifier đã đóng băng, không train lại hoặc route bằng head binary.
- Binary suy từ argmax6-way được đặt riêng `derived_binary_from_six_way`; không gọi là thí nghiệm direct2-way.
- Mỗi head lưu coefficient, support, score, thời gian fit/inference và dung lượng; reload khớp. Đổi nhãn đánh giá không đổi dự đoán. Không thêm encode/checkpoint/job hoặc mở test.

## Kết quả dev, không phải test

| Task2-way,128 support/seed | Macro-F1 mean±std (%) |
|---|---:|
|Image-only, C10|64,87±1,84|
|Title-only, C1|67,97±1,77|
|ConcatVT, C1|69,31±1,20|
|RawVTR, C10|71,09±1,20|
|BlockVTR, C100|72,18±1,94|
|Semantic prior+covariance, C1|72,96±2,25|

C chọn chung theo mean năm seed từng family; không chọn seed đẹp nhất. Family cuối có Accuracy80,11%, Balanced Accuracy82,44%, recall Real85,94%, Fake78,94%. Mức tăng so với BlockVTR chỉ0,78 điểm, **chưa đạt tiêu chí nâng cấp1 điểm**, không gọi vượt trội hoặc tự promote vào demo. Đây là baseline đầu cho task binary độc lập, không phải chứng minh2-way phải tốt hơn6-way.

Zero-shot2-way: grouped image59,09% Macro-F1, grouped title47,13%, grouped weightedVT58,87%. Không so với45,23% sáu lớp như cùng metric/task hoặc gọi đó là improvement của zero-shot6-way.

Task6-way vẫn76,19±0,78% Macro-F1 trên384 support/seed, xem [chi tiết](SEMANTIC_COVARIANCE_METHOD.md). Binary suy từ dự đoán6-way đạt80,79% Macro-F1, nhưng dùng384 support và nhãn fine-grained để học; không so ngang với binary-only128-label rồi kết luận kiến trúc hơn.

## Control cùng384 support

Đã chạy riêng direct2-way cùng đúng384 ID/seed của head6-way, giữ C100, không class weighting:64Real/320Fake. Không tune thêm hoặc gọi đây là64-shot/lớp binary.

| Direct2-way,384 support,C100 | Macro-F1 mean±std (%) | Recall Real/Fake (%) |
|---|---:|---:|
|RawVTR|68,87±2,72|33,41/97,34|
|BlockVTR|73,32±2,67|42,25/97,02|
|Prior+covariance|74,88±2,67|46,18/96,67|

Control cho thấy direct binary không tự tốt hơn chỉ vì ít lớp; decision rule mặc định của head học trên support lệch nghiêng về Fake. Còn khác loss, prior lớp, fine-grained supervision và threshold so với collapse6-way. Không quy toàn bộ chênh lệch cho model/backbone/dataset hỏng, không nói ít data là nguyên nhân duy nhất. Tập Fake gom nhiều loại nội dung nên giữ thông tin subtype khi học6-way có thể giúp; đây là giả thuyết cần kiểm chứng, không kết luận nhân quả từ bảng này. Chưa tune decision threshold binary hoặc dùng calibration/test để sửa điểm.

Artifact control: `artifacts/fakeddit_v3/diagnostics/two_way_matched384_v1/`. Đây là diagnostic fixed C, không cộng vào180 head lựa chọn128-label.

## Lưu và tái lập

- Config/protocol: `configs/fakeddit_v3/two_tasks_v1.json`.
- Weights/scores/support/metric riêng task2: `artifacts/fakeddit_v3/diagnostics/two_tasks_v1/`.
- Bảng tổng hợp có trường task rõ: `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n1497/two_tasks_v1/`.
- Head/bundle6-way giữ đường dẫn cũ để replay, config candidate gắn `task=6way`; không di chuyển artifact cũ hoặc nhân bản cache/ảnh.

```bash
# Chỉ tạo plan, không đọc feature hoặc gửi job.
.venv/bin/python tools/run_two_tasks.py \
  --output artifacts/fakeddit_v3/prepared/two_tasks_plan_moi

# Thực nghiệm head nhỏ từ cache sẵn có; tên output/results mới bắt buộc.
.venv/bin/python tools/run_two_tasks.py --execute \
  --output artifacts/fakeddit_v3/diagnostics/two_tasks_replay \
  --results results/method_comparison/two_tasks/metaclip2_worldwide/dev_n1497/replay
```

71 kiểm thử liên quan qua, gồm mapping2-way, macro đúng hai lớp, ngân sách/group/sampling deterministic, sáu family binary và tổng đóng góp nhánh, prepare-only không đọc data, no overwrite, test khóa. Test HTTP bind loopback trước đó vẫn chưa xác nhận do sandbox. Còn thiếu calibration/ngưỡng/output contract/live demo2-way và semantic evidence; không tái sử dụng calibration6-way cho2-way. Test cả hai task vẫn chưa mở; dev đã dùng thích nghi nhiều lần nên chưa là xác nhận độc lập.
