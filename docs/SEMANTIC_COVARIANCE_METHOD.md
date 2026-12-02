# Cải thiện few-shot bằng prior từ prompt và shared covariance

Tài liệu này báo **task6-way**. Theo yêu cầu mới nhất, [task2-way chạy độc lập](TWO_TASKS.md), không dùng kết quả binary suy từ6-way thay cho head2-way.

Ngày 01/12/2026. `fakeddit-semantic-covariance-v1` đạt **76,19 ± 0,78% Macro-F1 dev_model**, so với 75,18 ± 0,76% của regularization theo nhóm và 74,13 ± 0,80% của raw VTR. Cùng1.497 mẫu,64 support/lớp,năm seed `[11,23,37,53,71]`,một MetaCLIP2 Worldwide đóng băng và cùng checkpoint/tokenizer. Dev đã được sử dụng nhiều lần để chọn phương án; chưa là kết quả test độc lập hoặc SOTA.

## Giả thuyết mô hình phân vân

Với mốc75,18%, trung bình mỗi seed sai368/1.497 mẫu; trong224 lỗi, nhãn đúng đứng thứ hai. Top-2 accuracy90,38%. Một phần tư mẫu có chênh lệch hai logit đứng đầu nhỏ nhất sai52,75%; một phần tư có chênh lệch lớn nhất sai1,34%. Đây là liên hệ quan sát, không chứng minh phân vân là nguyên nhân duy nhất hoặc độ tự tin cao là sự thật.

Đã thử15 classifier chuyên hai lớp, fit cùng support, hiệu chỉnh điểm/ngưỡng bằng bốn fold OOF support. Bộ sửa top-2 tốt nhất chữa trung bình24 mẫu nhưng làm sai thêm16 mẫu/seed; Macro-F1 lên75,74%, chưa đạt mức tăng1 điểm đặt trước. Ghép bộ sửa với prior đạt76,09%, cũng chưa qua screen. Không đưa tầng sửa này vào inference chính hoặc ép tăng confidence để che lỗi.

Artifact: `diagnostics/ambiguity_refinement_v1`, `diagnostics/composed_refinement_v1` dưới `artifacts/fakeddit_v3/`. `ambiguity.py` tách đo lường có nhãn khỏi inference không nhận nhãn đánh giá.

## Pipeline được giữ

```text
Ảnh gốc ── encoder ảnh đóng băng ── v ────────── nhánh ảnh ───────┐
Tiêu đề gốc đa ngôn ngữ ── tokenizer/encoder ── t ─ nhánh tiêu đề ├─ tổng logit sáu lớp
                         v,t ── |v−t|, v*t, cosine ─ nhánh quan hệ┘
   → temperature riêng → trạng thái review → evidence riêng → template
```

Fusion cố định; gate học theo mẫu chưa chứng minh lợi ích trong các thử nghiệm trước. Real/Fake suy từ nhãn sáu lớp cuối. Không dùng mismatch=Fake hoặc nhãn quan hệ giả do cosine tạo ra. Hai estimator dưới đây fit đúng384 support/seed; dev chọn cấu hình chung, không cập nhật weight/scaling bằng nhãn/feature dev.

**A. Head có prior từ prompt.** Dùng bank v2 ban đầu, prototype mô tả ảnh/tiêu đề từng lớp. Prior raw là `30 × [0.75*p_image,0.25*p_title,0_relation]`, trừ trung bình qua lớp để loại gauge logit chung. Chuẩn hóa feature bằng mean/centered RMS tính trên support, scale ba block quan hệ nhân hai như mốc75,18%. Chuyển prior sang đúng tọa độ chuẩn hóa. Học `W=W0+ΔW` bằng mean multinomial cross-entropy cộng `||ΔW||²/(2*C*n)`, `C=100`, bias không phạt. Giải L-BFGS-B, kiểm gradient bằng sai phân hữu hạn. Relation prior bằng zero nhưng coefficient quan hệ vẫn được học từ support.

**B. Head shared covariance.** Tính mean mỗi lớp và covariance trong lớp trên cùng support/feature scaling. Co `Σ=0.3*S+0.7*τ*I`, `τ=trace(S)/p`. Trong tọa độ chuẩn hóa, `w_c=Σ⁻¹*μ_c`, `b_c=−0.5*μ_cᵀ*w_c`; support cân bằng nên prior lớp bằng nhau không đổi argmax. Woodbury chỉ giải ma trận cỡ support; kiểm bằng nghịch đảo tường minh trên dữ liệu tổng hợp, so coefficient sau loại gauge chung.

**Gộp coefficient.** Căn scale B bằng tỷ lệ trung bình độ lệch chuẩn qua sáu logit A/B trên support, không dùng score query. Fold scaling về raw rồi lưu `W*=0.9*W_A+0.1*s*W_B`, `b*=0.9*b_A+0.1*s*b_B`. Đây là phối hợp hai estimator khi fit; inference chỉ cần một affine VTR head. Số coefficient hiệu dụng24.588; loader ba nhánh lưu bias riêng nên có24.600 scalar như baseline cùng loader. Không gọi bằng số parameter phục vụ là bằng chi phí fit.

Export `HeadModel(fixed)`, alpha1/3 và coefficient mỗi nhánh nhân3 bảo toàn logit. Chia bias chung đều là quy ước attribution; đóng góp nhánh không phải xác suất modality đúng hoặc bằng chứng nhân quả. Tên artifact `semantic` chỉ prior từ mô tả; chưa xác nhận hiểu ngữ nghĩa hoặc định vị giả mạo.

Đây là thiết kế chuyển thể từ regularized linear classification và shared-covariance discriminant, chưa tuyên bố thuật toán mới. CAFE chỉ là cảm hứng fusion thích nghi cho gate nghiên cứu trước; RISE thuộc giải thích ảnh, không sửa nhãn của head này. Occlusion hiện tại không phải tái lập đầy đủ RISE. [Đối chiếu mức phù hợp của bài báo](FAKEDDIT_RESEARCH.md) phân biệt task, metric, supervision và dạng quan hệ.

## Kết quả và quyết định

Std mẫu qua năm seed; các dòng few-shot cùng384 support/seed, không chọn seed tốt nhất.

| Phương án | Macro-F1 dev_model (%) | Quyết định |
|---|---:|---|
| Raw VTR C100 |74,13 ± 0,80|Mốc|
| Regularization theo nhóm |75,18 ± 0,76|Mốc so nâng cấp|
| Sửa top-2 có OOF support |75,74 ± 0,56|Chưa đạt mức tăng tối thiểu|
| Prompt prior, bank ban đầu |76,06 ± 0,85|Đối chứng thành phần A|
| Shared covariance đơn lẻ tốt nhất |khoảng75,00|Chưa hơn mốc|
| Prompt prior + sửa top-2 |76,09 ± 0,79|Chưa đạt mức tăng tối thiểu|
| Chọn strength prior bằng support OOF |75,81 ± 0,84|Chưa đạt screen|
| **Prior +10% covariance đã căn scale** |**76,19 ± 0,78**|**Qua screen dev; khóa ứng viên**|

Ứng viên tăng1,006 điểm so với75,18%, thắng5/5 seed: +1,271/+0,566/+0,781/+1,510/+0,900 điểm. Tăng tổng2,058 điểm so với74,13%. Accuracy trung bình76,38%, Balanced Accuracy76,36%. Không coi7.485 dự đoán qua seed là7.485 mẫu độc lập.

| Recall trung bình (%) | Mốc75,18 | Ứng viên |
|---|---:|---:|
|True|67,15|69,48|
|Satire/Parody|74,72|75,68|
|False Connection|59,28|59,92|
|Imposter Content|76,88|77,60|
|Manipulated Content|97,60|97,84|
|Misleading Content|76,79|77,67|

Recall trung bình tăng cả sáu lớp, nhưng False Connection vẫn yếu. Head batch1.497, cùng CPU/bốn thread, median30 lượt sau warmup:3,47→3,61ms, khoảng1,04 lần; **không gồm encoder**, timing ngắn không là cam kết phần cứng. Head+metadata/checksum100,5→101,6KB. Replay fit seed11 cố định: baseline0,886s, prior0,210s, covariance0,018s; đúng hệ số đã khóa. Đây là một phép đo warm-process, không kết luận phương pháp fit mới luôn nhanh hơn. Thời gian toàn bộ search trước đó chưa được ghi đủ.

Screen: mean gain≥1 điểm, thắng5/5 seed, không lớp nào mất>3 điểm recall; chi phí head≤2 lần mốc. Qua screen sau tìm kiếm nhiều lần trên dev không hiệu chỉnh multiple comparisons. Dừng mở rộng grid ở ứng viên này, đóng băng để xác nhận độc lập; không retune bằng cal_eval hoặc mở test tự động.

Cùng support không đồng nghĩa cùng ngân sách tìm kiếm tích lũy: đã khảo sát nhiều family trước khi có sáu cấu hình affine-consensus cuối. Các bảng tốt nhất theo family mang tính khám phá, không phải cuộc thi với mọi phương án được cấp cùng số lần tuning. Mức tăng chỉ vừa qua ngưỡng1 điểm so với mốc75,18%; cần xác nhận độc lập trước khi gọi vượt trội.

**Zero-shot chưa cải thiện.** Rewrite prompt theo mô tả quan sát, cùng ngân sách descriptor, làm weighted VT45,23%→36,09%, prototype image43,08%→40,69%. Không promote bank mới. Modality prior khác và covariance blend lớn hơn cũng không thắng cấu hình giữ. Không trình bày tăng few-shot như tăng zero-shot.

## Robustness, confidence và evidence

Sau khóa lựa chọn, đánh giá phần official train ngoài toàn bộ group support,2.615 mẫu/seed: Macro-F1 mốc75,70%→ứng viên76,34%, tăng cả năm seed. Không fit thêm bằng nhãn này. Pool từng được dùng ở chẩn đoán/all-train control, **không phải untouched holdout**.

Mỗi seed fit temperature trên600 cal_fit, đánh giá450 cal_eval, chọn ngưỡng review bằng450 dev_review. Hai head có temperature riêng cùng quy tắc; không dùng cal_eval quyết định giữ/bỏ scaling:

| Sau temperature, mean qua seed | Mốc | Ứng viên |
|---|---:|---:|
|NLL|0,6108|0,5875|
|Brier đa lớp|0,3162|0,3066|
|ECE,15bin|0,0427|0,0397|

Temperature không đổi argmax. Một số ca ở các role từng được rà trước; chưa là xác nhận độc lập. Reliability SVG và risk–coverage từng seed lưu cạnh calibration; coverage trên role chọn ngưỡng không là cam kết test. Chưa xác nhận calibration đa ngôn ngữ nên `validated_languages=[]`.

Hoán vị riêng block relation làm giảm Macro-F1, cho thấy classifier sử dụng tương tác thống kê. Đây là can thiệp feature lệch phân phối, không retrain; không phải baseline bỏ relation công bằng hoặc bằng chứng ngữ nghĩa/nhân quả. Audit ở `result_audits/semantic_covariance_relation_v1/review.json`.

Chưa đánh giá can thiệp giải thích mới. `evidence_status=not_computed`, `EXPLANATION_NOT_RUN`; không nâng chất lượng bằng chứng theo confidence.

## Kiểm chứng và sử dụng

- 62 kiểm thử liên quan qua; Ruff/diff whitespace qua. Test HTTP replay bind loopback bị sandbox chặn nên chưa xác nhận test đó. Inference CLI thật hoạt động.
- 365 bộ metric dev+27 zero-shot+30 support OOF replay khớp, tổng422 bản ghi; không phải422 xác nhận độc lập. Checksum, ID/thứ tự mẫu và fingerprint được kiểm.
- Năm head export/nạp lại giữ nguyên toàn bộ14.985 nhãn trên bốn dev role; sai khác logit tối đa1,10e-5.
- Một inference thật ảnh+tiêu đề với bundle mới khớp cache, sai khác≤8,59e-6. Đúng method version; output True/Real, `review_required` vì `LANGUAGE_CALIBRATION_UNVALIDATED`. Smoke này không đo accuracy hoặc xác minh sự thật của tiêu đề.
- Bundle phải khớp checkpoint/tokenizer/context/preprocessing lúc fit; sai asset bị từ chối. Protocol/checksum khóa file, không ghi đè output hoặc sao chép weights backbone.

Lượt này chỉ encode54 chuỗi prompt và một ảnh/một tiêu đề smoke; các thí nghiệm khác dùng feature đã khóa. Không tải weights mới, đọc dataraw/data_process, thêm nhãn classifier, gửi job hoặc mở test.

Đầu mối:

- Config ứng viên: `configs/fakeddit_v3/semantic_covariance_candidate_v1.json`.
- Head/calibration năm seed: `artifacts/fakeddit_v3/classifiers/semantic_covariance_v1/`.
- Bundle local seed11 đầu danh sách: `artifacts/fakeddit_v3/demo/semantic_covariance_v1/`.
- Kết quả gọn: `results/few_shot/semantic_covariance_vtr/metaclip2_worldwide/dev_n1497_shot64/semantic_covariance_v1/`; chỉ summary/CSV/per-seed và tham chiếu, không nhân bản feature/ảnh.
- Audit: `artifacts/fakeddit_v3/result_audits/semantic_covariance_v1/`; chi phí fit tại `semantic_covariance_fit_profile_v1/` cùng thư mục cha.

```bash
# Một input mới; thay ảnh/tiêu đề/output, không ghi đè output cũ.
.venv/bin/python -m fakeddit_v3 predict \
  --bundle artifacts/fakeddit_v3/demo/semantic_covariance_v1 \
  --image /duong/dan/anh.jpg --title 'Tiêu đề gốc của ảnh' --language vi \
  --output results/smoke/semantic_covariance_input_moi

# Chuẩn bị bundle từ head đã khóa, không train/gửi job.
.venv/bin/python tools/review_block_heads.py --prepare-bundle \
  --source artifacts/fakeddit_v3/classifiers/semantic_covariance_v1 \
  --output artifacts/fakeddit_v3/demo/semantic_covariance_replay

# Replay audit metric/version/live-cache parity/timing, không fit/đọc test.
.venv/bin/python tools/audit_semantic_covariance.py \
  --output artifacts/fakeddit_v3/result_audits/semantic_covariance_replay \
  --results results/few_shot/semantic_covariance_vtr/metaclip2_worldwide/dev_n1497_shot64/replay
```

Bundle mới hoạt động khi trỏ rõ đường dẫn; không thay âm thầm launch/protocol Kaggle trước. Còn cần xác nhận độc lập sau khóa, kiểm semantic evidence của chính classifier mới và calibration từng ngôn ngữ. Không hứa80–90% ở ngân sách này.
