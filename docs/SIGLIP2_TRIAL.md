# Đối chứng backbone SigLIP 2

Thí nghiệm riêng theo yêu cầu người dùng ngày01/12/2026; không thay backbone chính, không ensemble. Giữ cohort `balanced_ctx77_quality_v33`, sáu nhãn, split/role, bank v2 và năm bộ support64/lớp hiện tại. Pipeline MetaCLIP2, kết quả cũ và runtime lock cũ được giữ nguyên.

## Phần đã thực thi

- Đã tải `google/siglip2-large-patch16-256`, revision `787800c8990e6f058423089178e718139608408c`; weights khoảng3,53GB, toàn bộ bảy asset khoảng3,56GB. Kiểm SHA256 weights/tokenizer theo metadata công khai của nguồn. Không tải thêm dữ liệu.
- Encoder dùng đúng AutoProcessor/tokenizer Gemma của checkpoint, preprocessing riêng, eval/no-grad, vector pooled unit norm. Local-only khi inference, không remote code. Text giữ nguyên ở input/manifest, áp dụng lowercase theo tokenizer nguồn; không dịch hoặc cắt ngầm. Padding cố định64 theo checkpoint.
- Pilot120 mẫu dev_model,20/lớp, chọn bằng hash cố định trước inference; MetaCLIP2 và SigLIP2 dùng cùng ID, ảnh, tiêu đề và bank. Không chọn lại mẫu theo kết quả. Pilot này đã thuộc dev được dùng trước đây, không phải kiểm định độc lập.
- Kiểm tra context120 tiêu đề: tối đa53 token, không overflow.36 descriptor tối đa16 token. Đã encode ảnh/tiêu đề thật và54 descriptor/name prompts bằng SigLIP2; reuse cache MetaCLIP2 đã xác minh.
- Đã đối chiếu wrapper với complete forward chuẩn trên ba mẫu: sai số logit matching tối đa khoảng3,82e-6, sai số image cache6,56e-7 và text cache2,69e-7. Encode được hai câu tiếng Việt và từ chối chuỗi quá context; chưa đánh giá chất lượng dự đoán tiếng Việt.

## Kết quả zero-shot trên cùng120 mẫu

| Cách tính | MetaCLIP2 Macro-F1 | SigLIP2 Macro-F1 |
|---|---:|---:|
| Prototype ảnh |40,82%|31,58%|
| Prototype tiêu đề |24,03%|25,23%|
| VT chia đều |41,99%|39,90%|
| VT ảnh0,75/tiêu đề0,25 |42,70%|36,62%|

Đây là đối chứng giữ cố định prompt/scorer, không là đánh giá SigLIP2 đã tối ưu prompt. Hai mô hình không cùng số tham số hoặc compute. Không so trực tiếp các số120 mẫu này với45,23% trên toàn1.497 dev. Không chọn cách tính thắng nhất rồi gọi là kết quả độc lập. Với VT0,75, recall False Connection của SigLIP2 là0/20, MetaCLIP2 là6/20; đây là dấu hiệu cần kiểm tra, không chứng minh toàn bộ backbone hoặc dataset sai.

Chưa có bằng chứng thay backbone giúp phương án hiện tại. Chưa promote SigLIP2, chưa suy ra dữ liệu sai từ pilot. Native sigmoid là điểm matching từng cặp, không phải sáu xác suất lớp đã calibration. Các bảng trên dùng cùng cosine scorer để cô lập thay đổi encoder.

## Few-shot và giới hạn context

Đã xác minh năm bộ support cũ khớp hoàn toàn, hợp có1.501 ID. Preflight bằng tokenizer mới: toàn1.497 dev_model vừa context, nhưng support ID `3mi1mm` dài71 token, vượt64. Không xóa/thay mẫu, không giảm quota, không thay seed, không cắt tiêu đề để chạy cho xong. Đây là khác biệt context/tokenizer, không tự chứng minh dữ liệu lỗi hoặc không đủ5 từ.

Runner full đã có bốn đối chứng linear image/title/VT-unit/VTR-raw, C100 cố định, L-BFGS, năm seed, support-only, lưu hệ số/intercept/logits để replay; cả hai backbone được fit lại bằng cùng code. Ngân sách một C/feature/seed, không kế thừa các số tốt nhất của lượt tuning cũ làm đối chứng công bằng. **Chưa chạy few-shot SigLIP2 thật**; phải giải quyết chính sách full-title vượt context bằng protocol tường minh trước khi chạy full. Mặc định full hiện trả báo cáo blocked và không encode/train, giữ nguyên dữ liệu. Không dùng lại calibration hoặc evidence của MetaCLIP2.

## File và lệnh

Code encoder: `src/fakeddit_v3/siglip.py`. Runner: `tools/try_siglip2.py`. Config duy nhất: `configs/fakeddit_v3/siglip2_trial_v1.json`. Test: `tests/test_siglip.py`. Assets tách khỏi cache và nhãn; cache dùng lại cơ chế fingerprint của `encoding.py`. Mọi output từ chối ghi đè; lỗi lượt chạy đắt được lưu failure rõ cùng artifact dở dang, không nhận là hoàn tất.

Artifact dưới `artifacts/fakeddit_v3/`:

- `backbone_trials/siglip2_v1_prepare/`: ID pilot và năm support sets.
- `backbone_trials/siglip2_v1_pilot/`: feature cache, prototype, raw scores và metrics.
- `backbone_trials/siglip2_full_preflight_v1/`: overflow theo ID trước chạy lớn.
- `result_audits/siglip2_native_v1/`: forward/cache parity.

Bảng gọn ở `results/backbone_comparison/siglip2_large_patch16_256/dev_n120/siglip2_v1_pilot/`; không copy weights/cache vào results. Lượt pilot đầu chưa đo riêng tổng thời gian encode; chỉ có thời gian encode prototype và scoring, không suy ngược thời gian từ mtime. Runner đã bổ sung timer cho các lượt sau.

```bash
# Chuẩn bị, không tải weights hoặc inference; dùng output mới.
.venv/bin/python tools/try_siglip2.py --stage prepare \
  --output artifacts/fakeddit_v3/backbone_trials/siglip2_prepare_again

# Tải/resume public assets; sealed asset đã có chỉ được kiểm hash.
.venv/bin/python tools/try_siglip2.py --stage download

# Chạy lại pilot120, local CPU; không submit job.
.venv/bin/python tools/try_siglip2.py --stage pilot \
  --output artifacts/fakeddit_v3/backbone_trials/siglip2_pilot_again

# Khi chủ động chạy zero-shot toàn1.497 dev_model (chưa thực thi):
.venv/bin/python tools/try_siglip2.py --stage zero \
  --output artifacts/fakeddit_v3/backbone_trials/siglip2_zero_dev1497
```

Không mở test, không submit Kaggle. Full few-shot chưa sẵn sàng thực thi với chính sách overflow hiện tại; không dùng lệnh full như một lượt thí nghiệm thành công.

## Nguồn

[Bài SigLIP2](https://arxiv.org/abs/2502.14786) và [model card Google](https://huggingface.co/google/siglip2-large-patch16-256) mô tả encoder đa ngôn ngữ và cải thiện localization trên benchmark của tác giả; không cung cấp kết quả Fakeddit của dự án. [Tài liệu Transformers](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/siglip) hướng dẫn processor, fixed padding và API forward. Không gọi wrapper/pilot của dự án là tái lập các benchmark của bài báo.
