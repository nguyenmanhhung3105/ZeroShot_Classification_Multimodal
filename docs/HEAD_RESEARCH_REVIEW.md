# Đối chiếu nghiên cứu và ba đợt kiểm chứng head

**Cập nhật:** các vòng trong tài liệu này là mốc trước cải thiện mới; [ứng viên76,19% cùng64-shot](SEMANTIC_COVARIANCE_METHOD.md) đã qua screen dev nhưng chưa xác nhận test. [Rà độ phù hợp nguồn](FAKEDDIT_RESEARCH.md) làm rõ thêm macro/micro của bài Information chỉ gộp năm lớp fake, không ngang Macro-F1 sáu lớp.

Ngày01/12/2026. Người dùng cho phép thử hai tầng và tìm hướng khác. Đây là mở rộng **thí nghiệm riêng**, không tự thay pipeline chính hoặc quy tắc output. Toàn bộ kết quả nội bộ ở đây dùng cùng1.497 dev_model đã dùng để chọn phương pháp; không phải test độc lập. Chưa tìm ra phương pháp vượt trội ở64-shot hoặc zero-shot.

## Vì sao bài báo có80–90%?

| Nguồn chính | Kết quả tác giả báo | Điều kiện và giới hạn so sánh |
|---|---|---|
| [Fakeddit, LREC2020, bảng4–5](https://arxiv.org/html/1911.03854v2) | Accuracy sáu lớp85,88%; nhị phân89,09% | BERT-Large và ResNet50 trích feature, projection có học, maximum fusion, classifier supervised. Tuning hidden size/LR bằng validate. Không phải zero-shot hoặc384 nhãn. |
| [Multimodal Fake News Detection, Information2022, bảng2/10/11](https://www.mdpi.com/2078-2489/13/6/284) | Accuracy87%; dòng macro F1=72% | Sáu lớp, CNN ảnh+text supervised; bảng2 liệt kê564.000 train, phân bố lệch. Imposter F1=32%. [Preprint mục4.2](https://arxiv.org/html/2112.04831v1) nói micro/macro gộp năm lớp fake, loại True; văn bản còn dùng tên micro/macro không nhất quán. Không so72% như Macro-F1 sáu lớp hoặc87% như F1. |
| [PLOS ONE2025, Experiments](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0324394) | Accuracy81,32% | Real/Fake,8.000 mẫu train/3.502 đánh giá; CLIP đóng băng, học head. Nhiều nhãn hơn và mục tiêu khác sáu lớp few-shot. |
| [CMCM/PE-CMA, Applied Sciences2026, mục4.1/5.2/5.4](https://www.mdpi.com/2076-3417/16/21/10797) | CMCM92,29% Accuracy;90,42% F1 | Tác giả chỉ làm nhị phân trên682.661 cặp, giữ split chính thức, khoảng82,6% train. Có similarity/projection học được; một số đối chứng dùng encoder đóng băng nhưng vẫn supervised. Họ dùng False Connection làm proxy nhãn không khớp; không áp dụng proxy này làm ground truth ngữ nghĩa cho dự án. |

Không kết luận bài nào đạt điểm cao đều do leakage hoặc fine-tune backbone: bài gốc cũng học classifier trên feature pretrained. Khác biệt cần đối chiếu là task, metric, ngân sách nhãn, phân bố, preprocessing, split, tuning và nguồn supervision. Không thể lấy90% nhị phân hoặc87% Accuracy trên dữ liệu lệch làm chuẩn90% Macro-F1 sáu lớp cân bằng,64 nhãn/lớp.

[CAFE nguyên bản](https://doi.org/10.1145/3485447.3511968) thử Twitter/Weibo, không báo Fakeddit trong thí nghiệm gốc. Fusion thích nghi là cảm hứng, không là bằng chứng gate hiện tại phải đạt cùng mức điểm. Không tải thêm dataset hoặc sao chép protocol cũ.

## Thiết kế hai tầng đã thử

Ảnh và tiêu đề gốc → MetaCLIP2 đóng băng → `v,t,r` → hai head được học bằng cùng support:

1. Head root phân biệt True và Fake, nhãn binary suy từ sáu nhãn train.
2. Head subtype phân biệt năm lớp Fake, chỉ fit các mẫu train có nhãn1–5.

Fusion mềm: `P(0)=1-P(Fake)`; `P(c)=P(Fake)P(c|Fake)` với c=1..5. Chọn argmax sáu lớp; Real/Fake output vẫn suy từ nhãn cuối. Điểm này chưa được calibration. Có control route cứng ở ngưỡng0,5 để đo lỗi truyền tầng; không tự đưa cascade vào demo. Không dùng cosine thấp làm nhãn Fake hoặc nhãn không khớp.

Kiểm thử xác nhận phân rã một posterior sáu lớp thành root/subtype rồi ghép lại giữ nguyên posterior và dự đoán. Do đó chỉ đổi sơ đồ thành hai tầng không tự thêm thông tin. Đã thử C1/10/100, root có/không balance, năm seed; sub-head không học từ dev/test.

## Các vòng tìm kiếm và kết quả64-shot

Cohort/backbone/tokenizer/cache giữ nguyên. Support đúng384 ID mỗi seed của protocol đã lưu, năm seed11/23/37/53/71; head chỉ fit support. Dev dùng chọn config. Mỗi family có sáu config đã ghi vào file trước khi chạy; hierarchy cần hai classifier mỗi config, không bằng chi phí một flat head. Kernel/margin cũng khác số tham số/chi phí dù cùng số config. Các vòng sau được thực hiện sau khi đã xem vòng trước: đây là tìm kiếm thích nghi trên dev, không phải kiểm định xác nhận.

| Family | Macro-F1 mean±std, tốt nhất theo mean của năm seed |
|---|---:|
| Baseline rawVTR L-BFGS C100 |74,13±0,80%|
| Hai tầng mềm, C10/root balanced |73,51±0,66%|
| Route cứng của config hai tầng trên |72,56% mean|
| RBF ridge, VT |70,60±0,75%|
| RBF ridge, VTR |73,85±0,81%|
| OvR margin tuyến tính, VTR |73,42±0,79%|
| OvR polynomial degree3, VTR |74,14±1,03%|
| OvR RBF margin, VTR |74,12±0,63%|
| VTR + class evidence additive, cross-fit |74,13±0,80%|
| VTR + class-evidence interaction, cross-fit |74,12±0,80%|

Flat C10000 cũng chỉ74,14%: không promote tăng0,01 điểm phần trăm từ tuning. Ngưỡng screen đã đặt: mean tăng ít nhất1 điểm phần trăm, thắng cả năm seed, không lớp nào mất quá3 điểm recall; chưa family nào qua. Không chọn seed tốt nhất, không gọi tăng rất nhỏ là vượt trội.

Kernel kiểm tra phi tuyến; control VT so với VTR tách phần lợi ích feature quan hệ khỏi phi tuyến chung. Margin đổi mục tiêu học, không thêm backbone. Class-evidence interaction dùng ma trận6×6 của bằng chứng ảnh và bằng chứng tiêu đề, abs difference, rồi ghép với VTR. Anchor chỉ fit support; training feature được cross-fit bốn fold, không chứa mẫu đang được biểu diễn. Unit test đổi nhãn của chính mẫu xác nhận không đổi feature ngoài fold của mẫu đó. Không gán nhãn ngữ nghĩa cho cặp hoán đổi hoặc coi bất đồng hai phân bố là Fake.

Đã kiểm raw-score/margin interaction ở model được chọn theo family, nhưng đó chỉ là sử dụng tương tác thống kê. Chưa là xác nhận semantic grounding hoặc lời giải thích đúng.

## Hai tầng zero-shot

Giữ bank và cache, thử root từ prototype True/Fake gộp, và control điều chỉnh prior nhóm. Control phân rã posterior chính xác không đổi dự đoán. Các fusion mềm root chưa học bị dồn về True (Macro-F1 khoảng4,75%); khi root ở gần0,5, khối Fake bị chia cho năm subtype nên từng subtype thua True. Đây là vấn đề prior/độ phân biệt của root, không phải underflow hoặc sáu lớp bị mapping sai.

Route cứng tốt nhất trong các control mới khoảng43,17%, vẫn dưới weighted VT45,23%. Không dùng threshold tối ưu bằng nhãn dev để giả làm zero-shot không có chọn tham số. Không đề xuất root True/Fake từ sáu mô tả gộp làm giải pháp chính. Zero-shot vẫn chưa có cải thiện mới được chứng minh.

## Đối chứng ngân sách nhãn

Giữ featureVTR và C100 cố định, cùng dev, đổi duy nhất ngân sách support train:

| Nhãn/lớp | Tổng support/seed | Macro-F1 mean±std |
|---:|---:|---:|
|16|96|62,65±2,06%|
|32|192|67,96±0,63%|
|64|384|74,13±0,80%|
|128|768|77,40±0,75%|
|256|1.536|79,43±0,83%|
|Toàn train hiện có|2.999|81,52%; một fit, không có std qua seed|

Toàn train đạt Accuracy81,50%, recall từng lớp khoảng76,71/78,80/72,69/79,20/98,40/83,13%. Đây là supervised upper-budget control của cohort hiện tại, không phải upper bound lý thuyết. Không gọi81,52% là kết quả few-shot64 hoặc improvement của kiến trúc. Không lấy việc điểm tăng làm bằng chứng mọi nhãn đều đúng.

Kết quả cho thấy ngân sách nhãn là một yếu tố hạn chế đáng kể trong chế độ đã đo; chưa chứng minh đó là nguyên nhân duy nhất. Có thể đạt mức80% trên dev hiện tại bằng nhiều supervision hơn mà không đổi backbone; chưa chứng minh90%, zero-shot mạnh hoặc lời giải thích đúng.

## Hướng giữ và phần chưa đạt

Giữ direct six-way rawVTR C100 làm mốc64-shot. Không đưa hai tầng, kernel hay feature anchor mới vào chính khi chúng chưa hơn mốc. Giữ kết quả âm để tránh quay lại cùng thử nghiệm. Các script là runner nghiên cứu, không nhân bản vào demo.

Hướng được bằng chứng nội bộ hỗ trợ rõ nhất là đường cong supervision và feature quan hệ có học. Nếu tiếp tục tăng support128/256 hoặc all-train phải công bố là protocol/ngân sách khác; không thay âm thầm64-shot. Để phát triển đúng trọng tâm quan hệ, phần còn thiếu là kiểm chứng vùng–cụm/quan hệ độc lập rồi mới học feature tương tác mới từ support. Chưa nên thêm tầng chỉ để đổi tên solution. Cần đối chứng fresh sau khi chốt phương pháp; lặp dev mãi không xác nhận được vượt trội.

Chưa mở test, không train/inference backbone, không gửi job, không sửa cohort/nhãn, không thêm StatA/OCR/generator. Calibration và evidence của những head thử mới chưa được xác nhận. Mục tiêu phương pháp vượt trội trong cùng64-shot và zero-shot còn chưa hoàn tất.

## Tái lập và nơi lưu

- `src/fakeddit_v3/head_trials.py`: head hai tầng, kernel/margin, class anchors/cross-fit; predict không nhận nhãn đánh giá.
- Config `hierarchy_trials_v1.json`, `margin_trials_v1.json`, `anchor_trials_v1.json` trong `configs/fakeddit_v3/`.
- Runner tương ứng `tools/try_hierarchical_heads.py`, `try_margin_heads.py`, `try_anchor_heads.py`; output mới bắt buộc, không ghi đè.
- Artifact `artifacts/fakeddit_v3/diagnostics/{hierarchy_kernel_v1,margin_heads_v1,anchor_heads_v1,all_train_budget_v1}/`. Weights không pickle; support và fingerprint tham chiếu cache dùng chung, không copy feature cho từng config.
- `artifacts/fakeddit_v3/result_audits/head_search_v1/replay.json`:335 metric runs replay từ file, gồm hard cascade, curve và zero controls. Những lần route cứng zero bổ sung chỉ là diagnostic cùng raw scores, không supervision mới.
- Bảng gọn: `results/method_comparison/metaclip2_worldwide/dev_n1497/head_search_v1/`; chỉ CSV/summary/checksum, không nhân bản feature và weights.54 kiểm thử liên quan qua, Ruff và diff check sạch.

```bash
.venv/bin/python tools/try_hierarchical_heads.py --output artifacts/fakeddit_v3/diagnostics/hierarchy_kernel_replay
.venv/bin/python tools/try_margin_heads.py --output artifacts/fakeddit_v3/diagnostics/margin_heads_replay
.venv/bin/python tools/try_anchor_heads.py --output artifacts/fakeddit_v3/diagnostics/anchor_heads_replay
# Lượt này dùng toàn train, không phải64-shot:
.venv/bin/python tools/try_hierarchical_heads.py --all-train-control --output artifacts/fakeddit_v3/diagnostics/all_train_budget_replay
```
