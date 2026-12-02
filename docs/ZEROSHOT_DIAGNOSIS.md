# Chẩn đoán và revision zero-shot v2 — 30/11/2026

**Cập nhật scoring v3 (30/11):** ứng viên zero-shot mới dùng prototype trung bình được chuẩn hóa và fusion ảnh–tiêu đề cố định; nhánh quan hệ text–text và routing entropy v2 chỉ giữ để replay/đối chứng, không còn là ứng viên chính. Learned relation/gate chỉ áp dụng few-shot. Kết quả dev và giới hạn Real/Fake ở [biên bản v3](../artifacts/fakeddit_v3/result_audits/20261130_prototype_v3_quality/REVIEW.md). Không phải test độc lập.

## Kết luận

Không có bằng chứng dataset mới bị gán sai hàng loạt. Sai lệch taxonomy của prompt và thiết kế điểm quan hệ v1 là hai vấn đề chính có bằng chứng. Đã sửa prompt/đối chứng/setup, chưa chứng minh giải pháp ba nhánh là tốt. Không mở test.

## Đối chiếu cũ–mới

| Phương pháp | Dev cũ 3.000: Macro-F1 | Dev mới 1.500: Macro-F1 |
|---|---:|---:|
| Hàm predict cũ, mean ba seed | 30,65% | 22,83% |
| V1 chỉ ảnh | 18,59% | 20,59% |
| V1 ba nhánh thích nghi | 7,49% | 9,58% |
| V2 chỉ ảnh | Chưa chạy | 37,38% |
| V2 ảnh + tiêu đề | Chưa chạy | 35,87% |
| V2 ba nhánh thích nghi | Chưa chạy | 27,58% |

Phép thử cũ dùng phương pháp/chế độ thích nghi khác, chỉ để chẩn đoán theo yêu cầu, không tái đưa StatA/cascade vào solution chính. Cohort cũ lệch lớp, có 81 ID giao cohort mới và metadata cũ thiếu SHA trọng số/tokenizer; không dùng chênh Accuracy giữa cohort để suy ra chất lượng dữ liệu. Các kết quả v2 là post-hoc dev, prompt sửa sau khi đã xem dev, không phải đánh giá độc lập hoặc kết quả test. Prototype v2 encode trên CPU, query dùng cache CUDA, khóa cùng checkpoint/tokenizer/preprocessing; không giả fingerprint runtime giống nhau.

## Các vấn đề và bằng chứng

1. Prompt Imposter v1 chỉ nói giả danh nguồn tin. [Fakeddit §3.3 và bảng 7](https://arxiv.org/html/1911.03854v2) dùng hai subreddit sinh văn bản từ bot. Prompt Satire bỏ bìa album hư cấu; False Connection bỏ pareidolia/góc nhìn; Misleading bỏ poster cổ động/clickbait. V2 bổ sung đúng phạm vi, ba cặp/lớp như v1.
2. Giữ nguyên query/scorer và đổi prompt: image 20,59→37,38%; title 6,67→24,48%; fixed_vt 6,56→35,87% Macro-F1. Cùng tên lớp có F1 19,83% ở cả hai lượt, là negative control. Đây là bằng chứng tác động prompt, không tách riêng tác động của từng câu mô tả.
3. Nhánh quan hệ v1 đoán Misleading cho toàn bộ 1.500 mẫu; v2 vẫn đoán Imposter 235 và Manipulated 1.265, không phủ đủ lớp. Prototype text–text không tự đại diện được quan hệ ảnh–tiêu đề theo sáu lớp. Routing entropy có thể ưu tiên một nhánh thiên lệch nhưng sắc nét; không gọi nó learned gate hoặc xác suất nhánh đúng. V2 ba nhánh vẫn kém fixed_vt 8,29 điểm phần trăm. Chưa giữ gate/quan hệ zero-shot làm phương án thắng.
4. Các ablation `relation_abs/product/cosine` v1 thực tế là fusion I+T+R, không phải R-only. Giữ nguyên tên/công thức cũ để replay, thêm các control `relation_only`, `relation_abs_only`, `relation_product_only`. `relation_cosine_distance` dùng khoảng cách cosine scalar thay vì chuẩn hóa scalar thành +1. Đây là control sửa phép đo, không tuyên bố sửa được transfer.
5. Thêm fusion softmax cùng scale cố định (không fit, không calibration) để đối chiếu đơn vị điểm. Với v2, fixed_vt_prob 35,72%, chưa hơn raw fixed_vt 35,87%; fixed_vtr_prob 27,76%, không cứu được R. Không thêm tuning scale/weight theo test.
6. Setup mặc định cũ trỏ bundle v1 và suffix run v1 cố định. Prepare mặc định v2, cho phép `--revision v1` khi replay, run ghi version config. ID bundle băm cả wheel/config/bank/kernel; kiểm thiếu/nhiều wheel và hash wheel trước install. Không thể đổi bank mà vô tình giữ identity code cũ. Các bundle đã upload cũ không bị ghi đè.

## Dataset

192 cặp đã xem trực tiếp, 32/lớp, dự đoán khóa trước khi mở nhãn. Tất cả decode được, hash khớp manifest/receipt, tiêu đề/nhãn/ID/dòng nguồn khớp TSV chính thức và đủ min5. Chưa thấy lỗi tráo ảnh/nhãn ở phạm vi này. Hash không chứng minh nội dung URL hiện tại hoặc sự thật sự kiện.

Có ảnh nội dung yếu: `8eeuhl` khung báo gần như ô xám; `799ej2` quảng cáo/ô xám. Một khung GIF có thể không biểu đạt cả diễn biến. `clean_title` bỏ số/dấu câu theo nguồn, có thể mất ngữ nghĩa. Đây là hạn chế dữ liệu/đầu vào, không tự đổi nhãn hay loại mẫu sau khi xem lỗi model. Muốn cohort chất lượng ảnh mới phải có quy tắc và artifact revision riêng. Xem `artifacts/fakeddit_v3/manual_audits/REVIEW.md`.

## Sửa và kiểm tra

- Config mới: `zeroshot_v2.json`, bank `zeroshot_bank_v2.json`; v1 nguyên trạng.
- `tools/diagnose_zeroshot.py`: 36 prompt mới, 1.500 feature dev có sẵn, 24 lượt điểm gồm hai bank, không encode ảnh hoặc train.
- Artifact: `artifacts/fakeddit_v3/diagnostics/zeroshot_v2_20261130/`; results đúng cây `results/zero_shot/diagnostic_v2_<method>/dev_n1500/20261130_taxonomy_v2/`. Lưu scores, alpha, đóng góp, raw scores của probability fusion, ID và nhãn để replay.
- Replay sáu scorer v1 so với output Kaggle: sai khác tối đa 3,28e-7 do phép tính float, không có thay đổi đáng kể về dự đoán/metric.
- 66 test đạt; một test HTTP loopback bị sandbox chặn, chưa kiểm lại ngoài sandbox. Chín test zero-shot đạt, coverage module 94%. Ruff và git diff --check đạt. Test dữ liệu tổng hợp không xác nhận chất lượng nghiên cứu.
- Wheel/sdist và bundle v2 đã build/prepare local. Chưa upload bản v2, chưa gửi job mới hay mở test; bundle cũ trên Kaggle không tự cập nhật theo code local.

## Việc tiếp theo

Giữ fixed_vt v2 làm ứng viên ảnh–tiêu đề đơn giản để đánh giá tiếp; image-only chỉ là tham chiếu. Chưa khóa phương pháp trước khi kiểm độ ổn định và calibration. Few-shot vẫn là extension học head/gate bằng support train đúng protocol, chưa chạy lượt mới. Cần lặp đánh giá v2 bằng runtime cloud đồng nhất trước kết luận; không hứa đạt ngưỡng Accuracy nào.

## Hẹn giờ khi máy tắt

Kaggle hỗ trợ lịch server-side trong Settings → Schedule a notebook to run: https://www.kaggle.com/docs/notebooks . Codex Cloud có thể chạy độc lập máy local: https://learn.chatgpt.com/docs/cloud . Phiên hiện tại chưa có công cụ hẹn lịch Kaggle hoặc môi trường Codex Cloud được kết nối; không cài cron/launchd rồi nói nó chạy khi máy tắt. Chưa tạo lịch 7:30 hoặc thay đổi credentials. Cần chọn rõ hẹn job Kaggle hay tác vụ Codex và kết nối môi trường cloud tương ứng.

## Replay scoring v3, không nạp backbone

```sh
.venv/bin/python -m fakeddit_v3 score-study \
  --dataset data/sources/fakeddit_v3/balanced_ctx77_quality_v33 \
  --cache artifacts/fakeddit_v3/studies/20261130T124439Z_fakeddit_zs_v2/dev_cache \
  --prototypes artifacts/fakeddit_v3/studies/20261130T124439Z_fakeddit_zs_v2/prototypes \
  --zero-config configs/fakeddit_v3/zeroshot_v3.json \
  --output /path/to/new/comparison
```

Từ chối output tồn tại/cohort hoặc số query không khớp. Cache đã đúng v3.3 dùng chung giữa classifier. Chỉ chấm điểm feature; không đổi dataset hoặc tự nạp weights. Kiểm binary suy ra bằng `tools/evaluate_binary.py --source /path/to/new/comparison --output /path/to/new/binary`. Code v3 chưa upload; không chạy lại bundle v2 rồi gọi đó là v3.

## Đối chiếu v3 trên dataset cũ

Đã chạy scoring-only trên đúng3000dev min5 cũ: fusion mới Macro-F1 sáu lớp39.75%, binary suy ra53.93%; trên dev mới là40.59% và54.14%. Xem [biên bản và giới hạn](../artifacts/fakeddit_v3/cross_cohort_trials/v3_on_legacy_min5_20261130/REVIEW.md). Không thể quy điểm thấp chủ yếu cho bộ mới. Lượt so này không mở test hoặc học từ support cũ.

## Reference DCLIP/Waffle cũ trên v3.3

Đã encode1.694 prompt riêng, không chạy lại ảnh; đủ7Waffle seed0–6. DCLIP/Waffle chỉ ảnh và control unit mean không hơn baseline hiện tại. Fusion chuyển thể image-title tốt nhất28.61% Macro-F1, dưới40.59%. Chi tiết: [biên bản và đầy đủ hai task](../artifacts/fakeddit_v3/result_audits/legacy_prompt_references_v33/REVIEW.md). Không đưa vào phương án chính; test vẫn đóng.

Cập nhật sau rà công thức code cũ: có ứng viên weighting VT mới vượt mức40,59% trên cùng dev; xem [đối chiếu source và kết quả hiện hành](SOLUTION_DIRECTION.md#rà-code-cũ-điều-chỉnh-có-đối-chứng-trên-cohort-mới). Các mục trước giữ để truy vết từng lượt, không dùng kết luận “chưa cải thiện” của một lượt cũ làm trạng thái cuối cùng.

## Few-shot: chẩn đoán gate và thử sửa sau lượt Kaggle đầy đủ

Run `20261130T153245Z_fakeddit_zs_v3` đã tải đủ: 1.699 file, khoảng 121,6 MB; checksum đạt. Metric replay đạt 28 lượt zero-shot và 35 lượt few-shot được chọn. Các con số bên dưới là Macro-F1 dev_model, không phải test.

Fusion cố định đạt 72,09 ± 1,21%; concat VT 70,80 ± 0,90%; concat VTR 72,01 ± 1,05%. Thêm relation vào concat tăng trung bình 1,22 điểm phần trăm và tăng ở cả năm seed. Recall Imposter tăng 4,40 điểm; Misleading giảm 0,40 điểm. Fusion cố định hơn concat VT 1,30 điểm, cũng tăng ở cả năm seed; chưa có cơ sở tuyên bố tốt hơn concat VTR với khoảng cách chỉ 0,08 điểm.

Gate cũ đạt 62,03 ± 0,80%. Logits/alpha lưu cho thấy cả năm seed chọn nhánh ảnh gần như hoàn toàn trên toàn bộ 1.497 mẫu. Đây là gate collapse quan sát được; cơ chế gradient ưu tiên một nhánh sớm là giả thuyết giải thích, không phải lỗi tráo dữ liệu đã được chứng minh.

Đã thực hiện phép thử có cấu hình riêng, không thay bảy phương án cũ: ba biến thể, cùng support 64/lớp, cùng năm seed và grid 6 cấu hình/biến thể, 200 epoch; tổng 90 fit. Không đổi backbone, cache, quota, test hoặc dùng nhãn dev để cập nhật trọng số.

| Biến thể | Macro-F1 dev, mean ± std (%) | Kết luận |
|---|---:|---|
| Gate khởi tạo uniform | 62,03 ± 0,54 | Vẫn collapse; khởi tạo đơn thuần không đủ |
| Fusion cố định + auxiliary CE từng nhánh, hệ số 0,3 | 71,80 ± 1,44 | Không hơn fusion cố định cũ |
| Gate uniform + auxiliary CE 0,3 + KL về uniform 0,1 | 69,13 ± 1,05 | Ngăn collapse, nhưng thấp hơn fusion cố định ở cả năm seed |

Gate regularized có alpha trung bình khoảng 0,45–0,51 ảnh, 0,37–0,41 tiêu đề, 0,12–0,14 quan hệ. Tránh collapse không tự bảo đảm cải thiện phân loại. Hệ số loss được ấn định trước lượt này; chưa tìm kiếm thêm hệ số để săn điểm dev. Thay đổi gộp auxiliary/regularization không cho phép quy toàn bộ tác dụng riêng cho KL.

Artifact gọn tại `artifacts/fakeddit_v3/diagnostics/gate_repair_v1/`: plan, support, bảng candidate, một file scores cho tất cả trial, một file weights cho 15 head được chọn. Đã replay đủ 90 lượt metric. Code `tools/try_gate_repair.py`; model mới nằm trong `EXPERIMENTAL_METHODS`, không tự thêm vào protocol chính. Các kết quả chuyển thể là thiết kế thử nghiệm của dự án, không phải tái lập CAFE.

Đối chứng môi trường: tái huấn luyện fusion cố định với cấu hình đã chọn trên đúng năm support ở máy local. Macro-F1 khớp kết quả Kaggle chính xác ở cả năm seed (delta 0). Biên bản `artifacts/fakeddit_v3/result_audits/gate_repair_v1/baseline_control.json`; thêm năm fit kiểm soát, tổng 95 fit trong lượt chẩn đoán này. Kiểm tra 14 unit test đạt; Ruff và diff check đạt.

Quyết định hiện tại: giữ fusion cố định và concat VTR làm hai ứng viên mạnh; không nâng gate lên chính. Giai đoạn zero-shot vẫn có kết quả riêng; nâng few-shot không được trình bày thành cải thiện zero-shot. Các chênh lệch hiện là exploratory trên dev đã dùng nhiều lần, chưa có xác nhận độc lập. Chưa mở calibration/test hay thay nhãn/cohort.
