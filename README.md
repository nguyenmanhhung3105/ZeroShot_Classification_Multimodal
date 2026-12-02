# Fakeddit · Ảnh, tiêu đề và quan hệ

## Kết quả nghiên cứu mới — contextual zero-shot, 02/12/2026

Trên cùng2.997 validate, MetaCLIP2 đóng băng; các số là **Macro-F1**, test chưa mở:

| Ứng viên | 2way | 6way |
|---|---:|---:|
| Contextual nhánh điểm cao |63,97±.33%|58,17±.16%|
| Contextual fusion thận trọng |63,97±.33%|54,73±.06%|

Đây là **thích nghi bằng query không nhãn**, có phụ thuộc batch/context;±là grouping seed, không phải train seed. Six raw58,17% giảm recall một số lớp và quá tự tin; fusion10% vượt v2 thêm1,81điểm, worst recall giảm2,20điểm khi đổi reference/grouping. Binary tăng3,20điểm so ứng viên trước. Confidence chưa calibration; few-shot không tự tăng khi ghép thêm StatA nên giữ baseline few-shot.

API nghiên cứu ở `zero_context.py`, config `configs/fakeddit_v3/zero_context_candidate_v2.json`. **Demo và job mặc định chưa đổi**, không truyền config này vào `--zero-config` của baseline demo. [Cơ chế, số liệu và giới hạn](docs/NEW_DIRECTION_REVIEW.md#sửa-prior-và-chọn-reference-đúng-điểm-nghẽn--contextual_zero_upgrade_v1). Các mốc bên dưới giữ lịch sử, không thay kết quả mới này.



**Kiểm few-shot cùng384support:** đã thử regularization/covariance, OOF score correction, support-conditioned prior, learned-context và rotation/bootstrapping. Chưa có nâng cấp ổn định; giữ baseline79,46% binary /76,59% six. Rotation control76,85% không vượt mốc nghiên cứu76,86% trước đó. [Kết quả và760replays](docs/NEW_DIRECTION_REVIEW.md#kiểm-riêng-few-shot-cùng384-support--few_extensions_v1).

## Phạm vi đã chốt theo tên đề tài — 02/12/2026

Tên đề tài: **Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision–Language Models**.

- **Phần chính:** MetaCLIP2 Worldwide đóng băng, nhận ảnh và tiêu đề gốc; prompt mô tả nhãn được mã hóa bằng đúng text encoder/tokenizer. Scorer zero-shot không fit classifier/gate bằng nhãn Fakeddit. Có hai task độc lập2-way và6-way; collapse từ6-way là tham chiếu riêng.
- **Phần bổ sung:** head học bằng support là few-shot; báo cáo riêng ngân sách support và nhãn train dùng để chọn cấu hình/calibration. Các mức64/128/200 mẫu mỗi lớp nguồn không phải cùng ngân sách; không dùng điểm few-shot để thay đóng góp zero-shot.
- **Lựa chọn có nhãn:** chọn bank, prompt hoặc trọng số bằng nhãn train là readout được điều chỉnh bằng supervision, phải báo cáo riêng khỏi kết quả zero-shot không chọn bằng nhãn. Tên thư mục lịch sử `results/zero_shot/readout_audit/` không quyết định chế độ học; đọc `plan.json` và `train_selection.json`. Các thử nghiệm chọn nhiều lần trên dev vẫn là exploratory.
- **Thích nghi không nhãn:** graph/StatA sử dụng train hoặc batch query không nhãn phải ghi rõ adaptation/transductive và nguồn thông tin, không gộp với baseline không thích nghi.
- **Giới hạn thực tế:** zero-shot chính hiện là fusion điểm ảnh–tiêu đề độc lập. Phù hợp phân loại đa phương thức, nhưng chưa có bằng chứng giải pháp hiểu quan hệ ngữ nghĩa như người. Quan hệ/gate học trong few-shot không được mô tả là thành phần đã thành công của zero-shot.
- **Demo cập nhật:** đã có luồng zero-shot hai task qua `--zero-config configs/fakeddit_v3/zero_demo_fixed_v1.json`, không nạp head học bằng nhãn. Bundle `--bundle` lịch sử vẫn là few-shot sáu lớp. Giao diện phân biệt regime, task, softmax thô và bằng chứng; xem lệnh chạy bên dưới/IMPLEMENTATION.md.

MetaCLIP2 thuộc nhóm VLM tiền huấn luyện nên phù hợp tên đề tài. Không cần đổi sang GPT-4V để phù hợp tên, và các phép reasoning/retrieval của LEMMA không được xem là thao tác sẵn có của CLIP.

**Kiểm chứng mới:** sau khi chốt phạm vi, đã chạy lại `taxonomy_transfer_v1` thành công:12 canary native khớp (maxerror4.17e-7),36prompt mới. Bank taxonomy giảm Macro-F1 nên không thay baseline. Native smoke một cặp đầu vào cho2task và browser synthetic/replay đã đạt; không dùng smoke làm metric chất lượng. Lượt hủy trước đó không tạo kết quả hoàn tất; artifact cùng tên hiện là lượt chạy lại thành công. [Kiểm toán và số liệu](docs/NEW_DIRECTION_REVIEW.md).


**Mốc lịch sử01/12/2026:** dự án có [hai task độc lập2-way và6-way](docs/TWO_TASKS.md), mỗi task gồm zero-shot và few-shot. Direct2-way dùng128 support/seed; [ứng viên few-shot6-way chính](docs/SEMANTIC_COVARIANCE_METHOD.md) đạt76,19±0,78% Macro-F1 dev với384 support/seed và có bundle local. Không so hai task như cùng ngân sách. [Lượt khắc phục mới](docs/NEW_DIRECTION_REVIEW.md) đã thử OpenAI CLIP, hai encoder riêng và graph train-only: graph ảnh–tiêu đề đạt47,85% so với baseline45,23%, dùng thêm2999 train không nhãn; control chưa xác nhận lợi ích quan hệ ngữ nghĩa. Graph còn là ứng viên nghiên cứu, chưa thay main hoặc có calibration/evidence/demo.98 test liên quan đạt; test dataset còn đóng. Những mốc29–30/11 bên dưới giữ lịch sử, không thay trạng thái này.

**Cập nhật scoring v3 (30/11):** ứng viên zero-shot mới dùng prototype trung bình được chuẩn hóa và fusion ảnh–tiêu đề cố định; nhánh quan hệ text–text và routing entropy v2 chỉ giữ để replay/đối chứng, không còn là ứng viên chính. Learned relation/gate chỉ áp dụng few-shot. Kết quả dev và giới hạn Real/Fake ở [biên bản v3](artifacts/fakeddit_v3/result_audits/20261130_prototype_v3_quality/REVIEW.md). Không phải test độc lập.

**Kiểm tiếp01/12:** residual bilinear, graph thêm quan hệ và đặc trưng patch–token chưa vượt screen; đã replay168 metric records và40 head. [RCA runtime](docs/NEW_DIRECTION_REVIEW.md) kiểm chứng7 ảnh lệch vector do thứ tự resize của Pillow13/10.2; tạo lại cache không đổi dự đoán zero-shot trên1497 dev. Builder bundle nay từ chối dependency train/serving không tương thích. Bundle lịch sử thiếu provenance có `training_runtime_checked=false`, chưa tự xác nhận lại calibration trên runtime mới.163 unit test đạt; một HTTP loopback test bị sandbox chặn. Chưa có nâng cấp mới thay main, chưa mở test.

**Thử ghép phương pháp cũ:** đã thêm StatA/DCLIP/WaffleCLIP/Waffle semantic vào ứng viên mới, cùng cohort/support và cả2-way/6-way. Zero-shot graph+StatA six-way49,25% so với47,85%, nhưng mất8,40/8,70 điểm recall ở Imposter/Misleading, chưa đạt screen. Prompt cũ và StatA chưa cải thiện few-shot; main76,19% giữ làm mốc. [Báo cáo, cấu hình và lệnh](docs/NEW_DIRECTION_REVIEW.md) có1088 lượt so sánh+576 follow-up về scale,170 unit test đạt; một HTTP test vẫn bị sandbox chặn. Chưa calibration/can thiệp giải thích thật cho biến thể hoặc mở test/gửi job.

**Đối chiếu chỉ ảnh trên dev cũ:** code StatA hiện tại+prototype cũ tái lập71,29% binary trên đúng3000 mẫu; đổi sang prototype hiện tại còn60,59%. Six-way unit-image26,92→38,51% khi đổi prototype; StatA tương ứng31,36→44,40% (old-prototype StatA6 là control mới). [Kết quả kiểm chéo và giới hạn](docs/NEW_DIRECTION_REVIEW.md) cho thấy ảnh hưởng lớn của prompt/prototype, chưa đủ kết luận data hỏng hoặc ngưỡng5 từ sai.273 score replay;171 test đạt, một HTTP test bị sandbox chặn. Chưa đọc raw/train/test hoặc encode lại ảnh.

**Rà chất lượng cohort:** đã bổ sung quy tắc ≥5 từ v2 để chữ cái viết giãn không được tính thành nhiều từ. [Revision train/dev v3.3](docs/COHORT_QUALITY.md) giữ cohort cũ bất biến, cách ly ảnh quảng cáo được xác nhận, không tự bù quota, không mở test. Các kết quả và gói Kaggle cũ vẫn thuộc v3.2; chưa được coi là kết quả của v3.3.

**Chẩn đoán 30/11/2026:** đã có [revision zero-shot v2 và kết quả dev](docs/ZEROSHOT_DIAGNOSIS.md). Prompt v1 lệch taxonomy; v2 cải thiện nhưng nhánh quan hệ/gate zero-shot vẫn kém baseline hai nhánh. Chưa mở test hoặc upload v2.

Phân loại ảnh và tiêu đề bằng MetaCLIP2 Worldwide đóng băng cho **task2-way Real/Fake và task6-way**. Zero-shot là hướng nghiên cứu chính; few-shot học head là phần mở rộng. Mỗi task có model/metric/support riêng; task6-way còn xuất nhóm Real/Fake suy từ nhãn sáu lớp. Confidence và bằng chứng giải thích độc lập.

**Trọng tâm đã được người dùng làm rõ:** xây dựng solution zero-shot riêng làm đóng góp chính, sau đó bổ sung few-shot để đo khả năng cải thiện. Zero-shot không học head/gate bằng nhãn Fakeddit; ba nhánh với gate được học thuộc phần mở rộng few-shot. Đã có runner zero-shot ứng viên v1 và phần mở rộng few-shot; xem [lệnh chạy Kaggle](docs/KAGGLE_RUN.md). Chưa có kết quả đánh giá dev đầy đủ. Chỉ tải ảnh của danh sách mẫu đã chọn theo ngân sách; bộ tải toàn bộ đã dừng. Xem [bổ sung phạm vi](docs/FAKEDDIT_V3_SPEC.md#12-làm-rõ-thứ-tự-zero-shot-trước-few-shot-sau).

**Đã có dữ liệu và chạy thử thật thành công:** MetaCLIP2 đóng băng → cache → học bảy head bằng 12 mẫu train → dự đoán 12 mẫu validate, đủ sáu lớp. Đây là kiểm tra tích hợp nhỏ, chưa phải pilot 64 mẫu/lớp hoặc đánh giá khoa học/test. Xem [trạng thái dữ liệu/model thật](docs/REAL_DATA_STATUS.md). Điểm smoke không phải kết quả nghiên cứu.

**Cohort mới đã đủ và kiểm độc lập:** 9.000 mẫu = train/dev/test mỗi split 3.000, mỗi lớp 500; tiêu đề ≥5 từ, ảnh/nhãn/provenance/dedup/context đã kiểm. [Biên bản và support](artifacts/fakeddit_v3/balanced500_final_audit/report.json). Dataset: `data/sources/fakeddit_v3/balanced500_ctx77_v32/`; đã thử nhỏ 12 train + 12 dev trên cohort này, chưa encode toàn cohort hoặc đánh giá test.

[Preflight trước Kaggle](docs/KAGGLE_PREFLIGHT.md): đã kiểm lại 9.000 mẫu, sửa đường dẫn chuyển máy/kiểm hash ảnh/tùy chọn GPU và đạt 47 test. Gói train/dev 6.000 mẫu (~432,77 MB) và code zero-shot v1 đã upload, Kaggle báo ready. Runner đã kiểm thật nhỏ; chưa khởi chạy GPU Kaggle. Xem [lệnh chạy và lấy kết quả](docs/KAGGLE_RUN.md).

[Xem một hình tổng quan](docs/assets/zero_to_fewshot.png): zero-shot chính và few-shot bổ sung, ghi rõ phần chuyển thể chưa kiểm chứng. Bộ sơ đồ SVG/diagrams.net cũ đã xóa theo yêu cầu. [Đối chiếu bài báo và thiết kế đề xuất](docs/FAKEDDIT_V3_SPEC.md#13-đối-chiếu-bài-báo-và-thiết-kế-zero-shot-đề-xuất). [Tải ảnh theo quota 500/lớp/split](docs/DATA_ACQUISITION.md).

## Chạy nhanh

Môi trường đang dùng là `.venv`; `venv/` cũ đã dọn vì không còn được code v3 sử dụng. Với checkout mới:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

Tạo kế hoạch offline và kiểm hệ thống, không đọc dữ liệu hoặc tải model thật:

```sh
.venv/bin/fakeddit prepare-only --config configs/fakeddit_v3/pilot.json --output artifacts/fakeddit_v3/plan_01
.venv/bin/fakeddit smoke --output artifacts/fakeddit_v3/smoke_01
.venv/bin/python -m unittest discover -s tests -v
```

Output phải là đường dẫn mới. Smoke dùng ảnh/TSV/encoder giả, 2 support/lớp, 2 epoch, 1 cấu hình và đủ 5 seed chỉ để kiểm hệ thống. Pilot thật vẫn khóa 64/lớp, 200 epoch và grid 6 cấu hình.

Tập chạy thử thật đã chuẩn bị tại `data/sources/fakeddit_v3/trial_dataset/`; kết quả hiện có tại `artifacts/fakeddit_v3/real_trial/report.json`. Có thể replay lượt kiểm tra với output mới:

```sh
.venv/bin/fakeddit run-trial --dataset data/sources/fakeddit_v3/trial_dataset --runtime-lock artifacts/fakeddit_v3/assets/runtime-lock.json --output artifacts/fakeddit_v3/real_trial_02
```

Lệnh này encode đúng 24 ảnh, fit head 2 epoch bằng train; không chọn model, không fit calibration hoặc mở test. Dataset/model/artifact là tài nguyên local, không đi kèm checkout Git.

Demo local:

```sh
.venv/bin/fakeddit serve --synthetic
```

Mở **http://127.0.0.1:8765**. Nhập [ảnh mèo đã tải](docs/assets/cat.jpg), tiêu đề đa ngôn ngữ và thử occlusion. [Nguồn/giấy phép ảnh](docs/assets/ATTRIBUTION.md). Demo này dùng encoder giả và head chưa huấn luyện, luôn có banner minh họa. Chạy `fakeddit serve` không có cờ để chỉ xem lại JSON, không nạp model.

Lưu và xem lại kết quả minh họa:

```sh
.venv/bin/fakeddit predict --synthetic --image docs/assets/cat.jpg --title "Một chú mèo đang nhìn về phía máy ảnh" --language vi --explain --output artifacts/fakeddit_v3/cat_01
.venv/bin/fakeddit replay --input artifacts/fakeddit_v3/cat_01/result.json --output artifacts/fakeddit_v3/replay_01
```

## Bố trí

```text
src/fakeddit_v3/       nghiệp vụ, CLI, schema, template, web
configs/fakeddit_v3/   pilot mới và config builder mẫu
tests/                unit/integration tổng hợp, browser QA riêng
docs/                 đặc tả, hướng dẫn và kiểm tra
artifacts/            output từng run có checksum, ngoài Git
results/              kết quả zero_shot/few_shot theo phương pháp, số mẫu và run_id; smoke riêng
archive/, backups/    bộ cũ và snapshot local, ngoài Git
```

- [AGENTS.md](AGENTS.md): quy tắc và giới hạn dữ liệu.
- [Đặc tả](docs/FAKEDDIT_V3_SPEC.md): nguồn nhãn và quyết định nghiên cứu.
- [Triển khai và kiểm chứng](docs/IMPLEMENTATION.md): từng bước, runtime lock, lệnh và giới hạn.
- [Điều hướng](docs/CODEX-NAVIGATION-GUIDE.md): trách nhiệm từng module.
- [Chuyển đổi/khôi phục](docs/MIGRATION.md): bảo toàn bộ cũ.

Package mới không import hoặc chạy v2. Chưa commit/push hoặc gửi job.

Quy ước kết quả mới đã chốt ở [IMPLEMENTATION.md](docs/IMPLEMENTATION.md): `results/zero_shot/<method>/dev_n1500/<run_id>/` và `results/few_shot/<method>/dev_n1500_shot64/<run_id>/`. Cache dùng chung/hồ sơ vận hành ở `artifacts/`; runner `study` xuất theo cây mới, kết quả cũ không di chuyển.
