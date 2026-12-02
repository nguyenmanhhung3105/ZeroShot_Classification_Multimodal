# Triển khai và kiểm chứng v3

## Quy ước lưu kết quả đã chốt

Kết quả nghiên cứu mới dùng cấu trúc sau, bỏ tầng dataset/backbone vì phạm vi hiện tại chỉ có Fakeddit và MetaCLIP2 Worldwide:

```text
results/
├── zero_shot/<method>/dev_n1500/<run_id>/
├── few_shot/<method>/dev_n1500_shot64/<run_id>/
└── smoke/<run_id>/
```

`n1500` là số mẫu query được đánh giá trên dev_model, không phải tổng dataset. `shot64` là 64 support mỗi lớp, tổng 384 support/seed. Các split/số mẫu khác phải có tên tương ứng, không dùng lại tên dev cho test. `run_id` chứa thời điểm và mã cấu hình, không ghi đè lượt trước.

Mỗi run giữ bảng tổng hợp, dự đoán có ID, config, identity/provenance, log và checksum. Few-shot giữ `support.json`, kết quả từng `seed_11/`, `seed_23/`, `seed_37/`, `seed_53/`, `seed_71/` và bảng mean/std chung; không chọn seed đẹp nhất. Zero-shot cố định không tạo std từ các lần lặp giống hệt. Dataset/cohort/backbone/checkpoint/tokenizer và chế độ học luôn ghi trong metadata dù không xuất hiện trên đường dẫn.

Cache dùng chung, hồ sơ chuẩn bị/upload và artifact vận hành ở `artifacts/fakeddit_v3/`; không nhân bản cache vào từng phương pháp. Kết quả smoke phải ghi rõ kiểm tích hợp, không dùng làm metric khoa học. Nếu một job tạo nhiều phương án, giữ output gốc một nơi và ghi provenance/checksum khi xuất kết quả theo phương pháp.

Đây là quy ước đã được người dùng duyệt. Runner `study` mới xuất kết quả tự động theo cây này; các lệnh thành phần vẫn nhận `--output` tường minh. Không tự di chuyển artifact cũ vì các lock/checksum có thể tham chiếu đường dẫn đã lưu. Các đường dẫn `artifacts/...` trong lệnh và biên bản lịch sử bên dưới phản ánh những lần chuẩn bị/kiểm tra trước khi chốt quy ước này.

**Trạng thái hiện tại:** cohort mới 9.000 mẫu đã hoàn tất và kiểm độc lập, 500/lớp/split; support/dev roles đã lưu. Kiểm tích hợp thật 12 train + 12 validate trước đó đã đạt. Đã triển khai zero-shot ứng viên v1, thử thật trên 12 feature dev; head/gate được học thuộc few-shot. Chưa chạy đánh giá dev đầy đủ hoặc chọn phương pháp/đánh giá test. Xem [lệnh Kaggle hiện tại](KAGGLE_RUN.md). Xem [trạng thái thật](REAL_DATA_STATUS.md), [tải ảnh](DATA_ACQUISITION.md) và [một hình tổng quan mới](assets/zero_to_fewshot.png).

[Mốc preflight trước triển khai zero-shot](KAGGLE_PREFLIGHT.md): 47/47 test, coverage khoảng 87%, cohort audit lại đạt; đã chuẩn bị ZIP chỉ train/dev và kiểm chuyển đường dẫn từ wheel. Chưa chạy GPU/Kaggle hoặc hoàn thiện runner zero-shot.

Nguồn yêu cầu: [đặc tả](FAKEDDIT_V3_SPEC.md). Code đã có khác với thí nghiệm thật đã chạy; hiện chưa có số liệu khoa học v3.

## Sản phẩm từng bước

| Bước | Đã triển khai | Kiểm / chưa thực thi |
|---|---|---|
| 1 | Spec, mapping tác giả, pilot mới, archive/backup | Nguồn gốc đã đối chiếu; chưa có cohort thật |
| 2 | Streaming builder/SQLite dedup/config/schema/provenance | TSV và ảnh tổng hợp, không raw thật |
| 3 | Frozen adapter/runtime-lock/cache/fingerprint | Đã kiểm giả và tích hợp thật 24 mẫu; chưa encode cohort nghiên cứu |
| 4 | Sáu phương án và fixed_capacity, AdamW, replay | Feature tổng hợp, alpha/logit sum, đổi nhãn đánh giá không đổi dự đoán |
| 5 | Runner/grid/CSV/metric/paired-seed/selection | Smoke đủ 5 seed; chưa chọn model khoa học |
| 6 | Branch contribution, reviewed spans, occlusion/random control | Model giả, fixed target; chưa giải thích hàng loạt |
| 7 | Temperature/held-out/SVG/threshold/transfer/output/template | Logits tổng hợp; chưa có dịch rà soát hoặc calibration thật |
| 8 | Demo/CLI/replay/prepare-only/seal | Local synthetic và browser; không niêm phong/mở test thật |

## Builder

Sau khi được cấp quyền nguồn và ảnh, sửa bản sao `configs/fakeddit_v3/dataset.example.json` rồi chạy:

```sh
.venv/bin/fakeddit build --config /path/to/authorized-dataset.json --allow-source-access --output artifacts/fakeddit_v3/cohort_01
```

Lệnh này chưa thực thi trên nguồn thật. Không dùng `dataraw/` hoặc `data_process/` bị chặn. Builder không tải ảnh hoặc thay mẫu lỗi. Output root có manifest/audit/rejections/checksums; mỗi `train/`, `dev/`, `test/` có samples/labels riêng, để runner dev không cần mở test. Schema ở `schemas/dataset.json`, `$defs` mô tả sample/label/rejection.

Accepted sample không có nhãn, kể cả nhãn nguồn; labels là sidecar. Rejection giữ provenance và trường/hash tính được trước lỗi; lỗi quyền đọc hệ thống làm dừng. Contraction là một từ; hyphen/dash tách từ; punctuation-only/numeric-only không tính. Rule min5 tiếng Anh không áp cho input demo đa ngôn ngữ. Không cosine/emotion filtering, không đổi quota. Dedup connected components qua ID/pixel hash/casefold text; cách ly cả nhóm cross-split hoặc conflicting labels.

## Runtime/cache thật

```sh
.venv/bin/python -m pip install -e '.[encoder]'
.venv/bin/fakeddit runtime-lock --checkpoint /local/metaclip2_h14_quickgelu_224px_worldwide.pt --tokenizer-dir /local/xlm-v-base --revision VERIFIED_SOURCE_REVISIONS --output artifacts/fakeddit_v3/runtime-lock.json
.venv/bin/fakeddit encode --dataset artifacts/fakeddit_v3/cohort_01 --split train --runtime-lock artifacts/fakeddit_v3/runtime-lock.json --output artifacts/fakeddit_v3/train_cache
.venv/bin/fakeddit encode --dataset artifacts/fakeddit_v3/cohort_01 --split dev --runtime-lock artifacts/fakeddit_v3/runtime-lock.json --output artifacts/fakeddit_v3/dev_cache
```

`runtime-lock` nạp checkpoint cục bộ, hash checkpoint/tokenizer, ghi config/dependencies/context/dtype/preprocessing. Lock và cache thật đã được kiểm ở lượt tích hợp nhỏ; các lệnh encode toàn cohort phía trên chưa thực thi. Tokenizer chỉ nạp local, không tự download/fallback. Vector finite/unit norm, text vượt context bị từ chối trước truncation. Cache sai fingerprint/checksum/order bị từ chối. Encoder không nhận labels; `feature_block` đối chiếu cache input identity và sidecar.

Nguồn đối chiếu: [config open_clip 3.3.0](https://raw.githubusercontent.com/mlfoundations/open_clip/v3.3.0/src/open_clip/model_configs/ViT-H-14-worldwide-quickgelu.json), [HFTokenizer](https://github.com/mlfoundations/open_clip/blob/v3.3.0/src/open_clip/tokenizer.py), [MetaCLIP](https://github.com/facebookresearch/MetaCLIP). Revision nguồn cần ghi provenance riêng checkpoint/tokenizer khi chuẩn bị assets thật. String revision là khai báo của người vận hành; checksum xác minh bytes được dùng, không tự chứng minh nguồn tải hợp lệ.

## Evaluation và calibration

```sh
.venv/bin/fakeddit evaluate --config configs/fakeddit_v3/pilot.json --dataset artifacts/fakeddit_v3/cohort_01 --train-cache artifacts/fakeddit_v3/train_cache --dev-cache artifacts/fakeddit_v3/dev_cache --output artifacts/fakeddit_v3/dev_01
```

Đây là lệnh train head thật, chưa chạy. Lưu support/config/source/dependency/cache identity, mọi head/weights/logits/IDs, nhãn dev riêng, comparison JSON/CSV và checksums. Macro-F1 chính, Accuracy/BA/recall có mean/sample std đủ seed, confusion matrix từng run. Không refit bằng dev, không chọn seed tốt nhất. DCLIP/WaffleCLIP chỉ ghi modality/chế độ, không nhét metric cũ. Có cold/warm head inference, training và artifact bytes; encode/cache là chi phí chung, chưa benchmark thật.

`evaluation.replay_metrics` tính lại metric từ logits đã lưu, kiểm checksum và ID/order. Gate chỉ chọn khi qua tiêu chí spec; quyết định từ smoke không chọn phương pháp khoa học. Thiếu seed ghi incomplete.

Calibrate từng head/seed đã chọn theo phương pháp/hparam, không chọn seed đẹp nhất:

```sh
.venv/bin/fakeddit calibrate --dataset artifacts/fakeddit_v3/cohort_01 --dev-cache artifacts/fakeddit_v3/dev_cache --head /path/to/selected-method/seed-head --output artifacts/fakeddit_v3/calibration_seed11
```

Validate phân group cố định 50/20/15/15 cho dev_model/cal_fit/cal_eval/dev_review. T chỉ fit cal_fit, đánh giá cal_eval; threshold chỉ chọn dev_review. Nếu T không qua criterion thì T=1, uncalibrated. Có calibration JSON, reliability SVG trước/sau; 15-bin ECE, multiclass Brier sum. Risk–coverage, recall tính abstention/conditional và coverage từng lớp trong `review.curve`. Không coi risk thực nghiệm là bảo đảm deployment.

## Evidence và đa ngôn ngữ

Reviewed span `[start,end)` theo Unicode code point chuỗi gốc. Xóa original rồi normalize/encode lại, không dùng normalized offsets để đánh dấu original. `protected_spans` chặn cắt tên riêng/phủ định đã rà soát. Không có span an toàn thì không tự tách theo tiếng Anh: trả `UNSUPPORTED_SPAN_SEGMENTATION`, vẫn kiểm được ảnh. Chưa có bộ tự động phân cụm đa ngôn ngữ đã kiểm chứng.

Mỗi can thiệp gọi lại toàn classifier/gate, giữ target và raw target logit ban đầu. Occlusion 4×4 có tọa độ gốc; display PNG bỏ EXIF để overlay đúng tọa độ. Budget 49 lượt/10 giây kiểm giữa các lượt; không ngắt một kernel đang chạy. Random ảnh cùng shape/area; random text token-aligned gần độ dài, không match thì ghi unmatched và không dùng để available. Đây là occlusion, không tái lập đầy đủ RISE.

Mặc định chưa có evidence audit nên insufficient dù delta dương. Available cần rules version/audit, delta qua matched control, không hết budget. Cờ audit phải đến từ đánh giá dev thật; phần mềm không tự chứng minh cờ được khai báo. Không nhận vùng ảnh hưởng là vùng giả mạo.

`output.transfer_report` yêu cầu reviewer/translation_version, giữ source group cùng split/role/label, báo cáo theo tiếng và group. Chưa tạo dịch giả hoặc reviewer giả. Ngôn ngữ chưa kiểm calibration luôn review_required. Confidence và evidence_status độc lập; template tách khỏi dữ liệu tính toán.

## Seal và demo

`seal` nhận JSON các trường cohort/support/seeds/preprocessing/classifier/calibration/threshold và danh sách file artifact. Thiếu trường/file, sửa checksum hoặc output tồn tại sẽ dừng. Chưa có test executor để vô tình mở test khi chọn phương pháp.

Demo thật: `fakeddit serve --bundle /path/to/bundle`, gồm protocol.json, runtime-lock.json, calibration.json và head/. Seal phải bao phủ runtime/calibration/head. Sau audit mới khai báo validated_languages/evidence_rules trong calibration. Chưa có bundle nghiên cứu đã khóa/đánh giá; lượt kiểm tích hợp thật không thay bundle này. Synthetic không được trình bày thành live model.

Replay giữ `metadata.source_execution_mode`, nên synthetic mở lại vẫn có banner. UI có label/derived group/score/hai trạng thái/reason, branch contribution, vùng/cụm nếu available, JSON tải xuống. Service chỉ bind 127.0.0.1, kiểm Host/Origin, giới hạn request/pixel, không log input và không nhận đường dẫn hoặc URL ảnh từ web.

## Bằng chứng kiểm tra và giới hạn

RED ban đầu: test thất bại vì package chưa triển khai. Sau triển khai, test dùng checkpoint/tokenizer giả và dữ liệu tổng hợp. Không tạo checkpoint commit theo skill TDD vì AGENTS/user chỉ cho commit khi yêu cầu.

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m coverage run -m unittest discover -s tests -v
.venv/bin/python -m coverage report
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/python -m build --no-isolation
node --check src/fakeddit_v3/web/app.js
.venv/bin/python tests/browser_demo.py
```

HTTP/browser cần quyền loopback/Chrome headless. Browser dùng Chrome đã có, không tải Chromium. Kiểm form → JSON download → replay không gọi infer, ba viewport 375/768/1440, console/network và label form. Không baseline nên visual regression INCONCLUSIVE; chưa audit đầy đủ axe/screen reader/Core Web Vitals, không nhận đã đạt WCAG hoặc sẵn sàng production.

Regression mới nhất: **38/38 test đạt, coverage khoảng 88%**; ruff check/format, wheel/sdist build và diff whitespace đạt. [Báo cáo bàn giao code ban đầu](../artifacts/fakeddit_v3/verification/report.json) và [browser report](../artifacts/fakeddit_v3/browser_qa/report.json) là các mốc trước, không tính là browser được chạy lại trong lượt bổ sung bộ tải. Static type checker chưa cấu hình. Adapter thật đã qua kiểm tích hợp nhỏ; chưa annotation dịch/span thật, chưa chạy pilot hoặc mở test.

Ưu tiên tiếp: hoàn thiện/khóa runner zero-shot và bank mô tả, kiểm tích hợp ở môi trường đích rồi chạy dev đúng budget; sau đó few-shot và rà soát evidence/dịch/calibration. Cohort/context/support đã hoàn tất và kiểm lại trong preflight. Không dùng kết quả smoke hoặc lượt 2 mẫu/lớp làm số liệu chọn phương pháp.

## Xem và lập danh sách lọc ảnh — cập nhật02/12

Các đoạn trạng thái phía trên là mốc bàn giao ban đầu; tình trạng phương pháp/audit mới theo [review hiện tại](NEW_DIRECTION_REVIEW.md). Công cụ chất lượng ảnh mới **không tự xóa hoặc thay mẫu**. Giữ nguyên điều kiện ít nhất5 từ, train/dev chính thức, nhãn/role; không mở test, không dùng cosine, OCR hoặc dự đoán classifier để quyết định chất lượng ảnh.

Mở [gallery đã tạo cho5.996 ảnh](../artifacts/fakeddit_v3/image_review/v2/index.html) bằng Chrome/Safari:

```bash
open artifacts/fakeddit_v3/image_review/v2/index.html
```

Trang mặc định hiện10 mẫu gắn cờ:2 đồng màu,2 gần đồng màu,1 gần trống và5 kích thước nhỏ. Có thể chuyển sang toàn bộ ảnh, tìm ID/tiêu đề, lọc train/dev, xem ảnh đầy đủ, đánh dấu **giữ / loại khỏi đề xuất / cần kiểm tra thêm** và ghi chú. Nhãn Fakeddit/dự đoán model không hiển thị, tránh loại mẫu chỉ vì model đoán sai. Ảnh có chữ, meme, ảnh chỉnh sửa hoặc ảnh nhỏ không tự là ảnh không hợp lệ. Bộ quét dùng max std theo từng kênhRGB, tránh false positive poster màu có cùng luminance như grayscale audit trước.

Nhập tên người rà soát, quyết định và lý do khi loại, sau đó **Xuất quyết định JSON**. Dùng **Nhập quyết định đã lưu** để tiếp tục; localStorage chỉ hỗ trợ tiện ích, không bảo đảm lưu giữa trình duyệt/file URL. Việc xem hoặc xuất JSON không thay dataset. Nhóm đồng màu nên được xem trước; không chọn hàng loạt “loại” chỉ vì có cờ tự động.

Tạo đề xuất từ JSON đã review (thay đường dẫn Downloads đúng file vừa xuất):

```bash
.venv/bin/python tools/review_image_quality.py --stage proposal \
  --packet artifacts/fakeddit_v3/image_review/v2 \
  --decisions "$HOME/Downloads/image-quality-decisions.json" \
  --output artifacts/fakeddit_v3/image_review/proposal_v1
```

Đầu ra `proposal.json` có keep_ids/exclude_ids, counts trước/sau từng split/lớp, số chưa xem và support/seed bị ảnh hưởng. **Đây là dry-run**, chưa tạo cohort hoặc áp dụng loại ảnh. ID chưa review được giữ tạm, không tính là đã duyệt. Lý do loại/reviewer/ID/hash/packet/cohort và checksum sidecar được kiểm; từ chối quyết định nhầm cohort, sửa ảnh, thiếu lý do, ID lặp/lạ và ghi đè output. Không tự refill quota hoặc thay ID. Nếu sau này áp dụng loại, phải tạo cohort/fingerprint/protocol phiên bản mới và xem lại support/cache/calibration; không tiếp tục báo số cũ như cùng thí nghiệm.

Quét mới, khi cần (không cần chạy lại để mở gallery hiện có):

```bash
.venv/bin/python tools/review_image_quality.py --stage scan \
  --dataset data/sources/fakeddit_v3/balanced_ctx77_quality_v33 \
  --support-plan artifacts/fakeddit_v3/prepared/openai_clip_trial_v1/plan.json \
  --output artifacts/fakeddit_v3/image_review/<new_scan>
```

Module `src/fakeddit_v3/image_review.py`, entry point `tools/review_image_quality.py`, template `src/fakeddit_v3/web/image_review.html`. Stage `refresh` tạo render mới từ scan đã seal, giữ fingerprint/decision và không decode lại ảnh; v1 giữ scan gốc, v2 là giao diện đã kiểm browser. Không copy ảnh/weights/cache vào gallery, chỉ metadata và link ảnh local; gallery không fetch mạng. Nếu chuyển gallery sang máy khác cần giữ đường dẫn/cohort và render lại relative image links.

Kiểm: test viết trước module (RED vì chưa có module), hai test module mới cùng hai test cohort-quality liên quan đạt; coverage module mới85% ở lượt trước bổ sung guard source/ID. Chrome headless kiểm thành công export/import/proposal bằng ảnh giả, ghi chú/lý do trước quyết định, bảo toàn chuỗi `</script>` dưới dạng text, bộ lọc, ảnh thật10/10 mở được, không tạo quyết định thật, không lỗi console và không overflow ở375/768/1440. Báo cáo `artifacts/fakeddit_v3/result_audits/image_review_ui_v1/report.json`. Ruff/compile/diff-check đạt; không nhận đây là full accessibility/security audit. Cohort, kết quả và protocol cũ nguyên vẹn; chưa áp dụng loại ảnh nào.

Tự đánh giá theo agent-self-evaluation: accuracy4/5—hash/packet/dry-run vàbrowser đã kiểm, heuristic vẫn có false positive/negative; completeness4/5—có xem/gắn cờ/ghi quyết định/đề xuất, chưa apply thành cohort mới vì chưa có quyết định review thật; clarity4/5—tách cờ và quyết định, cần dùng xuấtJSON để lưu chắc; actionability4/5—gallery mở được và lệnh proposal cụ thể, thay đường dẫnDownloads theo máy; conciseness4/5—tái sử dụng web/module layout và không nhân bản ảnh, có thêm scan/render version để giữ provenance. Ưu tiên tiếp theo là review dựa trên nội dung/nguồn, không lọc theo kết quả dự đoán.


## Demo zero-shot hai task — zero_demo_fixed_v1

Dùng MetaCLIP2 native đóng băng và bank baseline đã có, fusion0.75ảnh/0.25title. Binary dùng hai grouped prompt anchors độc lập; sáu lớp dùng6anchors. Không học head/gate từnhãn; không gọi outputbinary làcollapse từsix. Lựa chọn baseline có lịch sử dev, khônglà kết quảtest độc lập. Bank taxonomy mới đãmãhóa nhưng điểm thấp hơn nên khôngđưa vào demo.

Chạy tại root, dùng checkpoint/tokenizer local và runtime lock khớp hiện có:

```bash
.venv/bin/python -m fakeddit_v3 serve --zero-config configs/fakeddit_v3/zero_demo_fixed_v1.json
```

Mở `http://127.0.0.1:8765`, chọn Real/Fake hoặc sáu lớp. Load checkpoint7.44GB local có thể mất thời gian và RAM; không tải mới hoặc gửi job. Đầu vào cần cả ảnh vàtitle. Điểm làsoftmax thô, chưacalibration, mặc địnhreview_required; không bảo đảmngữ nghĩa đa ngôn ngữ từ việc tokenization thànhcông.

CLI mộtcặp đầu vào (đườngdẫnảnhthật của bạn):

```bash
.venv/bin/python -m fakeddit_v3 predict --zero-config configs/fakeddit_v3/zero_demo_fixed_v1.json --task 2way --image /path/to/image.jpg --title "Your original title goes here" --language en --output results/smoke/<new_run>
```

Dùng `--task 6way` cho sáu lớp. `--explain` kiểm occlusion/xóa spans đãrà soát; class target/rival cốđịnh và mọi canthiệp chạy lại đủscorer. Khôngcoi influence là giảmạo đã xác thực. JSONlưu cótask/regime/methodversion/rawlogits/contributions/evidence/reasoncodes; `/replay` và CLIreplay không nạpencoder. Outputcũ6way vẫn đọcđược. Loaderkiểmhash prototype vàsealedtext-parity artifact,encodercontract vàruntime lock; khôngbỏguardtrain/serving cho bundlefew-shot.

**Parity vàgiớihạn:**12canary textcũ khớp encoder hiện tại,nhưng chưa chứng minh mọiảnhcachePillow13 khớp livePillow10.2. Livezero dùngruntime localghi trongmetadata; khôngcoi smoke live làreproduction benchmarkcache. Khôngáp calibrationfewshot lênzero.

Đãkiểm:214unit tests (213trongsandbox,HTTPtestriêngngoài sandbox),4testzero-demo mới nằmtrongtổngđó;browser2task/infer/replay/375–1440px đạt với encodergiả;native1cặp/2task+replay đạt, khôngtínhqualitymetric trênsmoke. Xem `results/smoke/zero_native_two_tasks_v1/` và `artifacts/fakeddit_v3/result_audits/zero_demo_browser_v1/`.
