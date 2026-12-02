# Bản đồ code v3

[Kiểm riêng few-shot384](NEW_DIRECTION_REVIEW.md#kiểm-riêng-few-shot-cùng384-support--few_extensions_v1): sáu family cùng support/seed,760model/metric replay; chưa vượt baseline ổn định. Rotation control76,85% không phải train-selected winner; default few-shot giữ nguyên.

[Contextual zero-shot upgrade](NEW_DIRECTION_REVIEW.md#sửa-prior-và-chọn-reference-đúng-điểm-nghẽn--contextual_zero_upgrade_v1): sửa pseudo-reference và prior StatA;2way63,97%,6way raw58,17%/conservative54,73%. `zero_context.py`, config `zero_context_candidate_v2.json`; confidence và bằng chứng chưa được chứng nhận.

[Hub correction và kiểm giải thích thật](NEW_DIRECTION_REVIEW.md#giảm-hubness-và-kiểm-tra-giải-thích-thật--zero_candidate_v3): v3 sáu lớp53,60% nhưng chưa vượt v2 chắc chắn; hai native pairs không có evidence ổn định. `refined_head.py` và `evidence.py`; HTML review trong results/explanations/refined_zero_v3/.

[Ứng viên zero-shot v2 và cầu nối few-shot](NEW_DIRECTION_REVIEW.md#tiếp-tục-zero-shot-trước-chuyển-cải-thiện-sang-few-shot--zero_candidate_v2): refined pseudo-density + proxy-memory; six52,92%, năm reference subsets52,96±.33%; few-shot gain nhỏ chưa promote. `zero_adapt.py`, `pseudo_memory.py`, config `zero_candidate_v2.json`.

[Kiểm toán trước sửa phương pháp](NEW_DIRECTION_REVIEW.md#kiểm-toán-trước-khi-sửa-phương-pháp--pipeline_integrity_v1):5.996 train/dev records, cache/support/tokenizer,2.971 metric replay; phát hiện image-family overlap, ảnh gần trống, runtime không tương thích và thiếu binary serving/evidence. Chưa sửa main hoặc cohort.

[Chẩn đoán điểm nghẽn](NEW_DIRECTION_REVIEW.md#chẩn-đoán-điểm-nghẽn-từ-lỗi-ghép-cặp-và-rà-ảnh-che-nhãn--bottleneck_v1): so lỗi trên cùng mẫu/backbone/head, grouped bootstrap và12 cặp đã rà che nhãn; không đổi nhãn hoặc promote. Runner `tools/diagnose_bottleneck.py` chỉ đọc prediction artifacts.

[CLIP cho news/meme/sarcasm và kế hoạch chuyển thể](FAKEDDIT_RESEARCH.md#clip-cho-tin-tức-meme-và-quan-hệ-không-tường-minh--rà-ngày-02122026): đối chiếu code tác giả và supervision; adapter/cosine đã thử và chưa vượt baseline, không thay main.

[Đối chiếu báo cáo MetaCLIP và hợp đồng encoder](NEW_DIRECTION_REVIEW.md#đọc-báo-cáo-metaclip-và-đối-chiếu-hợp-đồng-encoder--metaclip_paper_contract_v1) ghi kiểm tokenizer/EOS, giới hạn zero-shot additive và tín hiệu matching; không có lỗi loader mới được xác nhận.

[Kiểm chứng hướng mới](NEW_DIRECTION_REVIEW.md): các hướng đã chạy và bị bác bỏ, full-frame toàn dev, cùng đối chứng VLM riêng; không dùng cải thiện pilot thay kết quả toàn cohort.

[Hai task độc lập2-way/6-way](TWO_TASKS.md) là yêu cầu mới nhất;2-way không bị thay bằng binary suy từ6-way. Runner `tools/run_two_tasks.py` có prepare-only và thực nghiệm head train/dev từ cache.

[Ứng viên few-shot chính](SEMANTIC_COVARIANCE_METHOD.md): prior từ prompt + shared covariance,76,19% dev; head/calibration/bundle local đã replay và smoke. [Đối chứng graph có thích nghi không nhãn](NEW_DIRECTION_REVIEW.md) đạt47,85% sáu lớp, chưa chọn vào main hoặc xác nhận hiểu quan hệ; test chưa mở.

[Solution quan hệ ảnh–tiêu đề](RELATION_SOLUTION.md) ghi mục tiêu hiện tại, audit tương tác và pilot global/local; không đồng nhất tương tác thống kê với hiểu ngữ nghĩa.

Đọc `AGENTS.md` → `README.md` → [đặc tả](FAKEDDIT_V3_SPEC.md). [IMPLEMENTATION.md](IMPLEMENTATION.md) chứa lệnh và bằng chứng kiểm tra; [MIGRATION.md](MIGRATION.md) chứa đường dẫn khôi phục v2.

[Hướng solution tiếp theo](SOLUTION_DIRECTION.md) là đề xuất nghiên cứu sau các lượt dev, phân biệt rõ phần đã kiểm chứng và chưa chạy; không thay đặc tả hoặc tự khóa phương pháp.

Dùng [src layout của PyPA](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/). Mỗi chức năng hiện đủ nhỏ để ở một module, chưa cần tạo nhiều tầng thư mục.

| Module trong `src/fakeddit_v3/` | Trách nhiệm |
|---|---|
| `common.py` | Hash/identity, đường dẫn, output độc quyền, checksum |
| `dataset.py` | Streaming TSV, chuẩn hóa/đếm từ, ảnh, SQLite dedup, đọc riêng train/dev |
| `image_review.py`, `web/image_review.html` | QuétRGB và gallerylocal, export/import quyết định, exclusion proposal dry-run có guardhash/cohort; không xóa hoặc đổi dữ liệu. [Hướng dẫn](IMPLEMENTATION.md#xem-và-lập-danh-sách-lọc-ảnh--cập-nhật0212) |
| `acquisition.py` | Tải danh sách ảnh integration cố định từ URL nguồn, giới hạn tài nguyên, log lỗi và provenance |
| `bulk_download.py` | Streaming chỉ mục min5 cả ba split, tải resume/khóa/fingerprint, kiểm hash và báo lỗi; không inference |
| `balanced.py` | Chọn quota hữu hạn, reuse ảnh xác minh, thay toàn sample có log, quarantine trùng pixel và tạo cohort/sidecar; revision sau kiểm context |
| `trial.py` | Dedup/quota tập kiểm tra nhỏ; encode thật, fit train-only và dự đoán dev, tách khỏi pilot nghiên cứu |
| `encoding.py` | MetaCLIP2 local-only, runtime lock, context guard và cache label-free |
| `siglip.py` | Encoder/asset pin SigLIP2 cho đối chứng riêng; không thay MetaCLIP2. Xem [pilot](SIGLIP2_TRIAL.md) |
| `openai_clip.py` | OpenAI CLIP ViT-L/14 QuickGELU224 + BPE77 cho đối chứng cùng cohort/support; không thay main MetaCLIP. Runner `tools/try_openai_clip.py` |
| `cross_encoder.py` | Căn chỉnh hai không gian bằng cùng ảnh train không nhãn; có control ngẫu nhiên, API căn chỉnh không nhận nhãn |
| `graph_reference.py` | Graph train-only từ feature đóng băng, dự đoán từng query độc lập; tham khảo ZLaP, chưa tích hợp demo/calibration |
| `pair_structure.py` | Feature interaction và scorer zero-shot `projected_pair_scores`; runner `tools/try_projected_relation.py` đã kiểm cả hai task, có interaction nhưng chưa hơn additive. [Kết quả](NEW_DIRECTION_REVIEW.md#zero-shot-có-tương-tác-theo-lớp--projected_relation_v1) |
| `pair_auxiliary.py` | Residual + source-pair BCE và zero descriptor interaction; runner `tools/try_pair_auxiliary.py`, đủ hai task, đã kiểm dev nhưng chưa hơn baseline. Xem [kết quả](NEW_DIRECTION_REVIEW.md) |
| `adapter_cosine.py` | Adapter rank8/cosine và đối chứng ngang capacity;80 head đủ hai task/năm seed, chưa vượt baseline. Runner `tools/try_adapter_cosine.py`; [kết quả](NEW_DIRECTION_REVIEW.md#chuyển-thể-feature-adapter-và-cosine-head--adapter_cosine_v1) |
| `learned_relation.py` | Residual rank8 support-only, OOF/additive/shuffle controls; chưa vượt baseline |
| `legacy_fusion.py` | StatA CPU/parity, prompt blending, batch grouping, correction và thống kê seed; [kết quả ghép code cũ](NEW_DIRECTION_REVIEW.md) chưa đạt screen để thay main |
| `token_features.py`, `token_heads.py` | Cache global/local cùng frozen forward, nhóm patch/token và đối chứng head; [RCA Pillow và kết quả âm](NEW_DIRECTION_REVIEW.md) |
| `models.py` | Bảy phương án, fit support-only, lưu/replay weights không pickle |
| `adaptation.py` | Đối chứng center/standardize từ support, head tuyến tính/MLP, gộp affine và xuất ba nhánh tương đương |
| `head_trials.py` | Hierarchy, kernel/margin và cross-fitted class anchors; nghiên cứu support-only. Xem [đối chiếu](HEAD_RESEARCH_REVIEW.md) |
| `block_heads.py` | Scaling support-only, prompt-weight prior, shared covariance, fold/export một head ba nhánh; [ứng viên76,19%](SEMANTIC_COVARIANCE_METHOD.md) |
| `ambiguity.py` | Đo margin/entropy/top-2 và đối chứng chuyên hai lớp bằng OOF support; bộ sửa chưa chọn vào inference |
| `binary.py` | Task2-way trực tiếp: nhãn/support riêng, grouped zero prototypes, fit/predict head hai logit; không route6-way |
| `relations.py` | Four-pair interaction, shared score control, reviewed Unicode spans, region–phrase affinity/pooling; không nhận nhãn đánh giá |
| `memory.py` | Kernel memory từ support train, residual few-shot và control chỉ ảnh; chưa được chọn vào phương án chính |
| `evaluation.py` | Support, phân vai validate, grid, metrics, CSV, chọn phương án và metric replay |
| `zeroshot.py` | Bank/prototype cache, scorer không học, đối chứng và đánh giá dev |
| `study.py` | Điều phối zero-shot → few-shot, xuất results theo cấu trúc đã chốt |
| `workflow.py` | Join cohort/nhãn/cache theo ID, không đọc test |
| `calibration.py` | T, NLL/Brier/ECE/SVG, threshold và risk–coverage |
| `evidence.py` | Đóng góp nhánh, reviewed spans, occlusion và random control |
| `output.py` | Schema, trạng thái độc lập, template, báo cáo dịch theo group |
| `protocol.py` | Prepare-only, seal/verify; không có executor test |
| `demo.py`, `web/` | Service loopback, form và replay |
| `cli.py`, `__main__.py` | Entry point mỏng |
| `smoke.py` | Kiểm hệ thống từ đầu đến cuối bằng dữ liệu giả |
| `schemas/`, `templates/` | Hợp đồng dữ liệu và câu chữ tách riêng |

`pyproject.toml` quản lý dependency/entry point duy nhất. Config ở `configs/fakeddit_v3/`, test ở `tests/`. Kết quả mới theo quy ước đã chốt trong [IMPLEMENTATION.md](IMPLEMENTATION.md): `results/zero_shot/<method>/dev_n1500/<run_id>/`, `results/few_shot/<method>/dev_n1500_shot64/<run_id>/`, kiểm tích hợp ở `results/smoke/<run_id>/`. Cache dùng chung và hồ sơ chuẩn bị/upload vẫn ở `artifacts/fakeddit_v3/`. Runner `study` tự xuất cây results; artifact cũ không di chuyển. Xem [lệnh Kaggle](KAGGLE_RUN.md). Không nhân bản nghiệp vụ sang scripts/notebook. Encoder không nhận labels; predict không nhận ground truth; dev chỉ chọn model, không học head/gate.

Graph AST v3 local ở `graphify-out/`, tạo bằng `graphify extract src --code-only --no-cluster --out . --max-workers 1`. Chỉ đọc source, không semantic extraction hoặc gửi code sang dịch vụ ngoài. Graph v2 trong archive không dùng thay graph mới. Cập nhật graph khi source đổi, đọc source thật trước sửa caller.

Rà chất lượng ảnh và đối chứng loại mẫu: [kết quả image_quality_sensitivity_v1](NEW_DIRECTION_REVIEW.md#rà-ảnh-mở-rộng-và-thử-loại-mẫu--image_quality_sensitivity_v1); tool `tools/try_quality_sensitivity.py`, không đổi cohort/test.

[QA từ đầu đến cuối v2](NEW_DIRECTION_REVIEW.md#qa-từ-đầu-đến-cuối--qa_end_to_end_v2-0212): kiểm dữ liệu/cache/metric,204unique tests qua nhiều lượt;binaryserving vàruntime cònthiếu,khôngreadytoàn bộ.

[Kiểm luồng giải thích ảnh–tiêu đề](NEW_DIRECTION_REVIEW.md#kiểm-luồng-giải-thích-ảnhtiêu-đề--evidence_integrity_v1): guard span Unicode, distinct occlusion controls, EXIF display parity, gate trace và evidence replay;536can thiệp lưu sẵn. `tests/test_evidence_integrity.py`, `tools/audit_evidence_integrity.py`. Chưa chứng nhận evidence cho mọi classifier hiện tại.
