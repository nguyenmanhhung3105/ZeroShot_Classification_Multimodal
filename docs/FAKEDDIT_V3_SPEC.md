# Đặc tả triển khai Fakeddit v3

## Phạm vi đã chốt theo tên đề tài — 02/12/2026

Tên đề tài: **Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision–Language Models**.

- **Phần chính:** MetaCLIP2 Worldwide đóng băng, nhận ảnh và tiêu đề gốc; prompt mô tả nhãn được mã hóa bằng đúng text encoder/tokenizer. Scorer zero-shot không fit classifier/gate bằng nhãn Fakeddit. Có hai task độc lập2-way và6-way; collapse từ6-way là tham chiếu riêng.
- **Phần bổ sung:** head học bằng support là few-shot; báo cáo riêng ngân sách support và nhãn train dùng để chọn cấu hình/calibration. Các mức64/128/200 mẫu mỗi lớp nguồn không phải cùng ngân sách; không dùng điểm few-shot để thay đóng góp zero-shot.
- **Lựa chọn có nhãn:** chọn bank, prompt hoặc trọng số bằng nhãn train là readout được điều chỉnh bằng supervision, phải báo cáo riêng khỏi kết quả zero-shot không chọn bằng nhãn. Tên thư mục lịch sử `results/zero_shot/readout_audit/` không quyết định chế độ học; đọc `plan.json` và `train_selection.json`. Các thử nghiệm chọn nhiều lần trên dev vẫn là exploratory.
- **Thích nghi không nhãn:** graph/StatA sử dụng train hoặc batch query không nhãn phải ghi rõ adaptation/transductive và nguồn thông tin, không gộp với baseline không thích nghi.
- **Giới hạn thực tế:** zero-shot chính hiện là fusion điểm ảnh–tiêu đề độc lập. Phù hợp phân loại đa phương thức, nhưng chưa có bằng chứng giải pháp hiểu quan hệ ngữ nghĩa như người. Quan hệ/gate học trong few-shot không được mô tả là thành phần đã thành công của zero-shot.
- **Demo cập nhật:** đã có luồng zero-shot hai task qua `--zero-config configs/fakeddit_v3/zero_demo_fixed_v1.json`, không nạp head học bằng nhãn. Bundle `--bundle` lịch sử vẫn là few-shot sáu lớp. Giao diện phân biệt regime, task, softmax thô và bằng chứng; xem lệnh chạy bên dưới/IMPLEMENTATION.md.

MetaCLIP2 thuộc nhóm VLM tiền huấn luyện nên phù hợp tên đề tài. Không cần đổi sang GPT-4V để phù hợp tên, và các phép reasoning/retrieval của LEMMA không được xem là thao tác sẵn có của CLIP.

**Kiểm chứng mới:** sau khi chốt phạm vi, đã chạy lại `taxonomy_transfer_v1` thành công:12 canary native khớp (maxerror4.17e-7),36prompt mới. Bank taxonomy giảm Macro-F1 nên không thay baseline. Native smoke một cặp đầu vào cho2task và browser synthetic/replay đã đạt; không dùng smoke làm metric chất lượng. Lượt hủy trước đó không tạo kết quả hoàn tất; artifact cùng tên hiện là lượt chạy lại thành công. [Kiểm toán và số liệu](NEW_DIRECTION_REVIEW.md).


**Bổ sung thử nghiệm theo yêu cầu mới01/12:** được chuyển thể StatA, DCLIP, WaffleCLIP và Waffle semantic từ code cũ để kiểm trên ứng viên mới tốt nhất hiện tại. Giữ hai task, backbone/cohort/support/dev roles mới; không nhập metric hoặc cohort cũ làm bằng chứng. Đây là mở rộng nghiên cứu có kiểm soát so với giới hạn StatA ban đầu, không bắt buộc ghép mọi thành phần vào main. StatA truy cập batch query không nhãn phải ghi rõ chế độ TTA/transductive và lưu grouping; không dùng nhãn query để thích nghi hoặc giải thích việc điều chỉnh thống kê thành bằng chứng ngữ nghĩa. [Cấu hình, kết quả và giới hạn](NEW_DIRECTION_REVIEW.md) ghi quyết định giữ/bỏ sau replay. Chưa mở test hoặc đưa những biến thể chưa đạt screen vào demo.

## Phạm vi mới nhất: hai task độc lập

Theo yêu cầu người dùng01/12, dự án có **task2-way Real/Fake và task6-way**, mỗi task có zero-shot rồi few-shot, metric/support/config/artifact riêng. Đây là thay đổi rõ ràng so với ràng buộc ban đầu chỉ phân loại trực tiếp sáu lớp. Phần `Real/Fake chỉ suy từ sáu lớp` bên dưới chỉ còn áp dụng cho output nhóm của task6-way, không giới hạn task2-way độc lập. Không biến hai task thành cascade hoặc bắt2-way route6-way.

Task2-way học head trực tiếp bằng nhãn binary của support train; mã nội bộ0=Real (six-way True),1=Fake (năm lớp còn lại), không giả định trùng mã số cột2_way_label nguồn. Task6-way giữ sáu nhãn chính thức. Binary suy từ argmax6-way là đối chứng riêng, không thay thí nghiệm2-way. Không gộp điểm sáu lớp thành hai lớp rồi gọi đó là head binary được học độc lập.

Khóa cùng cohort/cache/dev roles/seeds. Ở64-shot/lớp,2-way dùng128 support,6-way384; không so chúng như cùng ngân sách. Với2-way,64 Fake phân gần đều năm subtype nguồn, phần dư xoay theo seed; không thêm nhãn subtype vào loss binary. Trong mỗi task, mọi phương pháp dùng cùng support/seed và ngân sách chọn C. Có thêm control2-way cùng384 ID của6-way, công bố rõ64Real/320Fake; không gọi control này64-shot/lớp binary.

Config `configs/fakeddit_v3/two_tasks_v1.json`, runner `tools/run_two_tasks.py` mặc định prepare-only; `--execute` chỉ fit head từ feature train/dev hiện có, test vẫn đóng. [Quy tắc và kết quả hai task](TWO_TASKS.md) ghi đủ zero/few-shot, hỗ trợ nhãn và phần calibration/demo binary chưa hoàn tất. Output demo hiện tại là6-way; không quảng cáo đã phục vụ2-way trước khi tích hợp đúng hợp đồng.

**Candidate few-shot mới nhất:** [prior từ prompt + shared covariance](SEMANTIC_COVARIANCE_METHOD.md), **76,19 ± 0,78% Macro-F1 dev**, cùng64/lớp/năm seed; tăng từ75,18% của [regularization theo nhóm](BLOCK_REGULARIZED_METHOD.md). Hai estimator fit cùng support rồi fold thành một head ba nhánh. Đã có bundle/calibration mới và smoke inference thật; chưa đổi launch/protocol test cũ. Zero-shot vẫn45,23%, semantic evidence chưa xác nhận; dev chọn nhiều lần không thay test độc lập.

**Thử nghiệm hai tầng được cho phép01/12:** người dùng yêu cầu kiểm tra hierarchy cùng các hướng cải thiện khác. Chỉ áp dụng protocol nghiên cứu riêng, vẫn xuất sáu lớp và Real/Fake suy từ nhãn cuối. [Kết quả và giới hạn](HEAD_RESEARCH_REVIEW.md) ghi rõ nhãn train, ngân sách, error propagation và các cấu hình không được promote; không sửa protocol direct six-way đang giữ làm mốc.

**Đối chứng được người dùng bổ sung 01/12:** cho phép thử riêng SigLIP2 đóng băng để kiểm tra giới hạn backbone; không ensemble hoặc đổi backbone chính tự động. [Pilot120 và giới hạn few-shot](SIGLIP2_TRIAL.md): chưa thấy cải thiện với bank/scorer cố định; một support vượt context mới, không được cắt/thay âm thầm. Các khóa MetaCLIP2 trong protocol chính vẫn giữ nguyên.

**Làm rõ mục tiêu 01/12/2026:** solution phải khai thác tương tác của cặp ảnh–tiêu đề để hỗ trợ sáu lớp. Zero-shot VT 45,23% hiện chỉ là baseline cộng điểm độc lập. Few-shot VTR 74,13% có tương tác thống kê qua kiểm tra hoán vị, nhưng chưa được xác nhận hiểu quan hệ ngữ nghĩa. [Đặc tả quan hệ và kiểm chứng mới nhất](RELATION_SOLUTION.md) phân biệt rõ phần đã chạy, pilot chưa cải thiện và điều kiện tiếp tục; không thay cohort, nhãn hoặc protocol đã lưu. Grounding vùng–cụm và đánh giá quan hệ có annotation vẫn là phần chưa hoàn tất.

**Cập nhật scoring v3 (30/11):** ứng viên zero-shot mới dùng prototype trung bình được chuẩn hóa và fusion ảnh–tiêu đề cố định; nhánh quan hệ text–text và routing entropy v2 chỉ giữ để replay/đối chứng, không còn là ứng viên chính. Learned relation/gate chỉ áp dụng few-shot. Kết quả dev và giới hạn Real/Fake ở [biên bản v3](../artifacts/fakeddit_v3/result_audits/20261130_prototype_v3_quality/REVIEW.md). Không phải test độc lập.

**Revision 30/11/2026:** [chẩn đoán v2](ZEROSHOT_DIAGNOSIS.md) cập nhật prompt đúng phạm vi subreddit: Imposter là bot-generated, Satire gồm bìa album hư cấu, False Connection gồm pareidolia/góc nhìn, Misleading gồm propaganda/clickbait. Các ghi chú chưa thực thi bên dưới là lịch sử thiết kế; trạng thái mới nhất ở báo cáo này.

**Bổ sung phạm vi mới nhất:** người dùng đã làm rõ cần zero-shot trước rồi few-shot, không chọn một trong hai. Mục 12 ghi thay đổi này; các mục mô tả head/gate được học áp dụng giai đoạn few-shot. Runner zero-shot ứng viên v1 đã triển khai và kiểm tích hợp nhỏ; xem [lệnh chạy](KAGGLE_RUN.md). Các ghi chú chưa triển khai ở mục 12–14 là mốc thiết kế trước đó. Không tiếp tục tải toàn bộ nguồn.

Đặc tả v3, cập nhật ngày 29/11/2026. Mục 12–14 bổ sung trọng tâm zero-shot và cohort 500/lớp/split; code hiện có chủ yếu phục vụ few-shot, đã qua kiểm tích hợp nhỏ với dữ liệu/model thật. Chưa có kết quả đánh giá hiệu quả phương pháp v3. Các ghi chú quyền/thực thi ở bản đặc tả ban đầu bên dưới được đọc cùng [trạng thái hiện tại](REAL_DATA_STATUS.md). Tài liệu là nguồn triển khai chính; bộ cũ nằm trong archive local, xem [chuyển đổi](MIGRATION.md). Không dùng phương pháp, support, protocol hoặc kết quả cũ làm cơ sở khoa học/artifact v3.

## 1. Phạm vi và nhãn

Bắt buộc có cả ảnh và tiêu đề. Phân loại trực tiếp sáu lớp bằng một backbone MetaCLIP2 Worldwide đóng băng; chỉ học head và gate. Demo nhận tiêu đề gốc đa ngôn ngữ, không bắt buộc dịch. Không thêm StatA, cascade, OCR, mô hình sinh giải thích, backbone khác hoặc Tip-Adapter vào phạm vi chính.

Mapping khóa theo [phản hồi của Sharon Levy, collaborator của Fakeddit, issue #14](https://github.com/entitize/Fakeddit/issues/14), không theo mapping ở các bản phát hành lại:

| ID `6_way_label` | Tên nguồn | Tên hiển thị | Nhóm suy ra |
|---|---|---|---|
| 0 | true | True | Real |
| 1 | satire | Satire/Parody | Fake |
| 2 | false connection | False Connection | Fake |
| 3 | imposter content | Imposter Content | Fake |
| 4 | manipulated content | Manipulated Content | Fake |
| 5 | misleading content | Misleading Content | Fake |

Nhóm nhị phân lấy từ argmax sáu lớp: ID 0 → Real, còn lại → Fake. Nếu xuất điểm nhị phân, Real = p[0], Fake = tổng p[1:6]; tên nhóm vẫn suy từ nhãn sáu lớp, có thể khác argmax điểm nhị phân. Không học classifier nhị phân hay định tuyến hai tầng. Không dùng `2_way_label`, subreddit, URL, tên file, tác giả hoặc ID làm feature. Có thể kiểm tra `2_way_label` như audit nguồn khi được phép, không đổi nhãn sáu lớp dựa trên nó.

Nhãn Fakeddit có nguồn gốc distant supervision, không phải xác minh sự thật độc lập cho từng mẫu ([bài báo gốc](https://aclanthology.org/2020.lrec-1.755/)). Không diễn giải kết quả là chứng nhận sự kiện. Cosine thấp không tự đồng nghĩa Fake; cảm xúc không tự đồng nghĩa tiêu đề không liên quan.

## 2. Cohort mới và builder

Dataset ID mới: `fakeddit_min5words_v3`. Không dùng cohort `min5` cũ vì điều kiện cũ có thể là ký tự, không phải từ. Không kế thừa quota 3.000 hoặc tập ID cũ.

Giữ nguyên nguồn chính thức: train → `multimodal_train.tsv`, dev → `multimodal_validate.tsv`, test → `multimodal_test_public.tsv`. Không gộp rồi chia lại. Dùng `clean_title`, không tự fallback sang `title`; nguồn hướng dẫn dùng trường này trong [README Fakeddit](https://github.com/entitize/Fakeddit#usage). Thiếu trường là lỗi schema; ô trống là loại mẫu có lý do.

Thứ tự chuẩn hóa: giải mã HTML entity một lần → thay thẻ HTML bằng khoảng trắng bằng parser → Unicode NFC → gộp whitespace và trim. Giữ nguyên hoa/thường và nội dung, không dịch, bỏ stopword, loại cảm xúc hay lọc cosine. Lưu bản gốc cùng bản chuẩn hóa và hash; span giải thích tham chiếu chuỗi gốc; xóa trên chuỗi gốc trước chuẩn hóa, không dùng offset chuỗi chuẩn hóa để đánh dấu chuỗi gốc.

Quy tắc từ tiếng Anh `english_words_v2` giữ regex gốc `[A-Za-z]+(?:['’][A-Za-z]+)*`: apostrophe nội bộ giữ contraction/possessive thành một từ, dấu nối và dash tách từ. `don't` = 1; `state-of-the-art` = 4; `...` = 0; token chỉ số = 0; `covid19` = 1. Bổ sung: mỗi chuỗi ≥3 chữ cái ASCII đơn cách nhau chỉ bằng whitespace được đếm thành **một đơn vị**, không tự suy đoán ranh giới từ. Ví dụ `e x t r a a t h i c c` = 1 đơn vị; `U S A` = 1; `I am a real person` = 5. Quy tắc bảo thủ cũng gộp chữ viết tắt/initials viết giãn, không phải kiểm tra từ điển hoặc chứng minh nội dung có nghĩa. Không sửa chuỗi đưa vào encoder. `english_words_v1` vẫn có để replay cohort cũ; cấu hình intake mới khai báo v2 và tạo artifact mới. Điều kiện **≥5**, không phải >5, chỉ áp dụng cohort nguồn tiếng Anh; không áp đặt lên demo đa ngôn ngữ/bản dịch. Manifest lưu regex, phiên bản và audit lưu offset các chuỗi bị gộp. Xem [revision chất lượng](COHORT_QUALITY.md).

Ảnh phải tồn tại cục bộ, decode/load hoàn chỉnh được, kích thước dương, chuyển RGB bằng quy tắc cố định; ghi kích thước gốc và EXIF orientation. Không tự tải ảnh hay thay ảnh lỗi. Kiểm tra ID và nhãn nguyên thuộc 0..5. Lưu cả hash bytes và hash pixel RGB đã định hướng; không xem perceptual similarity là trùng chính xác.

Dedup theo connected components của ID, hash pixel ảnh hoặc hash tiêu đề chuẩn hóa casefold. Đây là lọc bảo thủ, phải báo cáo ảnh hưởng. Trong một split, giữ dòng nguồn nhỏ nhất nếu nhãn nhất quán; nếu nhãn xung đột, loại cả nhóm. Nhóm xuất hiện ở nhiều split chính thức: cách ly toàn nhóm, không chuyển split và không ưu tiên train theo kết quả. Bản dịch gắn `source_group_id` gốc. Không âm thầm bù mẫu lỗi hoặc giảm quota support. Audit gần trùng bằng perceptual hash là phân tích bổ sung riêng, không tự đổi cohort v3.

Builder streaming, không nạp toàn bộ TSV/ảnh vào RAM; index dedup có thể dùng SQLite tạm. Cấu hình khai báo đường dẫn từng split, image root, output root, phiên bản, field, chuẩn hóa, word rule và dedup. Output phải chưa tồn tại, tạo staging độc quyền, kiểm tra xong mới publish; từ chối overwrite và không tự resume với config khác. Dataset/manifest/protocol cũ bất biến.

Sản phẩm: `manifest.json`, `samples.jsonl`, `labels.jsonl`, `rejections.jsonl`, `audit.json`, schema JSON từng loại, checksum từng file. Mỗi dòng giữ ID, source file/hash/row/split, group, raw/normalized title và hash, image path tương đối/hash/dimensions, word count, trạng thái/reason. Labels là sidecar riêng; rejection giữ các trường có thể tính được và reason codes, không nuốt lỗi hệ thống thành mẫu bị loại. Audit gồm số nguồn/giữ/loại, lý do và phân bố sáu lớp theo split trước/sau; đối soát tổng số dòng. Lỗi đọc file nguồn, thiếu schema hoặc quota làm run thất bại rõ ràng.

Hiện chưa được phép chạy builder thật. Bước 2 chỉ dùng TSV/ảnh tổng hợp trong thư mục tạm. Việc kiểm tra trùng với test thật thuộc lần chuẩn bị dữ liệu được cấp quyền riêng, không được dùng để chọn mô hình và không chạy trong bước đặc tả.

## 3. Backbone và feature cache

Khóa model MetaCLIP2 Worldwide ViT-H/14 QuickGELU, ảnh 224px; pretrained tag `metaclip2_worldwide`, checkpoint nguồn `metaclip2_h14_quickgelu_224px_worldwide.pt`, tokenizer `facebook/xlm-v-base`. [Repo chính thức](https://github.com/facebookresearch/MetaCLIP#pre-trained-models) công bố cặp này. Tên model trong mini_clip hiện là `ViT-H-14-quickgelu-worldwide@WorldWideCLIP`; adapter open_clip hiện có dùng alias `ViT-H-14-worldwide-quickgelu`. Không đổi thư viện/alias rồi coi tương đương mà chưa đối chiếu cấu hình.

Chưa tải weights hoặc tokenizer. Trước lần encode thật, phải tạo runtime lock gồm revision thư viện/model config/tokenizer, SHA256 checkpoint và file tokenizer, context length từ model, preprocessing resize/crop/interpolation/normalization/EXIF, dtype và dependency versions. Thiếu hash/revision làm execute bị chặn; draft không được giả hash đã xác minh. Không thay model bằng một phiên bản tên gần giống.

`eval()`, mọi parameter `requires_grad=False`, no-grad/inference mode. Encode tiêu đề trực tiếp, kiểm token length có special tokens trước padding/truncation; vượt context trả `TEXT_CONTEXT_EXCEEDED`, không cắt ngầm. Vector v và t cùng chiều d, finite, unit norm; vector zero/NaN là lỗi, không tự bù. Labels không xuất hiện trong chữ ký encoder hoặc fingerprint nội dung feature.

Cache bất biến gồm ordered IDs, v/t, metadata và checksum. Fingerprint SHA256 canonical JSON gồm cohort content manifest (tách nhãn), thứ tự ID, normalized text/hash, image/hash, checkpoint, tokenizer và preprocessing/runtime lock. Cache mismatch phải từ chối, không tự dùng cache tên gần giống. Classifier join labels theo ID và xác minh thứ tự; không truyền labels vào encoder. Nhiều classifier dùng lại một cache. Metadata cache không được tính hoặc đưa nhãn vào vector.

## 4. Kiến trúc và ngân sách học

Với v,t đã chuẩn hóa: `r = concat(abs(v-t), v*t, dot(v,t))`, chiều `2d+1`. Không chuyển cosine thành nhãn quan hệ thật/giả.

Ba head tuyến tính affine tạo sáu logit: `z_image(v)`, `z_title(t)`, `z_relation(r)`. Gate `Linear(2d+1,32) → ReLU → Dropout(0.1) → Linear(32,3) → softmax` cho alpha theo mẫu. `z = sum_k alpha_k*z_k`; argmax z chọn nhãn. Alpha là hệ số kết hợp, không phải xác suất modality đúng hay ambiguity đã hiệu chuẩn.

Pilot đề xuất 64 ID mỗi lớp × 6 = 384 support/seed nếu train sau audit đáp ứng. Seeds mới `[11,23,37,53,71]`; không đọc support cũ. Chọn không hoàn lại trong mỗi lớp bằng thứ tự SHA256 của `(version,seed,label,group_id,id)`. Các seed có thể trùng support với nhau; trong từng seed không trùng group. Nếu thiếu lớp/quota, dừng và xuất báo cáo thiếu; không thay quota tự động.

Fit tất cả head/gate chỉ bằng support train, cross-entropy không class weight vì support cân bằng. AdamW, batch 64, 200 epoch, không early-stop theo dữ liệu ngoài support. Grid mới đúng 6 cấu hình mỗi phương án: learning rate `{0.001,0.003}` × weight decay `{0.0001,0.001,0.01}`; cùng 5 seed, tối đa 30 fit/phương án. Dropout đầu vào head = 0.1, inference tắt dropout. Không fit PCA, standardization hoặc thống kê thích nghi trên query/dev/test. Hparam chọn theo mean Macro-F1 trên dev_model; tie → ít parameter, rồi weight decay lớn hơn, learning rate nhỏ hơn. Không refit bằng dev hoặc calibration sau chọn.

Đối chứng bắt buộc dùng cùng ID/cohort/features/seed và grid:

| ID | Input / fusion | Câu hỏi |
|---|---|---|
| image | affine(v) | Tín hiệu ảnh riêng |
| title | affine(t) | Tín hiệu tiêu đề riêng |
| concat_vt | affine([v,t]) | Fusion đơn giản |
| concat_vtr | affine([v,t,r]) | Giá trị thêm của r |
| fixed | Cùng ba head, alpha=(1/3,1/3,1/3) | Ba nhánh không gate |
| gated | Cùng ba head, gate(r) | Kết hợp theo mẫu |

So gated với fixed chưa loại hoàn toàn ảnh hưởng số parameter gate. Thêm đúng một capacity control `fixed_capacity`: alpha cố định, head quan hệ dùng một hidden layer có width nguyên nhỏ nhất làm tổng parameter ≥ gated. Công bố số parameter và chênh lệch; cùng grid/budget. Nếu chưa có control này, không kết luận lợi ích riêng của cơ chế gate. Không mở thêm họ backbone/head hoặc tìm hparam ngoài grid sau khi xem kết quả; thay đổi cần spec version mới.

Lưu weights/bias, alpha theo mẫu (nếu có), logits có ordered IDs, support IDs, seed/config, số parameter, hash code/dependency/runtime/cohort/cache và thời gian. Replay không cần fit/encode lại, kiểm checksum trước chạy. Đổi nhãn đánh giá chỉ đổi metric, không đổi logits/alpha.

## 5. Split, selection, calibration và test

Train chỉ cấp support. Official validate được chia một lần theo group, stratify nhãn, seed phân hoạch 20261129, ghi ID cố định: `dev_model` 50%, `cal_fit` 20%, `cal_eval` 15%, `dev_review` 15%. Phân bổ theo largest remainder từng lớp, tie theo thứ tự vai trò trên; group nguyên vẹn. Mỗi vai trò phải có đủ sáu lớp; nếu không, dừng thay vì đổi tỷ lệ. Không gọi tất cả các phần là dev một cách mơ hồ.

`dev_model` chọn model/hparam và quy tắc bằng chứng; `cal_fit` chỉ fit T cho classifier đã chọn; `cal_eval` đánh giá calibration held-out so với fit T; `dev_review` chọn threshold review. Không dùng bất kỳ phần nào để fit head/gate. Bản dịch đi cùng group/split/role; không coi là mẫu độc lập và không tăng số nhãn support bằng bản dịch.

Test public giữ riêng, khóa không mở trong selection. Không mở test ở bước 1–8. Trước thực thi test sau này phải có authorization và sealed lock gồm cohort/support/seeds/preprocessing/classifier/calibration/threshold/code/artifact checksums. Không dùng lock cũ. Một split dữ liệu đã chuẩn bị không tự cấp phép chạy test.

Metric chính Macro-F1, trung bình F1 của đủ 6 lớp, zero division=0. Bổ sung Accuracy, Balanced Accuracy (mean recall sáu lớp), recall từng lớp, confusion matrix 6×6 thứ tự ID, support count. Mean và sample std (`ddof=1`) qua đủ 5 seed; không chọn seed tốt nhất, không gộp hàng từ nhiều seed thành mẫu độc lập. So sánh paired trên cùng ID và seed, báo cáo delta từng seed. Phân tích riêng False Connection (2), Satire (1), Manipulated (4). Số liệu tổng hợp chỉ xuất khi đủ run hợp lệ, nếu thiếu phải đánh dấu incomplete.

Ghi riêng encode/cache, head training, head inference (cùng batch/device), explanation latency, artifact bytes không gồm weights backbone chung; đồng thời công bố chi phí backbone/cache dùng chung. Tách cold/warm inference, đồng bộ GPU khi đo. DCLIP/WaffleCLIP ở bảng tham chiếu ghi rõ zero-shot chỉ ảnh và descriptor provenance; nếu không chạy mới cùng cohort thì chỉ dẫn nguồn, không đưa metric cũ vào bảng v3.

## 6. Giả thuyết và quyết định giữ/bỏ

Mọi ngưỡng sau là tiêu chí thiết kế đề xuất, không phải kết quả đã đo. Khóa trước chạy pilot, thay đổi phải tăng version và công khai.

| Giả thuyết | Đối chứng / tiêu chí |
|---|---|
| H1: r hữu ích | concat_vtr vs concat_vt, delta paired trên dev_model; báo cáo cả âm |
| H2: gate hữu ích | gated vs baseline đơn giản tốt nhất, fixed và fixed_capacity; quy tắc bên dưới |
| H3: bằng chứng bám classifier | Score giảm do span/vùng được chọn lớn hơn random cùng kích thước trên tập dev đánh giá bằng chứng tách khỏi phần chọn quy tắc |
| H4: temperature scaling hữu ích | T fit cal_fit; NLL/Brier/ECE đánh giá cal_eval so với T=1 |
| H5: chuyển giao đa ngôn ngữ | Tập dịch rà soát en/vi và ngôn ngữ khác nếu có, metric từng tiếng, paired group, không suy từ tokenize |

Chỉ chọn gate nếu mean Macro-F1 dev_model cao hơn baseline đơn giản tốt nhất ít nhất 0.01 tuyệt đối, delta dương ≥4/5 seed, đồng thời hơn fixed và fixed_capacity; mean recall mỗi lớp mục tiêu không giảm quá 0.03 so với baseline được so. Thời gian head inference và artifact head không quá 2× concat_vtr trên cùng môi trường. Nếu không đủ hoặc chưa đo chi phí thì chưa chọn gate; giữ phương án đơn giản tốt nhất theo dev_model. So với fixed_capacity phải ghi rõ sai lệch parameter, không nhận là capacity match tuyệt đối.

Tập explanation-dev được chia group 50/50 từ dev_model trước thử quy tắc: phần tune và phần audit; annotation nếu có không dùng học classifier. H3 là kiểm tra faithfulness, không xác thực vùng giả mạo. Chưa có audit thì không tuyên bố bằng chứng đã kiểm chứng. Calibration chỉ giữ nếu NLL cal_eval giảm, Brier không tăng, công bố ECE cả khi xấu hơn; nếu không giữ T=1 và ghi uncalibrated. Chưa có ngôn ngữ đủ rà soát thì H5 chưa kiểm, không kết luận tương đương tiếng Anh.

## 7. Bằng chứng và template

Tầng 1 xuất đóng góp `alpha_k*z_k,c` của từng nhánh cho lớp c ban đầu; tổng phải bằng logit cuối. Nếu dùng margin, cố định cả c và đối thủ d=runner-up ban đầu, đóng góp là `alpha_k*(z_k,c-z_k,d)`. Classifier baseline không có nhánh thì trường đóng góp=null kèm `BRANCH_CONTRIBUTION_NOT_APPLICABLE`, không dựng alpha giả.

Tầng 2 xóa span hoặc che vùng, encode lại modality bị can thiệp và chạy lại toàn classifier gồm gate. Cố định target c và score kind (raw target logit mặc định); lưu before/after, delta=before-after và direction. Không dùng nhãn thật để chọn target hay chọn vùng.

Span lưu `[start,end)` theo Unicode code point chuỗi gốc, nguyên văn, ngôn ngữ, segmentation version và normalized mapping. Ưu tiên span do người rà soát cung cấp cho các tiếng chưa hỗ trợ. Tách câu/cụm bằng quy tắc ngôn ngữ có phiên bản; chỉ gộp, không cắt giữa tên riêng hoặc phủ định–vị từ theo danh sách bảo vệ/annotation. Heuristic không bảo đảm bảo toàn mọi ngôn ngữ; nếu không xác định được span an toàn, trả insufficient với `UNSUPPORTED_SPAN_SEGMENTATION`. Không thêm dịch hoặc NER backbone vào pipeline chính.

Ảnh dùng occlusion lưới 4×4 ở pilot, che bằng RGB mean cố định từ preprocessing, tọa độ pixel trên ảnh gốc trước EXIF cùng transform mapping. Lưu mask, orientation, score và quy tắc. Đây là occlusion lấy cảm hứng can thiệp từ [RISE](https://arxiv.org/abs/1806.07421), không tái lập RISE đầy đủ; RISE nguyên bản lấy mẫu mask ngẫu nhiên để ước lượng saliency. Random control có cùng số ký tự/đơn vị span trong phạm vi khả thi, cùng diện tích và hình dạng mask; lưu seed và chênh lệch kích thước nếu không match chính xác, không gọi unmatched là matched.

Pilot budget tối đa 8 span + 8 text random + 16 region + 16 image random + 1 lượt gốc = 49 classifier evaluations/mẫu; cache kết quả gốc, ưu tiên span theo thứ tự văn bản, không tự mở rộng budget. Giới hạn thời gian cấu hình trước execute, mặc định 10 giây/mẫu; lưu thực tế và số lượt hoàn thành, hết budget trả partial/insufficient có reason. Điều kiện available gồm can thiệp hoàn chỉnh, delta dương vượt đối chứng matched và ổn định qua quy tắc che đã khóa trên explanation tune; lưu threshold/version. Thiếu audit/stability thì insufficient, chưa chạy thì not_computed. Không biến điểm ảnh hưởng thành nhãn vùng giả mạo.

Lời giải thích dùng template có version độc lập, render từ kết quả tính toán. Không có bằng chứng thì chỉ mô tả nhãn/trạng thái và lý do thiếu, không phỏng đoán “giả mạo” hoặc “tiêu đề cảm xúc”. Sửa template không cần encode/inference lại.

## 8. Confidence và đa ngôn ngữ

Tìm một scalar T>0 bằng tối thiểu NLL trên cal_fit, classifier đóng băng; p=softmax(z/T). Positive T chung giữ nguyên argmax, không tuyên bố tăng Accuracy. Metric held-out cal_eval: NLL, multiclass Brier=sum_c(p_c-y_c)^2 (không chia 6), ECE 15 bins đều nhau theo max probability, reliability plot có count/bin và bin rỗng không tính trọng số. Lưu T/fit IDs/optimizer và convention; test không chọn T.

Threshold τ trên dev_review theo max calibrated probability (hoặc raw softmax nếu T không được giữ), accepted nếu ≥τ. Grid `[0,0.01,...,1]`, chọn coverage lớn nhất với empirical error risk≤0.10 và coverage≥0.50; tie chọn τ lớn hơn. Nếu không có τ đạt thì review toàn bộ, không hạ mục tiêu ngầm. Báo cáo risk–coverage và count, class recall toàn bộ trước abstain, recall khi abstain tính miss, conditional recall và coverage từng lớp. Đây là quy tắc vận hành thực nghiệm, không bảo đảm rủi ro ở deployment.

Tập chuyển giao dịch có rà soát con người về thực thể/số/phủ định, lưu translator/reviewer/version/group và các mẫu không dịch được. Báo cáo mỗi ngôn ngữ, bootstrap/paired aggregation ở group gốc. Calibration tiếng Anh không mặc định đúng cho tiếng khác; nếu chưa có audit riêng, `review_required` + `LANGUAGE_CALIBRATION_UNVALIDATED` dù điểm cao. Giữ logits/scores để khảo sát, không coi tokenize thành công là chứng cứ chất lượng.

## 9. Hợp đồng output và demo

Một record versioned phải chứa: sample ID, input hashes/language, method/cohort/runtime/classifier/calibration versions, sáu nhãn theo đúng thứ tự, predicted label và derived group, raw logits[6], raw scores[6], calibrated scores[6] hoặc null, calibration status, prediction_status, prediction_reason_codes, evidence_status, evidence_reason_codes, branch contributions hoặc null, spans/regions/interventions, budget/latency, explanation text/template version và execution_mode.

`prediction_status`: accepted / review_required / invalid_input. Invalid input không xuất nhãn hoặc scores giả. `evidence_status`: available / insufficient / not_computed. Hai trạng thái độc lập: accepted+insufficient và review_required+available đều hợp lệ. Reason codes tối thiểu: `LOW_CONFIDENCE`, `CALIBRATION_NOT_FITTED`, `LANGUAGE_CALIBRATION_UNVALIDATED`, `MISSING_IMAGE`, `EMPTY_TITLE`, `INVALID_IMAGE`, `TEXT_CONTEXT_EXCEEDED`, `EXPLANATION_NOT_RUN`, `NO_STABLE_LOCAL_EVIDENCE`, `UNSUPPORTED_SPAN_SEGMENTATION`, `EXPLANATION_BUDGET_EXCEEDED`, `BRANCH_CONTRIBUTION_NOT_APPLICABLE`. Không dùng một reason “chưa đủ bằng chứng” để thay trạng thái dự đoán.

Demo hiển thị ảnh/tiêu đề, label/score, trạng thái độc lập và mark span/vùng có thật. `execution_mode`: live_inference / saved_result / synthetic_demo, luôn hiện trên UI và artifact; replay saved_result không gọi model. Cache giả/synthetic không được load như artifact thật. Chuỗi “chưa đủ bằng chứng” phải ánh xạ reason code cụ thể. Demo cũ chưa đáp ứng hợp đồng này, không trình bày là demo v3.

## 10. Bàn giao theo từng bước và khóa thực thi

| Bước | Sản phẩm cụ thể | Kiểm tra cho phép hiện tại |
|---|---|---|
| 1 | Spec này, backup/checksum, kế hoạch giữ/lưu trữ | Đối chiếu nguồn, diff và kiểm tính toàn vẹn backup |
| 2 | Builder/config/schema/README | TSV và ảnh tổng hợp, duplicate/label/word/overwrite failures |
| 3 | Encoder adapter/cache schema/runtime lock draft | Fake encoder, normalization/order/fingerprint/context/label isolation |
| 4 | Sáu mô hình + capacity control, support/replay | Feature tổng hợp, alpha/sum/frozen params và đổi evaluation labels |
| 5 | Runner dev/table/metrics | Golden metric và replay tổng hợp; test deny by default |
| 6 | Branch/span/occlusion evidence + templates | Fake model, fixed target, recompute gate, offset/coordinates/control/budget |
| 7 | Calibration/threshold/language/output schema | Synthetic logits, split isolation, argmax invariant, status independence |
| 8 | Demo mới, prepare-only, sealed lock draft, báo cáo | Replay/synthetic, không model download/test/job |

Namespace dự kiến: `src/fakeddit_v3/`, `configs/fakeddit_v3/`, `tests/test_fakeddit_v3_*`, artifact `artifacts/fakeddit_v3/<run_id>/`. Chưa tạo pipeline ở bước 1. Prepare-only sau này chỉ kiểm schema/config/lock và xuất kế hoạch có overwrite guard; không mở TSV thật, weights hoặc test, không gọi network. Execute thật yêu cầu đường dẫn tường minh và quyền truy cập dữ liệu tương ứng.

Chưa có số liệu v3. Các ngưỡng, ngân sách và seed trong spec là thiết kế mới để kiểm chứng. Kết quả âm hoặc không đủ dữ liệu phải được báo cáo; không sinh metric minh họa rồi gắn vào bảng thực nghiệm.

## 11. Nguồn và giới hạn chuyển thể

- [Fakeddit mapping, tác giả phản hồi](https://github.com/entitize/Fakeddit/issues/14), [hướng dẫn dữ liệu](https://github.com/entitize/Fakeddit#usage), [LREC 2020](https://aclanthology.org/2020.lrec-1.755/). Tiêu chí min5words và dedup là protocol mới của dự án, không nhận là cohort chuẩn gốc.
- [MetaCLIP chính thức](https://github.com/facebookresearch/MetaCLIP). Chỉ tái sử dụng hạ tầng sau đối chiếu; runtime hash chưa được tạo vì chưa tải/đọc weights.
- [CAFE, WWW 2022](https://doi.org/10.1145/3485447.3511968), [code tác giả](https://github.com/cyxanna/CAFE): tham chiếu fusion thích nghi và ambiguity; gate softmax trên r với sáu lớp là chuyển thể của dự án, không tái lập latent distribution/ambiguity objective của CAFE.
- [RISE, BMVC 2018](https://arxiv.org/abs/1806.07421): tham chiếu mask intervention; grid occlusion và xóa span đa ngôn ngữ là thiết kế dự án.
- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html): temperature scaling; phân vai validate, ngưỡng review và hợp đồng confidence/evidence là protocol riêng.

## 12. Làm rõ thứ tự: zero-shot trước, few-shot sau

Theo chỉ đạo mới nhất của người dùng, **solution zero-shot riêng là trọng tâm và đóng góp chính; few-shot là phần mở rộng nhằm kiểm chứng mức cải thiện**. Triển khai cả hai giai đoạn trong cùng dự án:

1. **Zero-shot trước:** backbone đóng băng; không học classifier/head/gate bằng nhãn Fakeddit. Phải chốt mô tả lớp, quy tắc tính điểm và fusion trước đánh giá; không dùng gate khởi tạo ngẫu nhiên rồi gọi là zero-shot. Đầu vào chính vẫn bắt buộc ảnh và tiêu đề. Nhãn dùng để đánh giá; không chọn prompt/quy tắc bằng test. Đối chứng chỉ ảnh cần ghi rõ modality. Runner/phương pháp zero-shot v3 còn phải thiết kế và kiểm thử, chưa có kết quả.
2. **Few-shot sau:** thêm support 64 mẫu/lớp và 5 seed như mục 4, học head/gate chỉ từ support train. So sánh với zero-shot trên cùng query ID/dev role và backbone; ghi riêng ngân sách nhãn và tham số được học. Tập query không trở thành support.

Chỉ kế thừa ý tưởng thứ tự triển khai zero-shot → few-shot từ trao đổi về bản cũ. Không dùng lại cohort, support, protocol, phương pháp hoặc kết quả cũ làm cơ sở khoa học. Các cấu hình/artifact của zero-shot và few-shot phải có tên, version và learning regime rõ ràng. Các sơ đồ hiện tại mô tả giai đoạn few-shot, chưa đại diện toàn bộ luồng hai giai đoạn.

**Phạm vi tải:** chọn trước danh sách ID theo ngân sách và split chính thức, kiểm tiêu đề ≥5 từ/provenance/dedup, sau đó chỉ tải ảnh cần dùng và các mẫu thay thế được ghi rõ theo chính sách. Thay thế cả sample theo cùng split/lớp, không gắn ảnh khác vào ID lỗi. Không tự tiếp tục lượt tải 446.123 ứng viên. Bộ tải đó đã dừng bằng STOP; ảnh đã có được giữ lại, chưa xóa hoặc gọi toàn bộ pool này là cohort đã chốt.

Ngân sách query/dev và ID cuối chưa được khóa. Đây là phần cần chuẩn bị tiếp, không phải cấu hình thí nghiệm đã thực thi. Không upload Kaggle/gửi job/đánh giá test trong bước làm rõ này.

Ưu tiên tiếp theo là đặc tả cơ chế zero-shot chính, các baseline zero-shot tương ứng và tiêu chí đánh giá trên cùng query; sau đó mới mở rộng few-shot. Không coi head/gate đã học là zero-shot hoặc coi lượt chạy baseline có sẵn là đã hoàn tất solution zero-shot. Dùng nhãn dev để chọn prompt/quy tắc hoặc fit calibration phải được khai báo riêng, không mô tả là hoàn toàn không dùng nhãn đích.

Ngân sách ban đầu 1.200 dev/test đã được người dùng tăng lên: **train/dev/test mỗi split 3.000 mẫu, 500/lớp**, tổng 9.000. Train là pool; few-shot vẫn chỉ học 64 mẫu/lớp/seed, không học cả 3.000 rồi gọi 64-shot. Giữ split chính thức và tiêu đề ≥5 từ; không đánh giá test khi phát triển.

## 13. Đối chiếu bài báo và thiết kế zero-shot đề xuất

Đã đọc phần phương pháp và giới hạn của các nguồn dưới đây. Chỉ xuất một [hình PNG tổng quan](assets/zero_to_fewshot.png). Hình cũ mô tả learned gate đã xóa; hình mới ghi rõ chuyển thể và trạng thái chưa kiểm chứng. Chưa viết runner zero-shot hoặc chạy metric thật trong bước nghiên cứu/vẽ hình này.

| Nguồn gốc | Nội dung đã đối chiếu | Áp dụng và giới hạn |
|---|---|---|
| [CLIP, ICML 2021, §3 và Figure 1](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf) | Dùng text encoder tạo classifier từ tên/mô tả lớp, so similarity với ảnh, prompt ensemble; tách zero-shot khỏi linear probe | Dùng frozen encoder và prototype từ văn bản. Đây không phải cơ chế xác minh sự kiện hoặc bảo đảm nhận biết sáu lớp Fakeddit |
| [MetaCLIP2, NeurIPS 2025, §4.2.2 và Table 3](https://papers.neurips.cc/paper_files/paper/2025/file/449fb670956a93b3d4d95167f72093e1-Paper-Conference.pdf) | Worldwide curation, scaling và ablation tokenizer XLM-V; benchmark nhiều ngôn ngữ | Giữ checkpoint/tokenizer đã khóa. Thành công trên benchmark ngôn ngữ khác không chứng minh chất lượng Fakeddit hoặc calibration tiếng Việt |
| [DCLIP, ICLR 2023, §2.1–2.4 và §3.4](https://arxiv.org/html/2210.07183) | Score lớp cộng/trung bình score descriptor; descriptor có thể sai modality, đa nghĩa hoặc được CLIP grounding sai | Chuyển thể bằng mô tả viết/rà soát thủ công, không gọi LLM lúc inference. Nhánh title text–text và prototype quan hệ không thuộc DCLIP nguyên bản |
| [WaffleCLIP, ICCV 2023, §3.1–3.3](https://arxiv.org/html/2306.07282) | Random word/character descriptor averaging và context khái niệm; kiểm lợi ích semantics so với prompt averaging | Đối chứng prompt/descriptor nhiễu cùng ngân sách, seed rõ ràng; bản gốc là image-only. Không nhập metric zero-shot image-only vào bảng few-shot multimodal không ghi điều kiện |
| [CAFE, WWW 2022, §4.2–4.4](https://njuhugn.github.io/paper/Cross-modal%20Ambiguity%20Learning%20for%20Multimodal%20Fake%20News%20Detection-Chen-www22.pdf) | Alignment có training; hai VAE xấp xỉ phân phối unimodal, KL cho ambiguity và learned correlation fusion | Mượn động cơ xử lý bất đồng modality. Không gọi heuristic entropy là tái lập CAFE; learned head/gate của dự án nằm ở few-shot |
| [RISE, BMVC 2018, §3–4](https://arxiv.org/html/1806.07421) | Mask ngẫu nhiên, tổng trọng số response, đánh giá deletion/insertion | Giữ fixed target và recompute toàn classifier; lưới che dự án gọi là occlusion. Attribution không xác thực vùng bị làm giả |
| [Guo et al., ICML 2017, §4.2](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf) | Scalar temperature T dương học bằng NLL trên validation, không đổi argmax | Bản zero-shot thuần mặc định raw scores; nếu fit T bằng nhãn đích thì báo zero-shot + calibration có dùng nhãn. Calibration/evidence độc lập |
| [NewsCLIPpings, EMNLP 2021, §3–4](https://arxiv.org/html/2104.05893) | Tạo hard negatives bằng tìm ảnh khác nhưng thuyết phục cho caption, xét context/thực thể; đối sánh pristine–falsified | Cùng chủ đề vẫn có thể sai thực thể/ngữ cảnh. Bài toán out-of-context không tương đương cả sáu lớp Fakeddit; không thêm dataset/backbone của paper vào phạm vi |
| [CLIPScore, EMNLP 2021, §3 và §5.3–5.4](https://aclanthology.org/2021.emnlp-main.595.pdf) | Đo image–caption compatibility bằng cosine có rescale; case study cho thấy khó khăn với caption cảm xúc và news cần kiến thức ngữ cảnh | Không dùng cosine làm xác suất Fake hoặc dùng caption cảm xúc làm bộ lọc không liên quan. Đây là giới hạn trực tiếp của suy luận chỉ dựa trên tương đồng ngữ nghĩa, không phải một classifier sáu lớp |
| [Mind the Gap, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/702f4db7543a7432431df588d57bc7c9-Paper-Conference.pdf) | Phân tích geometry image/text của các mô hình contrastive, cho thấy shared space vẫn có thể có modality gap | Là lý do phải kiểm geometry trước khi chuyển prototype quan hệ text–text sang image–text. Không mặc định độ lớn/kết luận trên CLIP gốc đúng y nguyên với checkpoint MetaCLIP2 đang dùng |

**Ứng viên chuyển thể cần kiểm nghiệm, chưa phải phương pháp đã xác nhận:** với mỗi lớp c, tạo cùng số cặp mô tả `(dI_cj,dT_cj)` từ định nghĩa nhãn chính thức; không lấy ví dụ/nhãn query làm descriptor. Dùng đúng text encoder để tạo vector đơn vị `a_cj,b_cj`. Kho mô tả cần version/hash, kiểm context và rà soát trước đánh giá; hiện chưa hoàn tất kho đó. Không sinh giải thích bằng LLM.

Ba score zero-shot đề xuất:

```text
v = unit(E_image(image)); t = unit(E_text(original_title))
rho(a,b) = [abs(a-b), a*b, cosine(a,b)]
sI(c) = mean_j cosine(v, a_cj)
sT(c) = mean_j cosine(t, b_cj)
sR(c) = mean_j cosine(rho(v,t), rho(a_cj,b_cj))
```

Nhánh R là giả thuyết chuyển quan hệ text–text sang image–text; geometry của hai loại cặp có thể khác nhau. Mind the Gap cung cấp bằng chứng nền cho nguy cơ này, không xác nhận cách chuyển prototype đề xuất. Phải kiểm separability, norm/scale, descriptor collapse, bỏ từng block của rho và xáo cặp descriptor. Nếu không có lợi ích ổn định, bỏ nhánh R thay vì giữ ba nhánh chỉ để khớp hình. Không có bài báo ở bảng trên chứng minh công thức R này nhận biết sáu lớp Fakeddit. Nhánh T cũng là text–text chuyển thể, không phải mục tiêu huấn luyện gốc của CLIP.

Một routing không học được đề xuất để ablation: `p_k=softmax(10*s_k)`, `q_k=1-H(p_k)/ln(6)`, `alpha_k=(0.1+q_k)/sum_l(0.1+q_l)`, `S(c)=sum_k alpha_k*s_k(c)`. Hai hằng 10 và 0.1 là giá trị thiết kế khóa trước, chưa chọn bằng dữ liệu và chưa là optimum. Giả thuyết nhánh có phân bố tập trung đáng tin hơn có thể sai; alpha không phải xác suất modality đúng. So với cùng ba score, alpha cố định 1/3; nếu routing không hữu ích thì bỏ. Không biến cosine thấp thành Fake hoặc cảm xúc thành không liên quan.

Đối chứng zero-shot cần: tên lớp, mô tả lớp image-only, title-only, fusion hai nhánh đơn giản, ba nhánh cố định, bỏ R, xáo cặp descriptor và routing không học; WaffleCLIP-style là sanity control prompt ngẫu nhiên. Ghi rõ bản chuyển thể DCLIP-style dùng mô tả thủ công khác bản gốc dùng GPT-3. Không tăng số prompt riêng phương án đề xuất rồi quy lợi ích cho quan hệ/routing.

Sau khi đánh giá zero-shot trên dev, few-shot dùng cùng features/cohort/query, fit các head/gate nhỏ bằng 64 support/lớp/seed như mục 4. Báo riêng lượng nhãn và tham số học. Zero-shot với bank cố định là deterministic, không tạo std bằng năm lần lặp giống hệt; stochastic prompt controls mới dùng seed prompt. Few-shot báo mean/std đủ năm seed. Hướng zero-shot còn có thể thất bại vì nhãn distant supervision/thiếu ngữ cảnh xác minh; phải báo trung thực, không mặc định few-shot cải thiện.

## 14. Cohort giới hạn 500/lớp/split

Tên phiên bản mới `fakeddit_balanced500_ctx77_v3.2`; nguồn train/validate/test giữ nguyên, 500 mẫu mỗi lớp cho mỗi split. Đây là cohort cân bằng có chủ đích, không đại diện prior tự nhiên của Fakeddit hoặc deployment. Macro-F1 và recall theo lớp là trọng tâm; confidence trên cohort cân bằng không tự chuyển thành calibration ở phân bố thực tế.

Lập thứ tự SHA256 cố định theo split/lớp/ID trước tải, tối đa 800 ứng viên/bucket để đủ quota. Train ưu tiên pool ảnh URL-verified đã tải của v3 để tiết kiệm; điều kiện availability này được ghi manifest, không nhận là uniform sample toàn official train. Dev/test xếp hạng toàn metadata đủ điều kiện. Cách ly nhóm text casefold trùng cross-split hoặc xung đột nhãn trong toàn metadata; kiểm pixel cho mọi ảnh được thử trong cohort giới hạn. Không nhận đã audit pixel của ảnh toàn nguồn chưa tải.

Mẫu hỏng/trùng/vượt context bị loại có reason; lấy toàn mẫu kế tiếp cùng split/lớp theo danh sách đã khóa. Nếu hết ngân sách ứng viên hoặc disk reserve, báo thiếu; không tự giảm quota. Test metadata/ảnh chỉ phục vụ chuẩn bị/audit, không tính predictions/metrics. Manifest, labels sidecar, plan fingerprint, receipts và exclusions được lưu; ảnh không bị gắn lại dưới ID lỗi.

Tokenizer-only audit đúng XLM-V đã kiểm 14.400 ứng viên, phát hiện một train 87 token >77. Tạo plan revision loại rõ ID đó, tái sử dụng ảnh đã kiểm từ lượt tải trước, không cắt tiêu đề. Chưa encode backbone hoặc chạy train khi chuẩn bị cohort này. `ready` ở acquisition chỉ nghĩa đủ quota ảnh/schema; `study_ready=false` cho đến khi phương pháp/prompt/support/protocol được khóa.
