# Hướng solution: phân loại ảnh–tiêu đề với bằng chứng được kiểm tra

**Chẩn đoán02/12:** [so lỗi backbone/head và rà input che nhãn](NEW_DIRECTION_REVIEW.md#chẩn-đoán-điểm-nghẽn-từ-lỗi-ghép-cặp-và-rà-ảnh-che-nhãn--bottleneck_v1). OpenAI có lợi ở few-shot binary nhưng giảm zero-shot six-way; chưa đổi toàn bộ backbone. Adapter/cosine đã thử âm, không promote. Nhãn nguồn và quan hệ quan sát được phải đánh giá riêng; chưa xác nhận dữ liệu sai hoặc hoàn tất gán nhãn độc lập.

**Phạm vi mới nhất:** [hai task2-way/6-way độc lập](TWO_TASKS.md), đều có zero-shot/few-shot. Quy tắc chỉ suy Real/Fake từ sáu lớp trong các mốc cũ bên dưới chỉ còn mô tả output phụ của6-way; không thay task binary được học trực tiếp.

**Trạng thái mới nhất01/12:** [prior từ prompt + shared covariance](SEMANTIC_COVARIANCE_METHOD.md) đạt76,19±0,78% trên cùng64-shot/năm seed, qua screen dev và đã có bundle local inference thật. Dừng mở rộng grid ở ứng viên này để xác nhận độc lập sau khóa. Zero-shot45,23% chưa cải thiện; semantic evidence còn thiếu. Các mục thử nghiệm dưới đây giữ lịch sử, không là cấu hình mới nhất.

**Ứng viên mới nhất:** [block-regularized VTR](BLOCK_REGULARIZED_METHOD.md) đạt75,18±0,76% Macro-F1 cùng64/lớp/năm seed, tăng1,05 điểm so với74,13%; qua screen dev đã đặt và kiểm tra bổ sung ngoài support. Đã export ba nhánh và fit calibration riêng; chưa xác nhận độc lập hoặc evidence ngữ nghĩa, chưa thay zero-shot.

**Đợt kiểm chứng01/12:** [hai tầng, margin/kernel, class-evidence interaction và ngân sách nhãn](HEAD_RESEARCH_REVIEW.md). Chưa có nâng cấp vượt trội cùng64-shot; nhiều nhãn hơn đưa cùng head tới81,52% Macro-F1 dev nhưng là protocol khác. Không tự promote hoặc đổi trọng tâm zero-shot.

**Mục tiêu mới nhất:** điểm phân loại cao chưa đủ để đáp ứng yêu cầu khai thác quan hệ của cặp đầu vào. Xem [solution quan hệ](RELATION_SOLUTION.md) cho audit tương tác, pilot có điều kiện/global–local và giới hạn ngữ nghĩa. VT 45,23% là baseline additive; VTR 74,13% chưa phải bằng chứng hiểu ngữ nghĩa. Các cải thiện và lịch sử bên dưới vẫn giữ để đối chứng.

Đề xuất sau các lượt dev ngày 30/11–01/12/2026. Đây là thiết kế chuyển thể và kế hoạch kiểm chứng, chưa phải thuật toán mới đã được xác nhận hoặc cam kết tăng điểm. [Chẩn đoán hiện tại](ZEROSHOT_DIAGNOSIS.md) là nguồn kết quả thực nghiệm.

**Cập nhật mới nhất sau rà code cũ:** ứng viên zero-shot VT 45,23% Macro-F1, ứng viên few-shot 74,13 ± 0,80% trên dev. Các mục dưới ghi cả lịch sử thử nghiệm; xem mục cuối để hiểu điều chỉnh, đối chứng và đánh đổi. Chưa khóa test hoặc tự thay demo.

## Câu hỏi và giới hạn

Với cùng MetaCLIP2 Worldwide đóng băng, ảnh và tiêu đề gốc, có thể cải thiện phân loại sáu lớp bằng lượng support nhỏ, đồng thời đo được phần nào của đầu vào thực sự ảnh hưởng đến quyết định không?

Giữ hai chế độ riêng: zero-shot không dùng nhãn support; few-shot dùng 64 mẫu/lớp, năm seed. Real/Fake chỉ suy ra từ nhãn sáu lớp. Không thêm OCR, cascade, StatA, backbone khác hoặc mô hình sinh giải thích. Không dùng sự không khớp ảnh–tiêu đề làm định nghĩa Fake.

## Những gì kết quả hiện tại cho phép kết luận

- Zero-shot prototype ảnh 43,08% Macro-F1 dev, prototype VT 40,59%. Chưa có giải pháp zero-shot mạnh được chứng minh cho cohort này.
- Few-shot fixed VTR 72,09 ± 1,21%, concat VTR 72,01 ± 1,05%, concat VT 70,80 ± 0,90%. Relation có ích khi được học, không bảo đảm heuristic relation hữu ích.
- Gate collapse về ảnh ở cả năm seed. Sửa uniform initialization, auxiliary loss và KL ngăn được collapse nhưng tốt nhất mới 69,13%; chưa đưa gate vào chính.
- Không so mức tăng few-shot với zero-shot như thể cùng ngân sách nhãn. Không gọi dự đoán nhãn Fakeddit là xác minh sự thật ngoài đời.

## Pipeline đề xuất

Ảnh + tiêu đề → encoder đóng băng → v,t → điểm sáu lớp → calibration/review → kiểm tra bằng chứng đầu vào → output có hai trạng thái độc lập và template.

Zero-shot giữ mô tả nhãn chuẩn hóa và đối chứng image/title/VT. Chưa sửa bank thêm theo lỗi dev rồi gọi đó là generalization. Nhánh ảnh và tiêu đề là nguồn điểm; nhánh quan hệ heuristic chỉ giữ để đối chứng.

Few-shot lấy fixed VTR làm baseline: ba head tuyến tính từ v, t và r=[abs(v−t),v*t,cosine], lấy trung bình logits. Không bắt buộc gate để solution có giá trị.

Ứng viên cải thiện kế tiếp là **bổ sung điểm từ bộ nhớ support của cặp ảnh–tiêu đề**:

1. Dùng đúng 384 ID support của baseline mỗi seed; không đưa query/dev vào bộ nhớ.
2. Với query và support j, tính s_j=(cos(v,v_j)+cos(t,t_j))/2. Có đối chứng chỉ ảnh để kiểm lợi ích của cặp.
3. Tính affinity a_j=exp(−β(1−s_j)); điểm mỗi lớp là trung bình affinity các support của lớp đó. Chuẩn hóa qua sáu lớp, lấy log để tạo z_memory, rồi cộng residual z_final=z_fixed+λ*z_memory.
4. Chọn một β,λ chung qua mean dev của năm seed; β∈{1,5}, λ∈{0,25;0,5;1}: sáu cấu hình, λ=0 là control baseline. Không chọn cấu hình riêng cho từng mẫu, lớp hoặc seed. Khóa score convention và epsilon trước khi chạy.
5. Không học lại backbone hoặc tăng support. Logits, support ID, cấu hình và fingerprint đủ để replay; lưu cache một lần, đóng output thành một archive khi chạy cloud.

Đây là residual cache **lấy cảm hứng từ [Tip-Adapter, ECCV 2022](https://arxiv.org/abs/2207.09519)**. Bài gốc dùng cache visual support bổ sung CLIP zero-shot image classification; cặp ảnh–tiêu đề và baseline fixed VTR ở đây là chuyển thể của dự án. Dù không dùng optimizer để xây cache, cách này vẫn là few-shot vì dùng nhãn support. Chưa thực thi ứng viên này trong tài liệu này.

So sánh tối thiểu: fixed VTR; memory chỉ ảnh; memory cặp VT; fixed VTR + memory chỉ ảnh; fixed VTR + memory VT. Cùng support/dev/seed; mọi grid có cùng sáu lựa chọn tối đa. Không phối nhiều nâng cấp rồi quy toàn bộ tác dụng cho bộ nhớ.

## Giải thích: cần đo tính trung thực, không chỉ hiển thị heatmap

Code occlusion hiện có nhưng kiểm thử giả không chứng minh bằng chứng tốt trên dữ liệu thật. Bản cũ dùng raw target logit: dịch cùng một hằng số vào mọi logit có thể tạo delta dù quyết định không đổi.

Đã thêm chế độ `fixed_rival_margin`: chọn lớp c và đối thủ q là runner-up lúc dự đoán đầu; đo m=z_c−z_q. Cố định c,q suốt can thiệp. Đóng góp nhánh là alpha_b*(z_b,c−z_b,q), cộng lại đúng margin của fusion ba nhánh. Mỗi xóa/che vẫn gọi lại toàn classifier. Raw logit cũ giữ nguyên để replay; cấu hình mới `configs/fakeddit_v3/evidence_v2.json` chưa được tự xác nhận audit đạt.

Kế hoạch kiểm chứng bằng chứng thật:

- Xóa cụm với offset gốc và reviewed spans đa ngôn ngữ; bảo vệ tên riêng/phủ định. Chưa coi bộ tách tiếng Anh là hỗ trợ mọi ngôn ngữ.
- Occlusion nhiều kích thước, tọa độ ảnh gốc, đối chứng ngẫu nhiên cùng kích thước; thử cả mean fill và blur để kiểm lệ thuộc cách che. Có seed, budget và latency riêng.
- Đo delta margin so với random control, deletion/insertion curves, mức ổn định thứ hạng qua seed/cách che và tỷ lệ có bằng chứng. Báo cáo cả mẫu sai và insufficient, không chỉ chọn ví dụ đẹp.
- Có thể kiểm xóa text, che ảnh và can thiệp đồng thời trên cùng c,q để đo tương tác: delta_joint−delta_text−delta_image. Đây là tương tác nhạy cảm của mô hình, không phải quan hệ nhân quả hoặc chứng cứ giả mạo.
- Đặt budget pilot trước khi chạy: tối đa 30 dev_model ID, lấy 5 mẫu/lớp theo hash ID; tối đa 97 forward/mẫu cho một cấu hình. Khi cần seed/cách che bổ sung phải khai báo tổng ngân sách mới. Không quét toàn bộ dataset.
- Chọn ngưỡng evidence bằng audit riêng trên dev, không dùng test. `available` cần vượt random control và đủ kiểm ổn định; hết budget hoặc không đủ điều kiện phải trả `insufficient`/`not_computed` với reason code.

[RISE, BMVC 2018](https://arxiv.org/abs/1806.07421) là nguồn tham chiếu perturbation và deletion/insertion. Lưới che của dự án vẫn gọi là occlusion; không nhận là tái lập RISE. Vùng nhạy cảm không đồng nghĩa vùng chỉnh sửa đã xác thực. Ví dụ support gần nhất chỉ minh họa tính tương tự, không là bằng chứng đúng/sai của query.

## Confidence và tiêu chí giữ/bỏ

Temperature scaling theo [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) chỉ nhằm chất lượng xác suất, không tự tăng argmax Accuracy. Fit cal_fit, đánh giá cal_eval; threshold review chọn dev_review. Các phần từng được audit bằng tay không còn hoàn toàn unseen, cần công bố giới hạn; không coi calibration tiếng Anh mặc nhiên đúng ngôn ngữ khác.

Giữ nâng cấp dự đoán nếu Macro-F1 dev tăng ít nhất 1 điểm phần trăm, tăng ít nhất 4/5 seed, recall Satire/False Connection/Manipulated không giảm quá 3 điểm, latency head không quá 2 lần baseline. Báo cáo toàn bộ candidate; không thêm seed rồi chọn đẹp nhất. Nếu không đạt thì giữ fixed/concat đơn giản.

Giải thích đánh giá bằng faithfulness, stability, coverage và latency; cần tốt hơn random control và cách giải thích cũ trên cùng mẫu/ngân sách. Tăng tỷ lệ available mà không tăng chất lượng không được xem là cải tiến. Confidence và evidence_status luôn độc lập.

## Đóng góp dự kiến và trạng thái

Đóng góp có thể bảo vệ là một hệ thống/protocol ảnh–tiêu đề có đối chứng: tách zero/few-shot, xác định lúc relation giúp hoặc gate thất bại, kết hợp support hiệu quả nếu kiểm chứng thành công, và giải thích bằng can thiệp có kiểm soát. Các thành phần riêng đã có tiền lệ; chưa đủ rà soát hay thực nghiệm để khẳng định tính mới thuật toán hoặc SOTA.

Ở thời điểm lập đề xuất, mới hoàn tất rà source/results/paper, chẩn đoán gate và margin score. Trạng thái thực thi mới được ghi ở các mục cập nhật dưới đây. Calibration mới, benchmark đa ngôn ngữ và test khóa cuối vẫn chưa chạy.

## Cập nhật thực thi: bộ nhớ support

Đã triển khai `src/fakeddit_v3/memory.py` và `tools/try_support_memory.py`, chạy đủ năm support seed trên 1.497 dev_model. Hai standalone memory thử hai beta duy nhất; mỗi residual thử đủ sáu cặp beta/weight như kế hoạch. Tất cả 80 lượt metric replay khớp, baseline head replay khớp trước khi so sánh. Không mã hóa lại dataset hay đưa query vào bộ nhớ.

| Phương án | Macro-F1 mean ± std (%) |
|---|---:|
| Fixed VTR baseline | 72,09 ± 1,21 |
| Memory chỉ ảnh | 52,81 ± 2,50 |
| Memory cặp VT | 39,53 ± 3,95 |
| Fixed VTR + memory ảnh | 72,05 ± 1,22 |
| Fixed VTR + memory VT | 72,04 ± 1,32 |

Không ứng viên nào đạt tiêu chí giữ nâng cấp. Thời gian head+memory đo cùng môi trường xấp xỉ 1,97 lần baseline cho residual ảnh và 2,29 lần cho residual VT; timing ngắn phụ thuộc máy, không xem là benchmark phần cứng chuẩn hóa. Giữ fixed VTR, không đổi phương pháp chính theo một ý tưởng không cải thiện. Kết quả âm không chứng minh mọi kernel/support-memory đều thất bại; không mở rộng grid sau khi thấy điểm.

Artifact gọn: `artifacts/fakeddit_v3/diagnostics/support_memory_v1/`; bảng kết quả theo method ở `results/few_shot/*memory*/dev_n1497_shot64/20261201_support_memory_v1/`. Mỗi phép thử giữ score và metadata để replay, không tạo checkpoint hay bộ ảnh mới.

## Cập nhật thực thi: pilot giải thích thật

Đã chạy `tools/pilot_evidence.py` trên sáu dev_model ID được chọn trước theo hash, mỗi lớp một mẫu; classifier fixed của seed 11 được ấn định trước, không chọn seed tốt nhất. Cùng checkpoint/tokenizer/preprocessing với cache; cả sáu hash ảnh khớp manifest. Nhãn dự đoán gốc CPU khớp cache Kaggle 6/6, sai khác logit lớn nhất dưới 8e-6.

Mỗi mẫu dùng grid4 mean fill, grid4 blur và grid2 mean fill, seed 11. Reviewed spans giữ tên riêng/phủ định; mẫu có toàn tiêu đề là tên riêng không xóa cụm và ghi lý do. Cache chỉ tái sử dụng feature cho đầu vào không đổi; mỗi can thiệp vẫn chạy toàn classifier. Tổng 480 lần gọi classifier; replay 462 delta margin từ logits trước/sau đều khớp. Thời gian 29,9–57,0 giây/mẫu trên CPU, chưa gồm nạp encoder.

| ID | Tương quan thứ hạng vùng: mean fill so với blur |
|---|---:|
| 8klg54 | 0,57 |
| ax7nwq | 0,36 |
| 8b6lia | −0,12 |
| 3umnoi | 0,85 |
| enlk6rj | 0,14 |
| bi8yig | 0,14 |

Một số can thiệp có delta vượt random control nhưng thứ hạng nhạy với cách che. Sáu mẫu không đủ ước lượng chất lượng chung hoặc xác nhận heatmap. `audit_passed=false`, mọi status vẫn insufficient; tỷ lệ available bằng 0 do chưa cấp audit, không được diễn giải rằng mô hình chắc chắn không có bằng chứng. Chưa chạy deletion/insertion curves hoặc kiểm ổn định nhiều seed.

Pilot phát hiện hai lỗi mode ảnh ở code occlusion: RGB fill trên ảnh grayscale, rồi blur crop còn giữ mode palette. Đã sửa bằng tạo vùng can thiệp RGB, kiểm thử cả mean/blur trên L, P, 1, RGBA, CMYK. Hai lượt lỗi được lưu log, không dùng kết quả dở để kết luận. Runner v3 giữ từng sample record khi lỗi; từ chối ghi đè và reviewer từ chối xem artifact lỗi là audit hoàn chỉnh. Trần mỗi lượt 486 lần gọi, trần bảo thủ cả ba attempt 1.458; không âm thầm thay ID hoặc quota.

Artifact hoàn chỉnh: `artifacts/fakeddit_v3/diagnostics/evidence_micro_v3/`; audit replay và đối chiếu cache ở `artifacts/fakeddit_v3/result_audits/evidence_micro_v3/`. 20 kiểm thử liên quan đạt; Ruff/diff check đạt. Không gửi job, tải lại dataset hoặc mở test.

Quyết định sau kiểm chứng: không thêm memory vào phương án chính. Giữ fixed VTR và chế độ giải thích thận trọng; cần một audit faithfulness lớn hơn có budget riêng trước khi cấp available. Các nâng cấp hạ tầng giải thích là cải thiện khả năng kiểm tra/tái lập, chưa là bằng chứng tăng độ chính xác dự đoán hay chất lượng giải thích tổng quát.

## Cập nhật kiểm chứng riêng zero-shot và few-shot: representation v1

User yêu cầu cải thiện cả hai chế độ. Đã thực hiện hai tuyến độc lập, không dùng kết quả few-shot làm bằng chứng cải thiện zero-shot. Tất cả cùng cohort v3.3, 1.497 dev_model; test không mở.

### Zero-shot

Đã chạy 29 lượt đánh giá xác định trước theo từng giai đoạn: baseline và tám đối chứng hình học prompt trên bank v2; mười cách chấm với bank v3 thiên về dấu hiệu quan sát được; sau lỗi trộn offset giữa lớp/modality, bốn cách biểu diễn ảnh không quan sát được bằng contrast trung tính trên mỗi bank. Giai đoạn neutral là follow-up sau khi xem các kết quả đầu, không được coi là thử nghiệm độc lập hoặc kế hoạch đóng băng từ đầu toàn bộ 29 lượt.

Bank v3 chỉ encode 54 chuỗi mô tả bằng encoder/tokenizer đúng checkpoint; không encode lại ảnh, không dùng support hoặc nhãn query để fit scorer. Các trọng số theo observability là giả thuyết viết tay, không phải xác suất modality đúng; không thay định nghĩa sáu nhãn.

| Đối chứng | Macro-F1 dev (%) |
|---|---:|
| Bank v2 prototype chỉ ảnh, baseline | 43,08 |
| Bank v2 prototype VT, baseline chính hai input | 40,59 |
| Bank v2 giữ mô tả con, max VT | 40,37 |
| Bank v2 giữ mô tả con, max title | 27,96 |
| Bank v3 max image | 40,94 |
| Bank v3 max VT | 33,81 |
| Bank v3 neutral prototype VT | 38,52 |

Title-only tăng từ 21,59% lên 27,96% nhưng không cải thiện fusion tổng thể. Trộn score theo lớp mà bỏ ảnh Imposter trực tiếp có thể gây thiên lệch offset rất lớn (Macro-F1 chỉ 5–7%); dùng contrast trung tính khắc phục phần lệch này nhưng vẫn không vượt baseline. Không chọn bank v3 hay observability mask vào phương án chính. Zero-shot vẫn chưa có nâng cấp vượt baseline ảnh–tiêu đề.

Code `zeroshot.predict_representation`, `zeroshot.predict_neutral`, `tools/try_observable_prompts.py` và phase zero/neutral của `tools/try_representation.py`. Cả 29 lượt metric được replay từ score đã lưu. Audit: `artifacts/fakeddit_v3/result_audits/representation_v1_zero/`.

### Few-shot

Sáu phương án, năm seed và grid sáu cấu hình như baseline: tổng 180 fit, mỗi fit chỉ dùng 64 support/lớp. Mean/std chuẩn hóa được tính từng block v,t,abs,product,cos từ support; cosine vẫn tính trên unit embeddings gốc trước chuẩn hóa. Có raw MLP cùng width32 để kiểm tác dụng của tăng số tham số.

| Phương án | Macro-F1 mean ± std (%) | Đạt tiêu chí đã chốt? |
|---|---:|---|
| Fixed VTR baseline | 72,09 ± 1,21 | Mốc so sánh |
| Raw VTR MLP | 71,63 ± 1,28 | Không |
| Center VTR linear | 73,27 ± 0,79 | Có |
| Standard VT linear | 69,29 ± 0,85 | Không |
| Standard VTR linear | 73,29 ± 0,80 | Không: recall False Connection giảm 3,13 điểm |
| Standard VTR MLP | 73,28 ± 0,66 | Có, nhưng lớn hơn head tuyến tính nhiều và chỉ hơn 0,01 điểm |
| Standard fixed VTR | 73,89 ± 1,08 | Không: recall False Connection giảm 3,69 điểm |

Ưu tiên ứng viên **center VTR linear** vì đơn giản: tăng 1,18 điểm Macro-F1, tăng cả năm seed; recall True +3,78, Satire +0,80, False Connection −1,20, Imposter +3,28, Manipulated +0,08, Misleading +0,56 điểm phần trăm so với fixed baseline. Chênh lệch 73,89% không được dùng để bỏ qua guardrail theo lớp sau khi thấy kết quả.

Centering trước một head tuyến tính có bias không tạo lớp hàm biểu diễn mới; hiệu quả quan sát được thuộc cách huấn luyện/regularization/dropout/điều kiện tối ưu, không phải bằng chứng mô hình có thêm khả năng suy luận hoặc một thuật toán mới. Chỉ cần fit centering trên support; không dùng thống kê dev/test hoặc theo batch query.

Đã gộp phép affine vào weights để inference không phải chuẩn hóa lại. Head concat VTR tuyến tính được xuất thành ba nhánh fixed tương đương: weight mỗi nhánh nhân3, bias chung phân bổ đều, alpha=1/3. Đây là quy ước phân bổ intercept, không phải phát hiện tự nhiên về tầm quan trọng modality. Giữ dự đoán nguyên vẹn ở cả năm seed (7.485 mẫu dự đoán); sai khác logit tối đa 1,53e-5. Artifact xuất dùng `models.load_head` hiện tại, không cần đổi encoder hoặc cache.

Head xuất ở `artifacts/fakeddit_v3/classifiers/centered_vtr_v1/seed_<seed>/`. Seed mặc định 11 là seed đầu đã chốt, không chọn seed tốt nhất. Chưa áp calibration, ngưỡng hay kết luận evidence của classifier cũ cho head mới. Audit score, tradeoff, timing cùng máy và folded weights ở `artifacts/fakeddit_v3/result_audits/representation_v1/`; nguồn 180 fit ở `artifacts/fakeddit_v3/diagnostics/representation_v1_few/`.

Ứng viên mới cần calibration và kiểm giải thích riêng trước khi khóa protocol/test. Kết quả hiện vẫn exploratory dev đã được xem nhiều lần, chưa xác nhận trên tập độc lập. Không tự tăng quota hoặc mở test để tìm điểm cao hơn.

## Rà code cũ: điều chỉnh có đối chứng trên cohort mới

Đã đọc `archive/legacy_v2_20261129/src/vlm_project/fakeddit.py`, `backbone.py`, `methods.py`, `fakeddit_task1.py`, `fakeddit_fewshot_task1.py`, `fakeddit_fewshot_support.py` và config prompt/support tương ứng. Chỉ đọc source/config, không gọi reader dữ liệu cũ.

| Phát hiện từ code cũ | Điều chỉnh/giới hạn ở bản mới |
|---|---|
| `fakeddit.predict` dùng scale ảnh100/title25, ảnh75%/title25% trong probability fusion | Thiếu đối chứng trọng số không đều trong các lượt scoring mới trước đây. Đã bổ sung thang riêng và trọng số cố định, rồi thêm raw weighted cosine để tách lợi ích weighting khỏi softmax. |
| `Backbone.prototypes` lấy mean embedding unit nhưng không unit-normalize class mean | Không mặc định đây là lỗi: giữ cả mean-score và unit class prototype làm control. Unit class prototype tốt hơn với bank hiện tại. |
| `methods.majority` dùng EM/StatA theo nhóm75 query, rồi hierarchy binary→subtype | Đây là tham chiếu transductive khác protocol, không đưa lại vào phạm vi chính sáu lớp trực tiếp. |
| Prompt cũ mô tả Imposter như giả mạo tổ chức/tài khoản | Không sao chép làm bank chính vì khác nguồn gốc nhãn bot/simulation trong Fakeddit; chỉ giữ frozen reference. |
| `fakeddit_fewshot_task1.probe` dùng LogisticRegression L-BFGS, C1, max_iter2000, tol1e-6 | Thử lại ý tưởng linear probe hội tụ cho **sáu lớp**, không kế thừa binary labels, support hay seed cũ. C1 chỉ là control; grid mới có sáu C, chọn bằng mean dev năm seed. |
| `feature_banks` chia concat VT cho sqrt(2) | Bổ sung control VT unit, VTR raw, VTR unit để kiểm ảnh hưởng feature scale và regularization. Không gán toàn bộ thay đổi cho optimizer vì dropout/penalty cũng thay đổi. |

Không dùng điểm cũ làm cơ sở khoa học của kết quả mới. Tất cả so sánh dưới dùng đúng 1.497 dev_model, feature/backbone/cohort hiện tại và support64/lớp của năm seed11/23/37/53/71; không mở test.

### Zero-shot: weighting là phần có ích, không phải quay lại nguyên code cũ

Đã đánh giá 24 control gồm bank hiện tại mean/unit và bank cũ tham chiếu. Trong 24 control có 21 control ban đầu cùng ba raw-weighted follow-up để tách weighting khỏi softmax; không mô tả tất cả là preregistered từ đầu.

| Scorer dùng bank hiện tại, unit class prototype | Macro-F1 dev (%) |
|---|---:|
| Chỉ ảnh | 43,08 |
| Raw cosine VT 50/50 | 40,59 |
| Probability fusion scale10/10, 50/50 | 40,66 |
| Probability fusion scale10/10, 75/25 | 45,07 |
| Chép scale100/25, 75/25 từ cũ | 43,42 |
| **Raw cosine VT 75/25** | **45,23** |

Do đó không có cơ sở nói softmax/scale cũ tự khắc phục bài toán. Với cùng score unit prototype, đổi weighting mới là yếu tố tạo mức tăng đáng chú ý; raw cosine đơn giản còn nhỉnh hơn probability fusion. Đây là đối chứng trước đây còn thiếu, không phải phát hiện dataset hoặc checkpoint bị sai.

Ứng viên `weighted_vt` dùng z=0,75*(v·p_image)+0,25*(t·p_title), không có relation heuristic, StatA, optimizer, hoặc nhãn support. Hệ số này là lựa chọn fusion cố định, không phải xác suất modality đúng cho từng mẫu. Cấu hình version mới `configs/fakeddit_v3/zeroshot_v4_candidate.json` đã chạy qua CLI `score-study`; old v1/v2/v3 không ghi đè. Score là cosine chưa calibration.

Đánh đổi phải công bố: so với VT50/50, recall True giảm52,21→31,33%, Satire tăng15,20→30,40%, False Connection24,90→24,50%, Imposter34,80→61,60%, Manipulated50,80→58,00%, Misleading66,67→61,45%. Macro-F1 và Balanced Accuracy tăng nhưng không tốt hơn ở mọi lớp; chưa tự khóa/promote hoặc gọi điểm cao là đáng tin cậy. Cần review policy/calibration riêng, không hứa calibration sửa được nhãn sai.

### Few-shot: linear probe mạnh hơn, không tăng backbone

Đã fit90 head: ba feature control × sáu C∈{0,01;0,1;1;10;100;1000} × năm seed. Solver L-BFGS, L2, max_iter2000, tol1e-6; ConvergenceWarning là lỗi, không tăng vòng lặp hoặc thay mẫu ngầm. [Tài liệu scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) xác nhận L-BFGS tối ưu multinomial cho ≥3 lớp. Class weights balanced bằng1 khi mỗi lớp support có64 mẫu; không chuyển chính sách192Real/192Fake từ thử nghiệm nhị phân cũ sang sáu lớp.

| Phương án | Macro-F1 mean ± std (%) |
|---|---:|
| Fixed VTR ban đầu, AdamW | 72,09 ± 1,21 |
| Center VTR linear, AdamW | 73,27 ± 0,79 |
| L-BFGS VT unit, C100 | 70,72 ± 0,73 |
| **L-BFGS VTR raw, C100** | **74,13 ± 0,80** |
| L-BFGS VTR unit, C1000 | 73,99 ± 0,87 |

VTR raw tăng2,04 điểm so với fixed ban đầu và0,86 điểm so với centered candidate; tăng ở cả năm seed đối với cả hai mốc. So với fixed, recall True+6,51, Satire+0,80, False Connection−1,69, Imposter+6,48, Manipulated0,00, Misleading+0,24 điểm. So với centered, gain0,86 chưa vượt mốc1 điểm nếu coi centered là baseline nâng cấp mới; không tuyên bố ưu thế đã xác nhận thống kê hoặc tự bỏ tiêu chí sau khi thấy số.

Đã xuất `artifacts/fakeddit_v3/classifiers/lbfgs_vtr_v1/` thành format ba nhánh fixed hiện tại, không cần sklearn khi serving. Dự đoán giữ nguyên trên7.485 lượt (5×1.497); sai khác logit float32 lớn nhất dưới1e-5. Default seed11 là seed đầu đã chốt, không phải seed tốt nhất. Đây là ứng viên dev, chưa có calibration/evidence audit riêng.

Code `tools/try_legacy_adjustments.py`; optional extra `research` pin scikit-learn1.9.1, không thêm vào dependencies inference. Các score/coefficients/config/support lưu gọn, replay đủ24 control zero-shot và90 lượt few-shot. Audit `artifacts/fakeddit_v3/result_audits/legacy_adjustments_v1/`; kết quả ứng viên zero-shot dùng đúng method/version tại `results/zero_shot/weighted_vt/dev_n1497/20261201_legacy_adjustment_v4/`. Chưa upload code hoặc gửi job mới; launcher Kaggle cũ không tự trở thành bản v4.

35 kiểm thử liên quan đạt, Ruff và diff check đạt. Không có bằng chứng để quy kết riêng checkpoint hay dữ liệu sai từ lượt này: cùng feature nhưng thay weighting hoặc cách fit head đã thay đổi chất lượng. Các cải thiện được giới hạn là dev exploratory, chưa phải kết quả test độc lập.
