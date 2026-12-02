# Solution tập trung vào quan hệ ảnh–tiêu đề

**Cập nhật01/12:** [ứng viên ba nhánh76,19%](SEMANTIC_COVARIANCE_METHOD.md) đã export/calibration/smoke local; cải thiện classification từ prior mô tả và thống kê support. Audit dùng relation có kết quả nhưng chưa xác nhận hiểu quan hệ ngữ nghĩa. Không thay các pilot grounding chưa đạt bên dưới thành kết quả giải thích thành công.

Mục tiêu được người dùng làm rõ: khai thác quan hệ của **cặp đầu vào** để hỗ trợ phân loại sáu lớp, không chỉ cộng hai bộ điểm độc lập. Giữ MetaCLIP2 Worldwide đóng băng, đúng tokenizer, tiêu đề gốc đa ngôn ngữ, cohort/support/seed hiện tại, không OCR hay mô hình sinh giải thích trong inference. Đây là hướng nghiên cứu có sản phẩm kiểm chứng, chưa là phương pháp mới/SOTA được xác nhận.

## Chuyển việc xem ảnh thành các bước kiểm tra được

Không dùng một dấu vết suy luận nội bộ làm dữ liệu. Dùng các nhận xét ngắn, quan sát được và có nguồn:

1. Ảnh cho thấy đối tượng, hoạt động hoặc dạng trình bày nào? Dấu hiệu chỉnh sửa không đồng nghĩa vùng giả mạo đã xác thực.
2. Tiêu đề nêu điều gì: đối tượng/hành động, phủ định, tên riêng, liên tưởng hoặc phát biểu cần kiểm chứng ngoài ảnh?
3. Có hỗ trợ theo nghĩa đen, liên tưởng không theo nghĩa đen, thiếu hỗ trợ trực tiếp, hay chưa đủ ngữ cảnh? Đây là thuộc tính quan hệ, **không phải** mapping mới của sáu nhãn.
4. Kết hợp bằng chứng ảnh, tiêu đề và tương tác để phân loại; báo riêng confidence và chất lượng bằng chứng. Không đồng nhất không khớp với Fake hoặc khớp với True.

Đã xem sáu ảnh nguồn và lưu observation cards tại `artifacts/fakeddit_v3/manual_audits/relation_observations_v1/cards.json`. Các card do assistant ghi, đã có tiếp xúc với nhãn trước đây, chưa được rà soát độc lập; không là ground truth và không được dùng để học hoặc sửa nhãn.

Ví dụ: ảnh có người cầm bagel hỗ trợ vật thể “bagel”, nhưng không tự giải thích liên tưởng Caligula. Ảnh mèo trong tin tức không xác minh số lượng mèo được cứu. Ảnh đường hầm đá có thể tương thích tiêu đề dù nhãn nguồn thuộc nhóm khác. Không được dùng nhãn Fakeddit thay cho nhãn đúng/sai của quan hệ ngữ nghĩa.

## Kiểm tra có dùng quan hệ thật sự không

Với hai cặp (v_i,t_i), (v_j,t_j), tính raw score ở bốn tổ hợp và:

`D = f(v_i,t_i) - f(v_i,t_j) - f(v_j,t_i) + f(v_j,t_j)`.

Nếu f=a(v)+b(t), D bằng0 dù hệ thống nhận cả hai input. Không dùng posterior sau softmax để suy ngược khả năng tương tác. Phải kiểm cả `D_c-D_q` hoặc D sau trừ mean qua lớp: một scalar cosine ảnh–tiêu đề cộng đều vào sáu logit có thể tạo D khác0 nhưng **không đổi nhãn**.

Code `relations.py` có control additive, tương tác tích, và joint scalar chung qua các lớp. `tools/audit_relations.py` dùng năm hoán vị không trùng group, cùng1.497 dev_model. Không gán Fake cho cặp đổi, không tính accuracy sáu lớp của cặp đổi bằng nhãn cũ.

Kết quả audit hiện tại:

- Zero-shot weighted VT45,23% có D ở mức sai số float, đúng là baseline additive chưa có nhánh quan hệ.
- VT linear few-shot cũng có D gần0.
- VTR few-shot74,13% có tương tác trong raw logits/margin. Hoán vị riêng feature R, giữ ảnh/tiêu đề gốc, làm Macro-F1 trung bình giảm còn67,22%. Xóa phần đóng góp R nhưng giữ intercept còn50,22%; đây là ablation nội bộ không retrain và có thể ra ngoài phân bố, không phải baseline công bằng hoặc chứng minh nhân quả.
- Những phép đo này xác nhận mô hình sử dụng tương tác thống kê. Chưa chứng minh rằng nó hiểu quan hệ ngữ nghĩa đúng; cần challenge được rà soát riêng.

Artifact audit có raw score và permutation để replay: `artifacts/fakeddit_v3/diagnostics/pair_interaction_v2/`.

## Nhánh zero-shot phụ thuộc cặp: prototype đã thử

Nhánh quan hệ cũ so r(image,title) với r(text,text) không có bảo đảm chuyển miền. Prototype mới dùng **cùng cặp ảnh–tiêu đề đang dự đoán**:

`h_c(t) = E_text(template_c chứa nguyên tiêu đề)`

`q_c(v,t) = cosine(v,h_c(t)) - cosine(v,h_c(rỗng))`.

Sáu template theo sáu điều kiện quan hệ/style của taxonomy, không dùng nhãn thật của mẫu. Blank control loại phần cue cố định theo lớp; đây là giả thuyết thiết kế của dự án. q là affinity có điều kiện, không phải kết luận ảnh thật/giả, bot hay xác minh sự kiện.

Fusion pilot ấn định trước: `z=0,75*(0,75*z_image+0,25*z_title)+0,25*q`. Không học gate hoặc tuning weight bằng sáu mẫu. Input giữ nguyên; nếu template vượt context phải fail rõ trong pilot, không truncation. Full study sau này phải khai báo fallback toàn nhánh cho mẫu overflow, giữ nguyên mẫu/quota và báo coverage; không để chỉ một số lớp có feature hợp lệ.

Đã encode42 chuỗi (36 conditioned+6 blank), dùng lại image/title feature của sáu mẫu đã chọn trước. Tương tác raw xuất hiện, nhưng sáu dự đoán gốc chưa đổi; phần lớn biến động là thành phần chung giữa các lớp. Không lấy việc D khác0 làm bằng chứng cải thiện classification hoặc hiểu ngữ nghĩa. Artifact `artifacts/fakeddit_v3/diagnostics/conditioned_relation_pilot_v1/`; accuracy/semantic accuracy để null, evidence_status insufficient.

Đã chạy đối chứng local: bốn crop grid2×2 mỗi ảnh, tổng24 crop qua đúng encoder; dùng lại42 text embeddings. Lấy affinity residual tốt nhất theo vùng cho từng conditioned title/class, rồi trung bình global/local với tỷ lệ1/2 đã chốt. Sáu dự đoán vẫn chưa đổi. Tỷ phần năng lượng D phân biệt lớp chỉ khoảng0,014 ở cả global/local trên pilot này; đây không phải semantic accuracy. Không phải object detection, segmentation, tái lập ComCLIP hay định vị giả mạo. Cấu hình `relation_local_pilot_v1.json`, artifact `diagnostics/local_conditioned_relation_pilot_v1/`; không tự chọn hệ số tốt nhất sau khi xem nhãn.

Replay đã kiểm55 batch four-pair và41 lượt metric từ raw scores, đồng thời dựng lại global/local affinity từ embeddings đã lưu. Biên bản: `artifacts/fakeddit_v3/result_audits/relation_solution_v1/review.json`. Chưa có cải thiện Macro-F1 mới từ hai pilot.

Đã chuẩn bị packet30 cặp để rà soát quan hệ riêng (18 cặp nguồn,12 cặp hoán đổi;18 ảnh dev_model), tại `artifacts/fakeddit_v3/annotation_packets/relation_review_v1/`. Packet ẩn nhãn Fakeddit, dự đoán và nguồn gốc cặp; mapping audit để riêng. Annotation còn trống, chưa là ground truth hoặc dữ liệu huấn luyện. Không coi cặp nguồn luôn khớp hoặc cặp hoán đổi luôn sai. Đây là bước chuẩn bị cho semantic validation, chưa phải kết quả đánh giá.

## Pilot vùng–cụm đã thực thi

Đã xem18 ảnh qua ba contact sheet và ghi nhận xét cho đủ30 cặp vào `manual_audits/relation_review_v1/observations.json`. Đây là **một lượt rà soát sơ bộ của assistant**, đã có tiếp xúc dữ liệu/nhãn trước đây, không phải annotation độc lập hoặc gold. Packet gốc còn nguyên và chưa được điền bằng các nhận xét sơ bộ này. Chi tiết nhỏ không rõ ở ảnh thu nhỏ giữ uncertain; không suy chủng tộc/danh tính từ khuôn mặt. Không dùng nhận xét để huấn luyện hoặc sửa nhãn Fakeddit.

Code `reviewed_phrases` nhận offset Unicode được rà soát tường minh, từ chối span chồng lấn, vượt biên hoặc cắt tên riêng/phủ định được bảo vệ. Không tự nhận diện NER/phủ định đa ngôn ngữ. Giữ tiêu đề gốc đầy đủ trong nhánh title và conditioned prompts; các cụm không thay thế tiêu đề. Mẫu ngôn ngữ khác cần span được rà soát hoặc trả chưa tính grounding, không âm thầm tách từ kiểu tiếng Anh.

Đã encode15 cụm từ sáu mẫu pilot và dùng lại24 vector vùng đã khóa. Với mỗi cặp: `A[k,p]=cos(region_k,phrase_p)`; chọn vùng có affinity cao nhất cho mỗi cụm, rồi pool residual conditioned-class score trên những vùng đó. Sáu lớp dùng cùng vùng được chọn, không chọn vùng riêng bằng nhãn thật. Giữ tỷ lệ global/local1/2 và relation weight1/4 đã khai báo. Lưu ma trận A, sáu thống kê pooling, offset, box trên ảnh gốc, cosine local/global, raw scores và permutation. Không có gate mới được học, không thêm backbone.

Kết quả: sáu dự đoán gốc **không đổi**; không công bố F1/semantic accuracy cho pilot. Thời gian lượt chạy CPU khoảng92,04 giây, gồm khởi tạo model; không coi đây là benchmark inference. Replay36 ma trận cặp và fusion khớp; đã thêm năm control chọn vùng ngẫu nhiên với cùng số cụm, cho phép lặp vùng giống pooling thật. Control và cặp hoán đổi không được cấp nhãn Fake.

Một hạn chế quan sát được: cụm `everything bagel` đạt cosine toàn ảnh khoảng0,242 nhưng vùng grid tốt nhất chỉ0,158. Grid có thể cắt vật thể/ngữ cảnh, nên không được mặc định local tốt hơn global. Cần đối chứng đa kích thước/có toàn ảnh và kiểm tra vùng do người rà soát trước khi mở rộng. Chưa promote pilot vào classifier chính; chưa chạy few-shot với feature vùng–cụm, calibration mới hoặc test.

Artifact: `diagnostics/phrase_grounding_pilot_v1/`; replay/control: `result_audits/phrase_grounding_v1/` (cùng dưới `artifacts/fakeddit_v3/`). Chạy lại với output mới, không ghi đè:

```bash
.venv/bin/python tools/pilot_phrase_grounding.py \
  --global-source artifacts/fakeddit_v3/diagnostics/conditioned_relation_pilot_v1 \
  --local-source artifacts/fakeddit_v3/diagnostics/local_conditioned_relation_pilot_v1 \
  --config configs/fakeddit_v3/relation_phrase_pilot_v1.json \
  --output artifacts/fakeddit_v3/diagnostics/phrase_grounding_pilot_replay
```

Để kiểm tra artifact đã có mà không tải model/encode lại, dùng `tools/review_phrase_grounding.py` với `--pilot`, `--global-source`, `--local-source` tương ứng và `--output` mới. Runner từ chối sai checksum, fingerprint nguồn, cohort, thứ tự ID/region, văn bản hoặc ngân sách. Context vượt giới hạn bị encoder từ chối, không cắt ngầm.

## Hướng triển khai chính cần kiểm chứng

```mermaid
flowchart LR
    I[Ảnh] --> EI[MetaCLIP2 image encoder đóng băng]
    T[Tiêu đề gốc] --> ET[Tokenizer + text encoder tương ứng]
    EI --> V[Feature ảnh]
    ET --> U[Feature tiêu đề]
    V --> HI[Head ảnh]
    U --> HT[Head tiêu đề]
    V --> R[Đối chiếu cặp: global và vùng/cụm]
    U --> R
    R --> HR[Head hoặc score quan hệ]
    HI --> F[Kết hợp bằng chứng]
    HT --> F
    HR --> F
    F --> Y[Sáu lớp; Real/Fake suy ra]
    F --> E[Can thiệp cố định lớp + random control]
    Y --> O[Confidence và evidence_status độc lập]
    E --> O
```

Đây là kiến trúc đích, không phải toàn bộ đã triển khai/kiểm chứng. Hiện có global encoder/cache, ba nhánh few-shot, audit tương tác, conditional matching và vùng–cụm pilot, cùng evidence interventions. Grounding tự động đa ngôn ngữ và semantic validation độc lập chưa hoàn tất.

Hướng ưu tiên là feature quan hệ **có grounding**: vùng ảnh qua cùng backbone; cụm tiêu đề giữ offset, tên riêng và phủ định; ma trận đối chiếu vùng–cụm, coverage/độ phân biệt và điều kiện cần thông tin ngoài ảnh. Không đổi label của mẫu vì cosine thấp, không lọc cohort theo mức khớp, không cho rằng mọi pair nguồn là positive match hoặc mọi swap là negative/Fake.

- Zero-shot: class-conditioned matching có cue quan hệ và đối chứng, không học từ support. Nếu cue không phân biệt lớp hoặc không đúng trên challenge thì không promote chỉ vì có tương tác số học.
- Few-shot: học cách dùng feature quan hệ và nội dung từ support train; giữ cùng quota/seeds. Không học từ nhãn dev/test. Cần công bố mọi supervision phụ nếu thêm annotation quan hệ cho support; cùng ID nhưng thêm nhãn không phải cùng ngân sách thông tin.
- Giải thích: đóng góp nhánh + xóa cụm/che vùng/can thiệp đồng thời, target/rival giữ cố định, chạy lại toàn classifier. Câu chữ template chỉ mô tả kết quả tính toán; không tự bịa ảnh chứa đối tượng hoặc vùng chỉnh sửa chưa kiểm chứng.

## Điều kiện để gọi là solution đúng mục tiêu

1. Chất lượng sáu lớp: đối chứng cùng cohort/support/seed, per-class tradeoff và chi phí; không chọn seed tốt nhất.
2. Sử dụng cặp: null controls gần0; classifier có class-discriminative/margin interaction, không chỉ shared score shift.
3. Đúng ngữ nghĩa: challenge có relation annotations riêng được rà soát, control ảnh-only/title-only, giữ phủ định/tên riêng và nhóm thống kê. Fakeddit labels hoặc swap tự động không thay thế ground truth này.
4. Giải thích trung thực: vượt random control, ổn định qua cách che, không coi vùng ảnh hưởng là vùng giả mạo; insufficient khi chưa đủ audit.

Hiện few-shot đạt mức sử dụng tương tác thống kê; semantic quality vẫn chưa được xác nhận. Zero45,23% chỉ là baseline. Không tự chuyển pilot conditional/local thành solution đã đạt hoặc dùng lại calibration/evidence của classifier khác.

## Cơ sở tham khảo và giới hạn chuyển thể

[ARO/NegCLIP, ICLR2023](https://arxiv.org/abs/2210.01936) chỉ ra các hạn chế về thuộc tính/quan hệ/thứ tự ở VLM; đây là lý do phải kiểm tra compositionality, không phải bằng chứng mọi lỗi của MetaCLIP2 hiện tại do backbone. Không fine-tune encoder theo NegCLIP.

[ComCLIP, NAACL2024](https://aclanthology.org/2024.naacl-long.370/) nghiên cứu matching thành phần ảnh–text; lấy cảm hứng grounding, không tuyên bố local crop/template pilot là tái lập phương pháp nguyên bản hoặc kết quả Fakeddit của bài.

[SugarCrepe, NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/63461de0b4cb760fc498e85b18a7fe81-Abstract-Datasets_and_Benchmarks.html) cảnh báo benchmark có thể bị khai thác bằng bias text-only. Vì vậy cặp đổi trong audit chỉ là can thiệp, không tự cấp nhãn đúng/sai hay Fake. Không tải/thêm các dataset này vào cohort chính.
