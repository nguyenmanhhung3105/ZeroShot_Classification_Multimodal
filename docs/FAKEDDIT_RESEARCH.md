# Nghiên cứu dùng Fakeddit và quyết định cho dự án

## Đối chiếu độ phù hợp trước khi chuyển phương pháp —01/12/2026

**Phạm vi cập nhật:** [task2-way và6-way độc lập](TWO_TASKS.md); các giới hạn so sánh nhị phân với sáu lớp vẫn giữ, nhưng không có nghĩa dự án chỉ được chạy6-way. Trong từng task đều tách zero-shot/few-shot.

Rà lại nguồn chính sau yêu cầu của người dùng: không chọn kiến trúc chỉ vì metric cao. Với mỗi bài, phải ghi task/định nghĩa nhãn, cohort/split/phân bố, input, số nhãn học, frozen/fine-tune, metric và supervision phụ. Chưa có đủ điều kiện thì không coi là so sánh ngang.

| Nguồn và điều kiện thật | Phần phù hợp | Phần không chuyển nguyên xi |
|---|---|---|
| [Fakeddit gốc, bảng4 và mục3.3/5](https://arxiv.org/html/1911.03854v2): sáu lớp, supervised, nhãn từ cộng đồng nguồn; BERT+ResNet maximum fusion đạt85,88% Accuracy | Giữ taxonomy nguồn; đối chứng fusion và phân tích lỗi theo lớp | Điểm đó không thuộc384 support. Imposter là nội dung bot; Satire/pareidolia không thể quy hết về cosine thấp hoặc nội dung bịa theo nghĩa chung |
| [Multimodal Fake News Detection, mục4.2](https://arxiv.org/html/2112.04831v1): CNN ảnh/text supervised, dữ liệu lệch lớp,87% Accuracy | Đo lợi ích ảnh/text từng lớp | Bài nói micro/macro chỉ gộp năm lớp fake, loại True; dòng macro F1=0,72 không phải Macro-F1 sáu lớp của dự án. Cần giữ khác biệt cả phiên bản bài/bảng |
| [PLOS ONE2025, Experiments](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0324394): frozen CLIP+linear head,8.000 train/3.502 đánh giá ngẫu nhiên,81,32% Accuracy nhị phân | Frozen backbone+head nhỏ là đối chứng gần nhất về cơ chế | Khác split/cohort, hai lớp và ngân sách; phần LoRA của bài thay điều kiện frozen. Không dùng81,32% làm chuẩn few-shot sáu lớp |
| [VERITE2024, mục3.1/4](https://link.springer.com/article/10.1007/s13735-023-00312-6): benchmark True/OOC/Miscaptioned, modality balancing; có rà300 cặp Fakeddit | Đánh giá ngữ nghĩa quan hệ riêng, chống shortcut một modality | Không đổi sáu nhãn thành nhãn khớp/không khớp. Không áp tỷ lệ từ300 mẫu của họ lên cohort min5; không tự thêm dataset/supervision |
| [CAFE nguyên bản](https://doi.org/10.1145/3485447.3511968): ambiguity/alignment/fusion học có giám sát trên Twitter/Weibo | Giả thuyết fusion nên xét tín hiệu và quan hệ | Không có xác nhận few-shot Fakeddit từ bài gốc; gate dự án chưa thắng nên không giữ chỉ vì tên phương pháp |

**Phán đoán cho dữ liệu hiện tại:** có hai đích phải đo riêng: phân loại taxonomy Fakeddit và kiểm chứng quan hệ ngữ nghĩa ảnh–tiêu đề. Dự đoán đúng nhãn nguồn không tự chứng minh cặp sai ngữ cảnh; nhận xét thủ công của assistant cũng không được thay nhãn chuẩn. Cần giữ nhánh nội dung cho dấu hiệu đơn phương thức, nhánh quan hệ cho tương tác, và không ép mọi lỗi qua một tầng mismatch→Fake. Đây là suy luận thiết kế từ nguồn và chẩn đoán nội bộ, không kết luận toàn bộ lỗi do dữ liệu.

Đã kiểm chứng hướng phù hợp ngân sách: [prior mô tả + covariance co trên cùng support](SEMANTIC_COVARIANCE_METHOD.md), giữ head nhỏ/một backbone,76,19±0,78% dev. Đã thử và không promote prompt rewrite, bộ sửa phân vân, hai tầng, support memory hoặc đổi backbone pilot khi chưa hơn mốc tương ứng. Các kết quả chọn bằng dev không xác nhận độc lập. Phần thiếu cho đúng trọng tâm quan hệ là challenge có annotation độc lập và evidence hơn random control; chưa được lấp bằng số classification cao hơn.

---

**Cập nhật01/12:** [đối chiếu metric và ba vòng head mới](HEAD_RESEARCH_REVIEW.md) phân biệt85,88% Accuracy sáu lớp,87% Accuracy/Macro-F1=72% theo bảng và các kết quả92% nhị phân. Thử hai tầng đã được người dùng cho phép như thí nghiệm riêng; chưa hơn64-shot hiện tại. Đường cong support và đối chứng2.999 train đã thực thi, không kế thừa ngân sách bài báo. Các ghi chú chưa chạy ở phần cũ bên dưới là lịch sử ngày30/11.

Rà nguồn ngày 2026-11-30. Đây là đối chiếu phương pháp từ bài gốc, không phải tái lập kết quả. Không dùng điểm của các bài làm mục tiêu cam kết cho cohort min5 hiện tại.

## Những công trình đã kiểm tra

| Công trình | Fakeddit được dùng làm gì? | Phương pháp và chế độ học | Bài học cho dự án |
|---|---|---|---|
| Nakamura, Levy, Wang — [Fakeddit, LREC 2020](https://aclanthology.org/2020.lrec-1.755/) · [toàn văn](https://arxiv.org/html/1911.03854v2) | Phân loại 2/3/6 lớp; xây benchmark với nhãn distant supervision | BERT/InferSent cho văn bản, CNN cho ảnh; học classifier và so sánh cách fusion. Supervised. | Nhãn sáu lớp có nguồn gốc và quy tắc riêng; cosine ảnh–tiêu đề không thay thế bộ phân loại các nhãn này. |
| Segura-Bedmar, Alonso-Bartolome — [Multimodal Fake News Detection, Information 2022](https://www.mdpi.com/2078-2489/13/6/284) · [toàn văn preprint](https://arxiv.org/html/2112.04831v1) | Phân loại sáu lớp Fakeddit | So sánh CNN/BiLSTM/BERT cho text; mô hình đa phương thức nối đặc trưng ảnh và text rồi học lớp phân loại. Supervised. | Cần đối chứng ảnh, tiêu đề và nối đặc trưng; multimodal không bảo đảm tốt hơn ở mọi lớp. |
| [An image and text-based fake news detection with transfer learning, PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0324394) | Phân loại Real/Fake trên tập con Fakeddit | Một thí nghiệm đóng băng CLIP, nối đặc trưng ảnh và tiêu đề, học một lớp tuyến tính. 8.000 mẫu train, 3.502 mẫu đánh giá; Accuracy 81,32%. Bài còn thử LoRA và các cấu hình khác. | Thí nghiệm linear probing gần phạm vi hiện tại nhất về hạ tầng, nhưng vẫn học bằng nhãn; không phải zero-shot hay pilot 64 mẫu/lớp. Chỉ tham khảo phần backbone đóng băng + head nhỏ. |
| Papadopoulos và cộng sự — [VERITE, IJMIR 2024](https://link.springer.com/article/10.1007/s13735-023-00312-6) | Dùng Fakeddit trong so sánh dữ liệu huấn luyện; lấy tiêu đề gây hiểu nhầm để tạo cặp CHASMA với ảnh VisualNews | CLIP trích đặc trưng, classifier Transformer được huấn luyện; đánh giá khả năng xác minh cặp ảnh–text và thiên lệch đơn phương thức | Fakeddit chứa mẫu mà một đầu vào đã mang dấu hiệu nhãn, cùng meme và nội dung hài. Điểm ảnh-only cao hơn không đủ kết luận mô hình hiểu quan hệ tốt hơn. |

VERITE có đánh giá thủ công 300 cặp Fakeddit; chính tác giả gọi đó là ước lượng. Không áp tỷ lệ của đánh giá đó lên toàn bộ Fakeddit hoặc cohort của dự án. Không thêm VisualNews/VERITE/CHASMA vào dữ liệu chính.

## Phân biệt với các tham chiếu đang dùng

- CAFE là cảm hứng cho fusion thích nghi có học; không được gọi gate dự án là tái lập CAFE hoặc xem entropy thấp là độ tin cậy modality đã được chứng minh. Không xếp CAFE vào bảng công trình Fakeddit ở trên.
- RISE là tham chiếu giải thích ảnh sau dự đoán; không phải thuật toán sửa nhãn hoặc tự tăng Accuracy. Lưới che hiện tại phải gọi là occlusion.
- DCLIP/WaffleCLIP là tham chiếu phân loại bằng prompt. Việc đưa prompt cũ sang Fakeddit là chuyển thể của dự án, không trở thành kết quả Fakeddit của bài gốc.
- Không khẳng định mọi nghiên cứu Fakeddit đều supervised. Trong các nguồn đã kiểm tra ở đây, chưa có bằng chứng cho thấy công thức quan hệ zero-shot hiện tại được xác thực cho sáu lớp Fakeddit.

## Hướng triển khai hợp lý trong phạm vi đã chốt

1. Giữ zero-shot sáu lớp là giai đoạn đầu: prototype chuẩn hóa cho ảnh và tiêu đề, đối chứng fusion cố định. Không dùng nhãn support để học rồi gọi là zero-shot. Giữ kết quả thấp và phân tích lỗi trung thực.
2. Loại quan hệ/gate heuristic khỏi ứng viên zero-shot chính: đặc trưng `abs(v-t)`, tích và cosine chưa có ánh xạ đã học sang sáu nhãn. Không mặc định không khớp = Fake. Đây là kết luận thiết kế dựa trên cả giới hạn công thức và đối chứng dev đã chạy, không phải định lý mọi quan hệ đều vô ích.
3. Few-shot là thí nghiệm tiếp theo: backbone/tokenizer giữ nguyên; học head nhỏ với support mới 64/lớp, năm seed. Chạy image, title, concat VT trước; sau đó so concat VTR, fusion cố định, gate và control số tham số trên cùng support/dev.
4. Chỉ giữ gate nếu Macro-F1 dev cải thiện ổn định qua seed, đánh đổi recall theo lớp và chi phí chấp nhận được. Không có cải thiện thì chọn head đơn giản. Chưa có kết quả few-shot mới để kết luận.
5. Real/Fake tiếp tục suy ra từ argmax sáu lớp. Một thí nghiệm học trực tiếp binary phải mang tên protocol riêng; không so như cùng mục tiêu với binary suy ra.
6. Giữ test đóng, dùng calibration riêng, không thay nhãn hoặc loại mẫu vì classifier đoán sai. Không tăng dữ liệu chỉ để đẩy Accuracy.

## Liên hệ với kiểm thử dự án

Kết quả nội bộ và giới hạn xem [chẩn đoán zero-shot](ZEROSHOT_DIAGNOSIS.md). Các điểm Accuracy từ bài báo không so trực tiếp với Macro-F1 của dev min5 cân bằng: khác lớp, phân bố, split, backbone, lượng nhãn và ngân sách chọn mô hình. Nghiên cứu này không tải dữ liệu, huấn luyện, gửi job hoặc mở test.

Rà cấu hình còn thấy `tools/prepare_kaggle.py` chỉ nhận revision v1/v2, còn launcher mặc định trỏ setup v2. Vì vậy chưa được xem bundle cũ là bản v3; cần sửa/kiểm thử đóng gói trước lượt cloud mới. Đây là vấn đề đồng bộ triển khai, tách biệt nguyên nhân chất lượng dự đoán.

## CLIP cho tin tức, meme và quan hệ không tường minh — rà ngày 02/12/2026

**Cập nhật thực thi:** đã thử feature adapter/cosine trên đủ hai task và năm seed; không vượt baseline. [Kết quả, đối chứng và audit](NEW_DIRECTION_REVIEW.md#chuyển-thể-feature-adapter-và-cosine-head--adapter_cosine_v1). Các mô tả “chưa thực thi” bên dưới ghi trạng thái lúc đề xuất, không phải tình trạng hiện tại của ứng viên adapter.

Phần này là sản phẩm nghiên cứu phương pháp, **chưa triển khai hoặc chạy ứng viên mới**. Các nhận định ở phần ngày30/11 rằng few-shot chưa chạy là lịch sử; tình trạng hiện tại theo [review thực nghiệm](NEW_DIRECTION_REVIEW.md). Hai task trực tiếp2-way/6-way độc lập vẫn giữ. Không đưa dataset, nhãn phụ hoặc backbone của bài khác vào phạm vi chính.

### Công trình gần bài toán và điều kiện chuyển thể

| Công trình | Dữ liệu, nhiệm vụ và chế độ học | Cơ chế đáng học / giới hạn |
|---|---|---|
| [FND-CLIP](https://arxiv.org/abs/2205.14304) | Weibo, PolitiFact, GossipCop; phát hiện tin giả có giám sát | Ba nguồn image/text/fusion, độ tương đồng điều tiết fusion, attention kết hợp. Không phải Fakeddit hoặc zero-shot; kiến trúc thêm BERT/ResNet ngoài CLIP, không sao chép vào main một backbone. Cosine không phải xác suất tin thật. |
| [SAMPLE](https://arxiv.org/html/2304.04187v3) | PolitiFact/GossipCop, có few-shot và data-rich | Prompt learning, verbalizer có học, CLIP similarity hỗ trợ RoBERTa. Khác prompt mô tả tĩnh DCLIP/Waffle. Có thêm backbone và quy trình split/seed khác; không dùng số liệu để so ngang hoặc chép cách chọn ảnh theo cosine. |
| [Hate-CLIPper](https://aclanthology.org/2022.nlp4pi-1.20/) · [code tác giả](https://github.com/gokulkarthik/hateclipper) | Hateful Memes, Propaganda Memes, Tamil Memes; học bằng nhãn | Hai đầu vào riêng có thể vô hại nhưng phối hợp mới mang ý nghĩa: gần vấn đề quan hệ không tường minh. Mapping đặc trưng rồi tương tác product/outer-product. Hate/propaganda không phải sáu nhãn Fakeddit. |
| [MemeCLIP, EMNLP2024](https://aclanthology.org/2024.emnlp-main.959/) · [code tác giả](https://github.com/SiddhantBikram/MemeCLIP) | PrideMM, HarMeme; classification có giám sát trên meme | Frozen CLIP, mapping và residual feature adapter riêng, tích hai feature, cosine classifier và semantic initialization. Là hướng thích nghi task, không phải bộ prompt zero-shot hay bằng chứng64-shot Fakeddit sẽ tăng điểm. |
| [MMSD2.0 / Multi-view CLIP, Findings ACL2023](https://aclanthology.org/2023.findings-acl.689/) · [code tác giả](https://github.com/JoeYing1019/MMSD2.0) | Twitter ảnh+text, châm biếm/không châm biếm; bộ dữ liệu sửa cue và annotation | Ba view ảnh/text/tương tác; đây là cấu trúc gần yêu cầu dự án nhất. Sarcasm không đồng nghĩa Fake, và Satire Fakeddit không đồng nhất nhãn sarcasm. Cấu hình tác giả fine-tune CLIP, không phải frozen hoặc zero-shot. |
| [NewsCLIPpings, EMNLP2021](https://arxiv.org/html/2104.05893v2) · [training code](https://github.com/g-luo/news_clippings_training) | Tin tức thật bị ghép ảnh sai ngữ cảnh; hard negatives, binary classification | Học phân biệt sai thực thể/sự kiện, thay vì chỉ ghép ngẫu nhiên khác chủ đề. Bản merged có71.072 train; CLIP fine-tuned đạt60,23% Accuracy, không phải mọi bài CLIP đều80–90%. Không chuyển nhãn ghép sai thành taxonomy Fakeddit. |
| [VERITE / DT-Transformer](https://link.springer.com/article/10.1007/s13735-023-00312-6) · [code tác giả](https://github.com/stevejpapad/image-text-verification) | Benchmark1.000 cặp True/Miscaptioned/OOC, cân bằng modality; classifier học trên dữ liệu huấn luyện | Dùng frozen feature và tương tác Transformer; cân bằng để tránh một modality tiết lộ nhãn. Không phải zero-shot. Dữ liệu CHASMA tạo từ tiêu đề Fakeddit và ảnh khác không còn cùng mục tiêu nhãn sáu lớp. |
| [RED-DOT](https://arxiv.org/abs/2311.09939) và [MUSE/AITR, WACV2025](https://arxiv.org/abs/2407.13488) | OOC verification có học, thêm ảnh/văn bản bằng chứng truy hồi | Cho thấy phải kiểm chất lượng bằng chứng và shortcut. Có thông tin web ngoài cặp đầu vào; thuộc nhánh mở rộng riêng, không phải thay thế công bằng cho hệ chỉ nhận ảnh+tiêu đề. |

Chỉ xác nhận official repo khi liên kết được với tác giả/bài. FND-CLIP và SAMPLE ở lượt này mới xác minh bài, chưa xác nhận mã tác giả. Không gọi các mô tả của hai bài là kết quả tái lập code.

### Đối chiếu triển khai, không chỉ đọc sơ đồ

**Multi-view CLIP.** [model.py](https://github.com/JoeYing1019/MMSD2.0/blob/main/src/model.py) lấy pooled hidden cho hai classifier riêng; token text và patch ảnh qua projection rồi nối theo trục chuỗi, qua multimodal Transformer. Attention kết hợp CLS ảnh/EOS text sau tương tác. Ba CE loss cộng khi train; inference cộng ba softmax, **không phải gate ba trọng số theo mẫu như đề xuất của dự án**. [train.py](https://github.com/JoeYing1019/MMSD2.0/blob/main/src/train.py) đưa cả CLIP vào optimizer; [lệnh tác giả](https://github.com/JoeYing1019/MMSD2.0#train) dùng LR CLIP1e-6 và head5e-4. Phần BertLayer là layer mới từ cấu hình, không phải tải nguyên BERT pretrained. Code cố định50 patch/CLS và argmax EOS của OpenAI CLIP: không tương thích nguyên xi MetaCLIP2 Worldwide. Không chép truncation ngầm hoặc evaluate test mỗi lần dev tốt lên của runner đó.

**MemeCLIP.** [MemeCLIP.py](https://github.com/SiddhantBikram/MemeCLIP/blob/main/code/MemeCLIP.py) có adapter residual, feature normalization/product và classifier cosine; [models.py](https://github.com/SiddhantBikram/MemeCLIP/blob/main/code/models.py) định nghĩa cosine scale30. Semantic initialization còn nhân vector prompt với transpose visual projection: không được chuyển trọng số khởi tạo giữa hai không gian chỉ vì cùng dimension. Dự án hiện đã có semantic prior, nên riêng việc thêm tên “semantic initialization” không phải nâng cấp mới.

Có lỗi cụ thể trong snapshot code công khai được đọc: [main.py dòng32](https://github.com/SiddhantBikram/MemeCLIP/blob/main/code/main.py#L32) tạo `val_loader` từ `dataset_test`, dù đã tạo `dataset_val`. Phải sửa nếu chuyển thể; quan sát này **không đủ kết luận thí nghiệm công bố của tác giả dùng test để chọn model**. Source cũng tham chiếu `self.map_dim` trong adapter trước khi thấy phép gán thuộc tính đó ở initializer. Chưa chạy repo tác giả, không tuyên bố tái lập được. Không dùng runner đó trong dự án.

**Hate-CLIPper.** [engine.py](https://github.com/gokulkarthik/hateclipper/blob/main/engine.py) map pooled hidden trước CLIP projection, có các mode align/product, cross/outer-product và concat. Full outer-product768×768 rồi dense về768 riêng lớp đó đã khoảng453 triệu trọng số: không phù hợp support128/384 của mình. Học representation trước interaction là ý tưởng tham khảo, không phải lý do mở rộng head vô hạn.

**DT-Transformer.** [model.py](https://github.com/stevejpapad/image-text-verification/blob/master/model.py) đặt ảnh/text thành hai token, Transformer không positional encoding, mean pool rồi classifier. Đây là tương tác hai vector global có học, khác local token–patch attention. Thêm modality-type embedding hoặc giảm dimension là chuyển thể mới, không gọi tái lập nguyên bản.

**SAMPLE và NewsCLIPpings nhắc hai giới hạn quan trọng.** SAMPLE dùng nhãn để học prompt/verbalizer; không đưa vào bảng strict zero-shot. Bài dùng năm lần lặp nhưng bỏ max/min khi tổng hợp; dự án giữ mean/std đủ năm seed. NewsCLIPpings cho thấy retrieval tốt trước negative ngẫu nhiên không bảo đảm phát hiện cặp cùng chủ đề nhưng sai ngữ cảnh; AUC source-pair cao của mình chưa phải xác minh tin giả.

### Kết luận cho phương pháp hiện tại

Có cơ sở để nghiên cứu quan hệ ảnh–tiêu đề không tường minh bằng CLIP; không cần đổi đề bài thành ảnh và caption mô tả chính xác nhau. Nhưng phải phân biệt **đặc trưng pretrained có thông tin** với **hàm quyết định đúng taxonomy**. Các bài gần nhất học hàm này bằng nhãn hoặc bổ sung bằng chứng; chúng chưa cung cấp bằng chứng cho một công thức strict zero-shot đạt80–90% trên cohort hiện tại. Đây là nhận định trong tập nguồn đã rà, không khẳng định không tồn tại công trình khác.

Đối chiếu [những hướng đã chạy](NEW_DIRECTION_REVIEW.md): bilinear rank8, branch auxiliary loss, gate regularization, local token heads, source-pair auxiliary, projected class relation và prompt cũ đều đã thử. Không đóng gói lại raw `v*t` hoặc cosine→Fake rồi gọi đó là học từ paper mới. Few-shot tốt nhất hiện có76,19% Macro-F1 sáu lớp và72,96% binary; zero weightedVT45,23%/58,87%. Không trộn hai chế độ. Mốc full2999 train81,52% sáu lớp đã có trong [head review](HEAD_RESEARCH_REVIEW.md), là supervised reference một lần fit, không phải kết quả few-shot hoặc thí nghiệm mới của lượt đọc bài này.

### Đề xuất chuyển thể cụ thể, chưa thực thi

Ưu tiên **một** phép kiểm nhỏ từ MemeCLIP trước, không ghép tất cả paper: frozen MetaCLIP2 → residual feature adapter riêng ảnh/text → unit norm → ba nhánh nội dung ảnh, nội dung tiêu đề, interaction product → head cosine. Giai đoạn đầu fusion cố định; gate chỉ là ablation tiếp nếu có cải thiện. Đây là ứng viên **few-shot** của dự án, không phải MemeCLIP nguyên bản và không tự giải quyết nhánh zero-shot.

1. Giữ nguyên checkpoint/tokenizer/preprocessing và feature cache global đang có; hai adapter bottleneck rank8, đầu ra1024 với residual gần identity; không map1024→1024 dense đầy đủ. Relation dùng product sau adapter, không huấn luyện mục tiêu “cặp cùng post=Real”. Nhánh quan hệ học trọng số bằng support; không khởi tạo nó bằng vector prompt ở một không gian khác mà chưa kiểm phép ánh xạ.
2. Hai task chạy riêng: binary64Real+64Fake; six-way64 mỗi lớp; cùng ID/support năm seed11/23/37/53/71. Mỗi task so với baseline riêng. Chỉ support được backprop; dev_model chọn cấu hình, calibration riêng, test đóng. Chưa phát hành cấu hình runner vì kiến trúc này chưa được cài đặt/kiểm thử.
3. So baseline hiện tại, adapter-only không interaction, product sau adapter với linear/cosine head, và control ngang số tham số. Giữ cùng ngân sách chọn tham số. Lập bảng số tham số thực trước train; cosine head và thay representation phải có ablation riêng. Khác rank8 residual cũ ở chỗ thích nghi representation/cosine decision thay vì chỉ thêm logit lên base cố định; mức chồng lấn vẫn lớn, nên chưa thể gọi là giải pháp vượt trội.
4. Dùng screen nghiên cứu: tăng mean Macro-F1 ít nhất1 điểm %, thắng ít nhất4/5 support seed, không lớp nào giảm recall quá3 điểm %, chi phí được ghi; thêm bootstrap theo ID và báo bất định. Dev đã được xem qua nhiều lần, dù qua screen cũng chưa phải xác nhận độc lập. Thất bại thì giữ head đơn giản, không dò thêm hàng chục biến thể đến khi điểm đẹp.
5. Nếu bước global không chỉ ra lợi ích, chưa nhảy ngay sang Transformer lớn. Multi-view CLIP chỉ tạo giả thuyết tiếp theo: học token–patch interaction từ hidden states giữ nguyên mask/EOS. Cache local cũ là nhóm feature đã projected/pool, không phải bản sao hidden-state pipeline của paper; nhưng kết quả âm cũ vẫn phải đặt cạnh đối chứng này. Việc trích feature mới cần kế hoạch tài nguyên riêng.

Với **strict zero-shot**, giữ số thực nghiệm hiện tại và ưu tiên challenge quan hệ được rà soát độc lập (cùng chủ đề/sai sự kiện/phủ định/châm biếm), audit descriptor theo dấu hiệu quan sát được, đối chứng additive/shuffle. Chưa có thuật toán zero-shot mới được xác nhận từ lượt nghiên cứu này. Không dùng train nhãn của ứng viên trên rồi đổi tên thành zero-shot; nếu dùng nhãn dataset khác phải công bố là transfer có supervision, khác điều kiện chính.

Giải thích vẫn cần branch contribution và can thiệp cụm/vùng chạy lại toàn classifier; attention không tự là bằng chứng. Không có bằng chứng thì `evidence_status=insufficient` hoặc `not_computed` theo việc đã thực thi. Calibration/review là trạng thái độc lập; không dùng RISE hoặc temperature scaling như thuật toán tăng Accuracy.

**Bàn giao/kiểm tra:** cập nhật vào tài liệu nghiên cứu hiện có, nguồn là bài gốc và code tác giả đọc từ web; không clone/chạy repo khác, tải ảnh/weights, đọc dataraw, train, gửi job hoặc mở test. Đây là đối chiếu triển khai và kế hoạch kiểm chứng; chưa có metric nâng cấp mới. Các URL branch main/master có thể đổi, chưa pin commit nên chưa đủ làm dependency tái lập. Khi thực thi phải khóa commit/hash phần code chuyển thể và rà giấy phép. Không chạy lại unit suite vì lượt này chỉ sửa tài liệu.

Tự đánh giá theo skill agent-self-evaluation: accuracy4/5—đối chiếu optimizer/model/loader cụ thể, chưa chạy repo tác giả; completeness4/5—bao phủ news/meme/sarcasm/OOC, chưa có công thức zero-shot thắng được kiểm chứng; clarity4/5—tách bài nguyên bản và chuyển thể, cần đọc bảng điều kiện trước metric; actionability4/5—có một ứng viên, controls/budget/screen, chưa có runner; conciseness4/5—gộp vào tài liệu hiện hữu, phần kỹ thuật còn dài. Ưu tiên cải thiện: pin source và kiểm tổng hợp khi triển khai, giữ rõ giới hạn supervision.

## Proxy và tham chiếu không nhãn — thử nghiệm bổ sung

[InMaP](https://arxiv.org/abs/2310.19752) gợi ý học proxy từ pseudo-label thay vì giữ duy nhất text prototype. Chuyển thể của dự án dùng vector ghép ảnh–tiêu đề, reference train không nhãn và dự đoán query độc lập; không sao chép điều kiện transductive image-only của nguyên bản. Thêm nhiều mẫu tham chiếu giả mỗi lớp là thiết kế kiểm chứng riêng, không gán cho tác giả InMaP. Backbone không đổi, proxy có được fit bằng pseudo-label; không gọi là không học tham số.

[OT-CLIP, ICML2024](https://proceedings.mlr.press/v235/shi24b.html) tham khảo cho cấu trúc/marginal matching. Thử class-bias marginal trong dự án không phải tái lập đầy đủ fused Gromov–Wasserstein của bài. Prior sai hoặc quota nhân tạo có thể gây hỏng binary; không suy từ bài báo rằng ép cân bằng sẽ tăng chất lượng. Whitening/dual centering cũng đã thử và không được giữ.

Kết quả cùng validate2.997: memory/proxy sáu lớp51,24% Macro-F1 (baseline44,46%), năm reference subsets50,89±.23%; binary prompt+StatA60,77±.57% (baseline56,64%). Đây là exploratory unlabeled-reference/transductive adaptation, không thay bảng strict zero-shot reference-free. Dev được dùng nhiều lần, test chưa mở. Xem [chi tiết và giới hạn](NEW_DIRECTION_REVIEW.md#cải-thiện-zero-shot-bằng-tham-chiếu-không-nhãn--zero_candidate_v1).
