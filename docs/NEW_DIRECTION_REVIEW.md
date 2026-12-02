# Kiểm chứng hướng mới trên dev

Cohort `ff8752e7…`, dev_model 1497 mẫu; test đóng. Hai task độc lập: Real/Fake và sáu lớp. Zero-shot là hướng cần cải thiện; few-shot dùng support train và năm seed `[11,23,37,53,71]`. Macro-F1 là chỉ số chính. Đây là nghiên cứu thích nghi trên dev đã xem nhiều lần, chưa phải đánh giá độc lập cuối cùng.

## Mốc đã xác minh

| Task/chế độ | Macro-F1 dev | Ngân sách nhãn train |
|---|---:|---|
| Zero-shot 6-way, weighted ảnh/tiêu đề | 45,23% | 0 |
| Few-shot 6-way, semantic covariance | 76,19 ± 0,78% | 64/lớp, 384/seed |
| Zero-shot 2-way, grouped prototypes | 58,87% | 0 |
| Few-shot 2-way, semantic covariance | 72,96 ± 2,25% | 64 Real + 64 Fake, 128/seed |

Các số cũ trên 3000 dev khác cohort: StatA 2-way 71,29%, few-shot 2-way 82,04%, few-shot 6-way 62,84%. StatA dùng nhóm query không nhãn; few-shot binary cũ dùng 384 support, khác 128 của task binary mới. Khi chạy nguyên StatA trên 1497 mẫu mới, Macro-F1 là 57,54%. Không dùng chênh lệch giữa các protocol này làm bằng chứng thuật toán thắng/thua.

## Các hướng đã thực thi

Audit lỗi mới tại `diagnostics/prediction_error_audit_v1/` replay đúng1497 dev. Zero-shot6-way có830 lỗi:333 lần nhãn đúng xếp thứ2,497 lần xếp thứ3–6. Vì vậy bộ sửa chỉ chọn lại top2 không thể giải quyết phần lớn lỗi hiện tại. Đây là mô tả hạng điểm, không chứng minh nguyên nhân tâm lý “phân vân”. Trong nhóm25% margin cao nhất vẫn sai115/374 mẫu; margin tương đối không phải confidence đã calibration.

Few-shot semantic covariance qua5 seed có1768 lượt sai,1087 lượt nhãn đúng đứng thứ2 (61,48%). Các lượt có thể lặp cùng ID. Có859 ID đúng ở cả5 seed,125 ID sai cả5 seed; trong125 đó71 ID bị gán cùng một nhãn sai ở mọi seed. Có513 ID mà đúng/sai thay đổi theo support seed. Các số này phân biệt lỗi ổn định và nhạy support, không xác nhận nhãn nguồn sai. Không dùng top2-accuracy làm metric triển khai hoặc chọn nhãn thứ2 bằng ground truth.

| Hướng | Kết quả chính | Quyết định |
|---|---|---|
| Quan hệ ngoài đường chéo bằng Hadamard rotation, giữ số tham số | 6-way hybrid tốt nhất 76,16%; 2-way 72,98% | Không thay head hiện tại |
| Ghép descriptor ảnh–tiêu đề theo subtype, so với pooling độc lập và đảo cặp | Zero-shot 6-way matched 41,15%, dưới 45,23% | Chưa chứng minh lợi ích ghép cặp |
| Ridge chỉ học từ mô tả nhãn, chọn regularization bằng descriptor giữ lại | Zero-shot 6-way 31,60% | Không dùng |
| Loss 6-way thêm rủi ro nhị phân | Tốt nhất 75,89% | Không dùng |
| Binary với năm chuyên gia Fake tiềm ẩn | Tốt nhất 73,21%, tăng dưới 1 điểm % | Chưa đủ cải thiện |
| Trọng số support dương từ OOF, giữ đủ quota | 6-way 76,25%, chỉ tăng 0,06 điểm %; binary control đảo trọng số cũng ngang ứng viên | Không kết luận sửa được nhiễu nhãn |
| Thêm nhãn subtype cho cùng 128 support binary, khai báo supervision mạnh hơn | Tốt nhất 72,09% | Không dùng |
| Giữ toàn khung ảnh thay center crop | Pilot 60/120 gợi ý tăng; toàn 1497 zero-shot 6-way giảm 45,23→42,13% | Bác bỏ cho 6-way |
| Chọn view theo tiêu đề/lớp | Zero-shot 2-way class-max 60,19%; 6-way không vượt baseline | Giữ binary như ứng viên nghiên cứu |
| Điều chỉnh True/False Connection bằng biến đổi độ khớp khi mở khung | Cặp thật 45,68%, control đảo tiêu đề 45,80% | Không có bằng chứng lợi ích quan hệ thật |

Không gọi các bản chuyển thể là tái lập MCB, FILIP hoặc Confident Learning. [MCB](https://aclanthology.org/D16-1044/) nghiên cứu bilinear pooling cho VQA/grounding; phép quay Hadamard ở đây không phải CountSketch/FFT của bài. [FILIP](https://arxiv.org/abs/2111.07783) học tương tác token–patch khi pretrain; thử hai view của dự án không có quá trình học đó. [Confident Learning](https://www.jair.org/index.php/jair/article/view/12125) ước lượng cấu trúc lỗi nhãn theo giả thiết riêng; trọng số OOF ở đây không xác nhận một nhãn nguồn sai.

Full-frame few-shot binary tăng 72,96→74,15% nhưng recall Real giảm 85,94→78,07%: không đạt giới hạn đánh đổi 3 điểm %/lớp. Zero-shot binary class-max có recall Real 39,36%, Fake 83,17%, so với 37,35%/82,45% baseline. Mức tăng F1 1,32 điểm % chỉ là kết quả dev; recall Real còn yếu, chưa đủ để quảng bá như solution vượt trội.

## Hướng khác họ mô hình: đối chứng VLM

Đối chứng độc lập dùng [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), bản [MLX 4-bit công khai](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit) pin revision `2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b`. Đây là họ mô hình và pretraining khác MetaCLIP2; so sánh không cân bằng dung lượng/kiến thức. Không ghép hai backbone và không thay pipeline chính.

Chuẩn bị trước 24 ID dev, 4/source class; 48 lần chấm hai task độc lập và 12 lần bỏ ảnh/bỏ tiêu đề trên cùng 6 ID để chẩn đoán. Worker chỉ nhận ảnh, tiêu đề và taxonomy; nhãn thật nằm ở file riêng, chỉ evaluator đọc sau dự đoán. Chấm log-probability của mã lớp ở token đầu, không sinh diễn giải. Các điểm được softmax trong tập mã nhãn là điểm có điều kiện, chưa calibration. Không suy rộng pilot 24 mẫu thành kết quả 1497 mẫu hoặc metric test.

Đã chạy đủ 60 lượt, kiểm checksum và replay mã lớp. Trên đúng 24 ID:

| Task | Qwen joint Macro-F1 / Accuracy | MetaCLIP baseline cùng ID Macro-F1 / Accuracy |
|---|---|---|
| 2-way | 59,66% / 66,67% | 46,93% / 62,50% |
| 6-way | 47,02% / 50,00% | 57,54% / 58,33% |

Sáu mẫu ablation cho Macro-F1 joint 36,11%, chỉ ảnh 22,22%, chỉ tiêu đề 4,76%; mỗi lớp chỉ một mẫu nên chưa thể kết luận chắc về quan hệ. Qwen không nhận ra mẫu Imposter nào trong bốn mẫu pilot. Đối chứng này chưa đem lại cải thiện sáu lớp; không thay pipeline hoặc suy rộng kết quả binary từ 24 mẫu. Kết quả compact ở `results/backbone_comparison/qwen3_vl_4b_mlx4bit/dev_n24/qwen_zero_probe_v1/`, predictions/runtime ở `artifacts/fakeddit_v3/diagnostics/qwen_zero_probe_v1_retry5/`.

## OpenAI CLIP và kiểm thử hai encoder riêng

Theo yêu cầu mới, thử OpenAI CLIP ViT-L/14 QuickGELU224, BPE77 của checkpoint. Reuse read-only safetensors đã có, pin repo `timm/vit_large_patch14_clip_224.openai`, revision `18d0535469bb561bf468d76c1d73aa35156c922b`, SHA256 `9ce2e8a8…cd207e` khớp [file phát hành](https://huggingface.co/timm/vit_large_patch14_clip_224.openai/blob/18d0535469bb561bf468d76c1d73aa35156c922b/open_clip_model.safetensors). Không tải thêm model. Model này thuộc OpenAI CLIP, được đóng gói cho OpenCLIP; không phải checkpoint MetaCLIP hoặc weights LAION.

Chuẩn bị1497 dev và1771 ID train là hợp của các support đã khóa của cả hai task/năm seed. Không dùng thêm nhãn train ngoài support của từng lần fit. Kiểm tokenizer trước khi nạp weights: không có overflow (dev tối đa62 token, support tối đa72, gồm SOT/EOT). Giữ cùng original title, prompt bank, crop224, unit-norm, lựa chọn head và ngân sách3 C mỗi phương án cho cả hai backbone. Khác số chiều768/1024 nên báo số tham số head; không tuyên bố tách riêng ảnh hưởng kiến trúc và dữ liệu pretraining.

Đã sửa lỗi symlink HF: resolve đường dẫn sang tên blob không đuôi khiến loader dùng Torch pickle cho safetensors. Giữ đuôi đường dẫn snapshot sau khi kiểm hash đường dẫn đích; không đổi sang `weights_only=False`. Regression test bao phủ trường hợp symlink này. Lượt CPU được dừng có chủ đích để chuyển sang Metal GPU; không thay mẫu hoặc sử dụng cache CPU dở dang.

Đã mã hóa đầy đủ3268 ID (1497 dev +1771 hợp support), giữ nguyên input; thêm4 lượt ảnh cho parity. Lượt GPU hoàn tất khoảng270,52 giây gồm khởi tạo, cache và prompt; đây không phải benchmark serving. Wrapper khớp logits native, sai khác tối đa1,34e-5. Đã fit lại cả hai backbone với ba phương án ×3 C ×5 seed cho mỗi task:180 head, cộng16 bộ điểm zero-shot. Toàn bộ196 bản ghi metric được replay;12 batch dự đoán MetaCLIP ở cấu hình chính khớp frozen reference, gồm cả nhãn dự đoán và logits trong tolerance5e-4.

| Cấu hình chính giữ nguyên | MetaCLIP2 Macro-F1 | OpenAI CLIP Macro-F1 | OpenAI trừ Meta |
|---|---:|---:|---:|
| Zero-shot2-way, weightedVT | 58,87% | 58,22% | −0,65 điểm % |
| Zero-shot6-way, weightedVT | 45,23% | 35,92% | −9,31 điểm % |
| Few-shot2-way, semantic covariance C1 | 72,96 ±2,25% | 74,74 ±1,59% | +1,78 điểm % |
| Few-shot6-way, semantic covariance C100 | 76,19 ±0,78% | 76,60 ±0,37% | +0,41 điểm % |

Few-shot2-way OpenAI thắng4/5 seed (một seed giảm1,47 điểm %); recall Real−1,29, Fake+2,60 điểm %. Six-way thắng3/5, recall True+2,97, Satire+0,24, FalseConnection+3,94, Imposter−1,12, Manipulated−2,40, Misleading−1,53 điểm %. Hai ứng viên chưa đạt tiêu chí giữ nâng cấp đã định (≥1 điểm % mean, thắng5/5 seed và không giảm recall quá3 điểm %). Chưa thay main. C trong cấu hình chính đồng thời là C tốt nhất của semantic covariance trên grid nhỏ của cả hai backbone; không chọn seed tốt nhất.

Zero-shot chỉ ảnh OpenAI2-way đạt60,80% so với59,09% của MetaCLIP, nhưng đây là đối chứng một modality, không thay solution bắt buộc ảnh–tiêu đề. Zero-shot6-way chỉ ảnh OpenAI38,05%, vẫn dưới MetaCLIP43,08%. Không có bằng chứng đổi sang OpenAI CLIP nguyên cặp giúp mục tiêu zero-shot6-way. Cũng không đủ bằng chứng quy riêng nguyên nhân cho backbone: cùng feature, few-shot và zero-shot dùng cách quyết định/supervision khác nhau.

Artifact: `results/backbone_comparison/openai_clip_l14/dev_n1497/openai_clip_trial_v1/`; cache/prototype: `diagnostics/openai_clip_trial_v1_encoded_mps/`; audit: `result_audits/openai_clip_trial_v1/` (hai đường sau dưới `artifacts/fakeddit_v3/`). Main MetaCLIP, calibration, threshold và test còn nguyên; chưa calibration hoặc tính bằng chứng cho OpenAI.

Runner `tools/try_openai_clip.py --stage prepare|encode|evaluate|review`, config `configs/fakeddit_v3/openai_clip_trial_v1.json`. Lệnh tái lập, dùng output mới:

```bash
.venv/bin/python tools/try_openai_clip.py --stage prepare --output artifacts/fakeddit_v3/prepared/<new_id>
.venv/bin/python tools/try_openai_clip.py --stage encode --prepared artifacts/fakeddit_v3/prepared/<new_id> --output artifacts/fakeddit_v3/diagnostics/<new_encoded> --device mps
.venv/bin/python tools/try_openai_clip.py --stage evaluate --prepared artifacts/fakeddit_v3/prepared/<new_id> --encoded artifacts/fakeddit_v3/diagnostics/<new_encoded> --output results/backbone_comparison/openai_clip_l14/dev_n1497/<new_id>
.venv/bin/python tools/try_openai_clip.py --stage review --comparison results/backbone_comparison/openai_clip_l14/dev_n1497/<new_id> --output artifacts/fakeddit_v3/result_audits/<new_id>
```

Kiểm lượt bổ sung:90 unit test liên quan đạt, Ruff/diff check đạt; có regression về symlink safetensors và giới hạn77 token gồm SOT/EOT. Không mở test, không tải thêm weights, không upload hoặc gửi job. Tự đánh giá5 trục cho lượt này: accuracy4/5 (replay/native parity đạt, chưa test độc lập); completeness4/5 (đã hoàn tất so sánh backbone, hai encoder riêng được để sau đúng yêu cầu); clarity4/5 (tách cố định/grid/seed và supervision, bảng còn nhiều số); actionability4/5 (đủ lệnh và artifact, chưa có nâng cấp đạt tiêu chí); conciseness3/5 (hồ sơ nghiên cứu dài, đã gộp vào một tài liệu). Trung bình3,8/5. Phần chưa đạt mục tiêu tăng rõ zero-shot6-way tiếp tục được công bố, không gọi kết quả này là thành công toàn dự án.

Thiết kế hai encoder riêng có tiền lệ: [Fakeddit LREC2020, mục4.1–4.2](https://arxiv.org/html/1911.03854v2) dùng BERT/InferSent với ResNet50/VGG16/EfficientNet, chiếu qua dense layer học được rồi fusion và phân loại2/3/6-way. Đây là supervised learning, không phải zero-shot benchmark. CLIP có hai encoder được pretrain chung; hai encoder từ hai model không tự có cùng không gian, kể cả số chiều bằng nhau. Lượt sau đã thực thi căn chỉnh từ cùng ảnh train không nhãn, mô tả ở dưới; không tính cosine/abs/product trực tiếp giữa hai không gian chưa căn chỉnh. Không cài thêm backbone ngoài hai model đã có.

Các bài khác đã đối chiếu điều kiện: [MIAN, IJCAI2025](https://ijcai.org/proceedings/2025/883) học tương tác nội/cross-modal và inverse attention; bảng Fakeddit chính trong bài báo cáo accuracy một số lớp, không phải zero-shot6-way Macro-F1 cùng cohort. [Knowledge Transfer, EMNLP2024](https://aclanthology.org/2024.findings-emnlp.764/) huấn luyện verifier và phối hợp tập dữ liệu/không gian nhãn supports–refutes–NEI; không lấy93,42%F1 của họ làm mục tiêu đối chiếu trực tiếp với zero-shot sáu nhãn ở đây. Sau khi hoàn tất OpenAI CLIP, dự án đã thử đối chứng chuyển thể từ ZLaP như mục tiếp theo.

## Khắc phục lỗi xếp hạng: căn chỉnh và graph

Hai giả thuyết được triển khai, giữ nguyên1497 dev và support/seeds của hai task. Học căn chỉnh và thống kê điểm chỉ dùng toàn bộ2999 train không nhãn. Đã encode thêm1228 ảnh/tiêu đề OpenAI còn thiếu (không overflow), reuse1771 train và1497 dev; không lấy riêng pool support chọn theo nhãn làm pool không nhãn. Không đổi ảnh, tiêu đề, nhãn hay quota.

**Căn chỉnh:** chuyển thể ý tưởng image-only Procrustes từ [Canonicalizing Multimodal Contrastive Representation Learning, preprint2026](https://canonical-multimodal.github.io/). Fit map giữa vector của **cùng ảnh** qua hai encoder; không ép cặp ảnh–tiêu đề nguồn là khớp. Do768/1024 chiều khác nhau, đây là rectangular partial isometry, không tái lập định lý phép quay vuông của bài. Mean/scale chỉ fit train; dev không tham gia. Kiểm cả hai chiều hoán đổi encoder, raw late fusion, map học, map ngẫu nhiên và VT/VTR/prior-covariance với cùng C cố định/seed/support.

168 bản ghi metric gồm120 few-shot head và48 scorer/control. Ghép điểm thuần không hơn native Meta. Tốt nhất few-shot2-way là ảnh Meta→map→text OpenAI:75,52 ±1,05% so với72,96 ±2,25% Meta, thắng4/5 seed; recall Real−4,90 điểm %, Fake+4,78. Không đạt tiêu chí giữ nâng cấp. Six-way tương ứng76,56 ±0,74%, chỉ hơn0,37 điểm %, thắng3/5 seed. Căn chỉnh ảnh dev cosine khoảng0,75 nhưng chuyển map đó sang text chỉ khoảng0,35–0,40; không coi khớp vector ảnh là bằng chứng hiểu quan hệ hoặc dự đoán tốt.

**Graph:** tham khảo [ZLaP, CVPR2024](https://openaccess.thecvf.com/content/CVPR2024/html/Stojni_Label_Propagation_for_Zero-shot_Classification_with_Vision-Language_Models_CVPR_2024_paper.html) và [mã tác giả](https://github.com/vladan-stojnic/ZLaP). Bản dự án dùng CPU/SciPy, bỏ self-neighbor và thêm graph cho feature cặp `[sqrt(.75)*v,sqrt(.25)*t]`, với prototype ghép tương ứng. Cố định `k=5,gamma=5,alpha=.3` cho cả hai backbone/task; không mở grid. Graph fit2999 train và class anchors; query suy luận độc lập, không thêm dev vào graph. Phân biệt zero-shot thuần với **thích nghi miền đích không nhãn**, vì graph dùng thêm pool train.

| Sáu lớp trên cùng1497 dev | Macro-F1 | Accuracy | Nhãn đúng xếp thứ3–6 |
|---|---:|---:|---:|
| Meta weightedVT thuần | 45,23% | 44,56% | 497 |
| Graph dùng ảnh–tiêu đề | 47,85% | 47,29% | 469 |

Tăng2,62 điểm % Macro-F1; tổng lỗi830→789. Recall theo thứ tự nhãn chuẩn:28,92/32,00/27,71/62,80/66,00/66,27%; so với baseline True−2,41 điểm %, các lớp khác tăng. Đây là cải thiện từng phần, còn469 lỗi ngoài top2 và chưa giải quyết triệt để sự yếu kém của zero-shot.

Ổn định khi lấy năm pool90% train không dùng nhãn (2699 mẫu, seed11/23/37/53/71):47,89 ±0,25% Macro-F1, cả năm hơn baseline, mức tăng2,35–3,04 điểm %. Đây là kiểm ổn định trên **cùng dev đã xem**, không phải năm test độc lập hoặc CI tổng quát hóa.

Control đảo tiêu đề train, giữ query gốc và không gán Fake cho cặp đảo, đạt47,77%, chỉ kém graph cặp thật0,07 điểm %. Vì vậy chưa có bằng chứng cải thiện đến từ quan hệ ngữ nghĩa đúng; kết quả hiện ủng hộ thích nghi điểm/geometry trên miền dữ liệu. Chưa thay main, chưa tích hợp demo, chưa calibration hoặc giải thích graph. Hai-way graph cặp không vượt baseline; image-only OpenAI+graph61,50% chỉ là đối chứng một modality.

Artifacts: `results/backbone_comparison/cross_encoder/dev_n1497/cross_encoder_trial_v1/`, `results/zero_shot/inductive_graph/dev_n1497/graph_reference_v1/`; audit chung `artifacts/fakeddit_v3/result_audits/cross_graph_trials_v1/`; ổn định/control ở `result_audits/graph_confirmation_v1/`, kiểm geometry ở `result_audits/cross_encoder_geometry_v1/`. Đã replay182 bản ghi (168+8+6) và4 batch zero native khớp tuyệt đối. Mỗi head mới đã load/replay coefficients ngay sau ghi; API căn chỉnh/graph không nhận labels. Test dense-solve độc lập kiểm fixed point graph; test query order/batch bảo đảm suy luận inductive.98 unit test liên quan đạt, Ruff/diff check đạt. Helper90/10 prior-covariance được dùng chung để tránh sao chép; regression kiểm coefficient binary/six-way khớp công thức cũ tuyệt đối.

```bash
# Chỉ chạy complete_train nếu chưa có pool đã kiểm hash; cần Metal trên Apple Silicon.
.venv/bin/python tools/try_cross_encoder.py --stage complete_train --output artifacts/fakeddit_v3/diagnostics/<new_full_train> --device mps
.venv/bin/python tools/try_cross_encoder.py --stage experiment --full-train artifacts/fakeddit_v3/diagnostics/openai_clip_full_train_v1 --output results/backbone_comparison/cross_encoder/dev_n1497/<new_run>
.venv/bin/python tools/try_graph_reference.py --output results/zero_shot/inductive_graph/dev_n1497/<new_run>
.venv/bin/python tools/try_graph_reference.py --confirm-source results/zero_shot/inductive_graph/dev_n1497/graph_reference_v1 --output artifacts/fakeddit_v3/result_audits/<new_confirmation>
```

Tự đánh giá lượt khắc phục: accuracy4/5 (metric/native replay, fixed point và input contracts đạt; chưa test độc lập); completeness3/5 (giảm lỗi nhưng chưa đạt solution quan hệ rõ ràng hoặc cải thiện lớn); clarity4/5 (công bố control phủ định cách diễn giải semantic, tài liệu còn nhiều đối chứng); actionability4/5 (có runner/model/config/artifact, chưa có confidence/evidence để serving); conciseness3/5 (đã gộp hồ sơ nhưng phạm vi nghiên cứu dài). Trung bình3,6/5. Ưu tiên giải quyết phần supervision/biểu diễn quan hệ và đánh giá độc lập sau khóa phương pháp; không dùng graph47,85% hoặc mean few-shot75,52% để nói đã sửa xong. Người dùng có cơ sở yêu cầu cải thiện mạnh hơn.

Các lỗi tích hợp được giữ ở các thư mục attempt riêng: Metal bị sandbox chặn; processor cần Torch/Torchvision; fast image processor chỉ trả tensor Torch; slow tokenizer không tương thích detokenizer MLX; logits BF16 cần cast FP32 trước NumPy. Cách chạy cuối giữ fast tokenizer/processor của checkpoint, processor trên CPU rồi chuyển tensor sang MLX, mô hình frozen/eval. Lần chạy lỗi không được tính là một thực nghiệm hoàn tất hoặc âm thầm thay ID.

```bash
# Prepare-only: không tải model hoặc inference
.venv/bin/python tools/prepare_vlm_probe.py --output artifacts/fakeddit_v3/prepared/<new_probe>
# Setup riêng, có tải public dependencies/weights; không upload dữ liệu
.venv/bin/python tools/setup_qwen_probe.py
# Chạy cục bộ trên Mac Apple Silicon; cần quyền Metal
.venv-qwen-probe/bin/python tools/qwen_label_worker.py --prepared artifacts/fakeddit_v3/prepared/qwen_zero_probe_v1 --output artifacts/fakeddit_v3/diagnostics/<new_attempt>
# Chỉ đánh giá sau khi worker hoàn tất và checksum đúng
.venv/bin/python tools/review_vlm_probe.py --prepared artifacts/fakeddit_v3/prepared/qwen_zero_probe_v1 --source artifacts/fakeddit_v3/diagnostics/<completed_attempt> --output results/backbone_comparison/qwen3_vl_4b_mlx4bit/dev_n24/<new_review>
```

## Kiểm chứng residual, token cục bộ và lệch runtime

Lượt tiếp theo giữ hai task độc lập, cùng1497 dev, cùng support64/lớp và năm seed. Không mở test, không thay mẫu/tiêu đề/nhãn hoặc tải thêm backbone. Các lượt sau đã biết kết quả lượt trước: đây vẫn là nghiên cứu thích nghi trên dev, không phải kiểm định độc lập.

**Residual quan hệ có học:** giữ base semantic covariance; thêm hai projection rank8 và head nhỏ, tối đa20.000 tham số. Gate không được thêm vào hoặc gọi là xác suất modality đúng. Fit120 epoch, LR.01, hai regularizer.1/1; teacher từ bốn fold support giữ nguyên group để tránh học residual từ logits resubstitution quá lạc quan. Các control cùng ngân sách gồm additive-square, đảo text chỉ trong residual và teacher resubstitution. Tham khảo tư tưởng low-rank bilinear của [MFB, ICCV2017](https://openaccess.thecvf.com/content_iccv_2017/html/Yu_Multi-Modal_Factorized_Bilinear_ICCV_2017_paper.html), vốn nghiên cứu VQA, không tái lập MFB hoặc lấy kết quả VQA làm bằng chứng Fakeddit.

Regularizer1 cho bilinear OOF đạt76,14% six-way và72,91% binary; thấp hơn76,19%/72,96% baseline. Regularizer.1 giảm tiếp còn75,52%/69,73%. Control additive-square binary73,16% vẫn không đạt screen và không chứng minh lợi ích tương tác.90 bản ghi đã replay metric; mỗi residual đã lưu/load/replay weights lúc fit. Không chọn residual mới vào main.

**Graph có thêm geometry quan hệ:** fit mean/RMS của `abs(v-t),v*t,cos(v,t)` chỉ từ2999 train không nhãn. Giữ class affinities gốc, chỉ đổi khoảng cách giữa mẫu; kiểm weight.25/.5 và control đảo riêng relation train. Six-way tốt nhất47,90% so với graph47,85%, tăng0,05 điểm %, chưa đáng kể; binary không hơn.10 bản ghi đã replay. Có API lưu graph mỏng, hash feature train dùng chung và từ chối rehydrate sai feature.

**Kiểm đặc trưng trước pooling:** same frozen MetaCLIP2, quan sát `visual.ln_post` và `ln_final` bằng hook chỉ đọc. Trung bình patch theo lưới4×4, nhóm toàn bộ token nội dung thành tối đa16 nhóm, bỏ special/padding; không cắt tiêu đề. Đây là nhóm token BPE, không phải span đa ngôn ngữ đã rà soát và không có offset giải thích. Projection pretrained chủ yếu phục vụ pooled representation; không mặc định token/patch đã được học alignment cục bộ như FILIP. Đã encode đủ3268 ID=1497 dev+1771 hợp support, cùng36 descriptor; encoder không nhận nhãn. Global FP32 và local FP16 được lưu từ cùng forward, fingerprint riêng, unit norm được kiểm.

| Few-shot, mean Macro-F1 năm seed | 2-way | 6-way |
|---|---:|---:|
| Cache cũ, global semantic covariance |72,96%|76,19%|
| Cache mới, cùng công thức global |73,01%|76,16%|
| Global + trung bình local |72,90%|74,90%|
| Global + trung bình local + ma trận patch–token |72,71%|74,75%|
| Control cùng số chiều, geometry trong từng modality |72,70%|74,86%|

C cố định1 cho binary/100 cho six-way, không thêm grid. So sánh phương pháp mới phải dùng dòng global **cùng cache mới**, tách khỏi thay đổi do tạo cache lại. Local-pair six-way thua cả5 seed; chưa chọn nâng cấp. Mỗi head vẫn biểu diễn tổng đóng góp ảnh/tiêu đề/quan hệ; chia intercept ba phần là quy ước đại số, không là causal attribution. Control geometry trong từng modality được dùng để kiểm kích thước head, không được quảng bá là hiểu quan hệ.

Zero-shot global45,23%/58,87% giữ nguyên dự đoán ở cả hai task khi tạo cache lại. Scorer joint-local six-way45,40% nhưng control xáo correspondence cũng45,40%; không có bằng chứng lợi ích semantic. Chỉ dùng trung bình patch hoặc local prompt anchors giảm mạnh; không thay pooled encoder bằng những representation này.68 bản ghi token/legacy gồm40 head mới,16 scorer mới và12 reference; toàn bộ đã replay metric,40 head replay lại từ coefficients và feature cache. Sai lệch lớn nhất khi cộng ba nhánh khoảng1,15e-13. Các head mới chưa calibration hoặc tính bằng chứng can thiệp.

**RCA có kiểm chứng:** lượt cache đầu dừng ở checkpoint832 mẫu khi phát hiện sai khác global; không nới ngầm tolerance hoặc thay ID. Đối chứng native/hook/CPU/MPS chứng minh hook không đổi global forward. Cache CUDA cũ dùng Pillow13.0.0, local dùng10.2.0; cùng chuỗi `Resize bicubic + CenterCrop` không đảm bảo cùng pixel. [Release note Pillow13](https://pillow.readthedocs.io/en/latest/releasenotes/13.0.0.html#resizing-vertically-first) và [source chính thức](https://raw.githubusercontent.com/python-pillow/Pillow/13.0.0/src/libImaging/Resample.c) xác nhận đổi thứ tự hai pass khi mức giảm chiều cao vượt hai lần mức giảm chiều rộng. Bằng chứng CPU trên chính8 ID lệch: ép pass dọc trước cho7 ảnh cao đưa sai lệch vector với cache cũ từ0,0039–0,0335 xuống2,98e-7–4,35e-6. ID còn lại `3xu3ax` không thỏa điều kiện đổi pass; sai lệch CPU với cache cũ1,19e-4, MPS3,11e-4, nguyên nhân số học cụ thể còn chưa phân tách. Không quy chung mọi lệch cho JPEG decoder hoặc mọi lỗi dự đoán cho preprocessing.

Đã sửa `prepare_bundle`: kiểm provenance dependency train/serving, từ chối khác Pillow trước khi tạo output; không chỉ so checkpoint/tokenizer và chuỗi transform. Torch CPU/CUDA build suffix được cho phép khi cùng release, không coi đó là chứng minh bitwise parity. Candidate mới lưu dependency của cache nguồn. Demo kiểm dependency khi bundle có provenance; bundle lịch sử thiếu provenance có `training_runtime_checked=false`, chưa được xác nhận lại trên runtime mới. Probe dùng classifier chính thật đã bị từ chối đúng vì Pillow13/10.2; chưa tự ghi đè bundle/calibration cũ hoặc chuyển kết quả calibration sang cache mới. Muốn phục vụ trên runtime khác phải tạo phiên bản feature/calibration tương ứng và kiểm lại các role cố định. Đây là lỗi kiểm tương thích đã sửa, không phải lời giải cho toàn bộ830 lỗi zero-shot.

Runner/config: `tools/try_relation_learning.py`, `tools/collect_token_features.py`, `tools/try_token_relation.py`, `tools/diagnose_token_parity.py`, `tools/review_relation_trials.py`; cấu hình tương ứng `relation_learning_v1.json`, `token_relation_v2.json`, `token_heads_v1.json`. Kết quả giữ đúng cây method/dev/run; cache dùng chung không copy cho từng head:

- `results/few_shot/learned_relation/dev_n1497/relation_learning_v1/`
- `results/zero_shot/relation_graph/dev_n1497/relation_learning_v1/`
- `results/method_comparison/native_tokens/dev_n1497/token_heads_v1_final/`
- `artifacts/fakeddit_v3/diagnostics/metaclip_token_features_v2/`
- Audit `relation_learning_tokens_v1`, `token_parity_failure_v1`, `resize_order_v1`, `runtime_guard_v1` trong `artifacts/fakeddit_v3/result_audits/`.

Đã dọn riêng hai output token trung gian và array cache dở do lượt này tạo, thu hồi245.874.011 byte; giữ final đã replay, metadata lỗi và log `metaclip_token_features_v1/SUPERSEDED.json`. Không xóa data, cache/main lịch sử hoặc thay đổi sẵn có. Cache superseded bị từ chối resume.

```bash
# Các lệnh tạo output mới, không ghi đè. Cache token v2 đã có thì không cần encode lại.
.venv/bin/python tools/try_relation_learning.py --stage few --output results/few_shot/learned_relation/dev_n1497/<new_run>
.venv/bin/python tools/try_relation_learning.py --stage graph --output results/zero_shot/relation_graph/dev_n1497/<new_run>
.venv/bin/python tools/try_token_relation.py --output results/method_comparison/native_tokens/dev_n1497/<new_run>
.venv/bin/python tools/diagnose_token_parity.py --resize-order-cache artifacts/fakeddit_v3/diagnostics/metaclip_token_features_v2 --output artifacts/fakeddit_v3/result_audits/<new_resize_audit>
.venv/bin/python tools/review_relation_trials.py --tokens results/method_comparison/native_tokens/dev_n1497/token_heads_v1_final --output artifacts/fakeddit_v3/result_audits/<new_replay>
```

Kiểm mới:168 metric records replay,40 token head/đóng góp nhánh replay; Ruff đạt; Graphify AST cập nhật không gọi LLM.163 unit test đạt trong sandbox; một HTTP loopback test không thực thi thành công vì sandbox chặn bind localhost, không tính là pass. Không gọi kết quả unit/synthetic là metric thật. Mục tiêu tăng rõ zero-shot/few-shot và xác nhận grounding vẫn chưa đạt; không tiếp tục tăng số chiều hoặc đổi gate chỉ để lấy điểm dev. Bằng chứng ngân sách nhãn trước đó81,52% toàn2999 train vẫn chỉ là supervised control, không thay64-shot hoặc zero-shot.

Tự đánh giá lượt này theo skill agent-self-evaluation: accuracy4/5 (replay và RCA counterfactual đạt, một ID số học chưa phân tách); completeness3/5 (đã triển khai/kiểm ba giả thuyết và sửa runtime guard, chưa có nâng cấp metric đạt screen hoặc migration calibration); clarity4/5 (tách cache, thuật toán, task và control, số đối chứng còn nhiều); actionability4/5 (runner/config/artifact và lỗi bundle tái lập được, HTTP còn bị sandbox chặn); conciseness3/5 (gộp vào tài liệu chính, hồ sơ nghiên cứu dài). Trung bình3,6/5. Ưu tiên theo tác động: chốt một runtime chung trước vòng xác nhận; bổ sung supervision/đánh giá quan hệ được rà soát thay vì giả định pair nguồn là khớp; đánh giá độc lập sau khi khóa phương pháp. Người dùng có cơ sở chưa hài lòng vì chất lượng dự đoán chưa tăng rõ; không coi sửa runtime là hoàn tất mục tiêu đó.

## Ghép phương pháp cũ vào ứng viên mới theo yêu cầu

Đã triển khai và chạy cả2-way/6-way trên1497 dev_model, cùng MetaCLIP2, quota64/lớp và support seed11/23/37/53/71. Mốc few-shot là head semantic covariance VTR tốt nhất đã qua screen; mốc zero-shot có pool train không nhãn là paired graph47,85% six-way. Giữ thêm weightedVT thuần45,23% làm đối chứng. Không gọi graph/TTA là zero-shot thuần không thích nghi. Task binary có mốc weightedVT58,87% và graph58,62%; graph không được trình bày là phương án binary tốt nhất đã đo.

Đọc lại code cũ `waffle_stata.py`, `waffle_semantic_stata.py`, `dclip_stata.py`, `adaptation.py` và generator tác giả đã pin. [DCLIP, ICLR2023](https://cv.cs.columbia.edu/sachit/classviadescr/) dùng mô tả lớp thay riêng tên lớp; [WaffleCLIP, ICCV2023](https://github.com/ExplainableML/WaffleCLIP) dùng mô tả ngẫu nhiên. Descriptor Fakeddit cũ là mô tả viết từ taxonomy, **không phải GPT-3 gốc của bài và không là bằng chứng mẫu đã xác minh**. Waffle semantic của code cũ là `unit(.5*unit(WaffleMean)+.5*unit(DCLIPMean))`, trước chỉ có DTD/EuroSAT; ở đây mới chuyển thể sang Fakeddit, không phải sentiment của tiêu đề. Không lấy điểm DTD/EuroSAT làm căn cứ tuyên bố hiệu quả Fakeddit.

Tái sử dụng1694 vector prompt đã kiểm checksum; không tải weights, encode lại ảnh/tiêu đề hoặc lấy data thô. Binary cũ Fake0/Real1 được đổi rõ sang Real0/Fake1 bằng permutation `[1,0]`. Đối chứng giữ cả mean descriptor chưa chuẩn hóa và unit-mean để không quy tác động normalization thành semantics. Query/train dùng cache CUDA/Pillow13 đã có; prompt cache CPU/Pillow10.2, không xử lý ảnh trong lượt này. Kiểm pin checkpoint/tokenizer/model/context/dtype; lưu cả hai runtime và fingerprint. Native weighted scores lệch tối đa5,83e-7 với reference, dưới tolerance tường minh1e-6, mọi dự đoán native khớp;10 batch head native khớp reference trong5e-4 và đúng toàn bộ argmax,32 graph được replay. Không nói các runtime bitwise giống nhau hoặc chuyển calibration cũ sang biến thể mới.

Phép thêm prompt giữ title anchors mới và toàn bộ feature quan hệ/head hiện tại: `A_image_new=unit(.5*A_image_main+.5*A_image_legacy)`; trường hợp native giữ nguyên. Few-shot vẫn fit support-only với C1 binary/C100 six-way, prior-strength30/covariance.7/mix90–10; không thêm grid. Cùng32 bank-task ×5 support seed =160 head. Waffle và Waffle semantic có đủ7 prompt seed0–6; grouping StatA có đủ3 seed0–2. Metric được lấy trung bình trên đầy đủ các cell; std marginal của support/prompt/group được ghi riêng, không coi105 cell có liên hệ là105 thí nghiệm độc lập hoặc chọn seed tốt nhất.

[StatA gốc, CVPR2025](https://github.com/MaxZanella/StatA) là thích nghi transductive không nhãn. Bản CPU mới khớp **tuyệt đối** công thức StatA trong code cũ trên kiểm tổng hợp2/6 lớp; khác triển khai tác giả ở CPU, self-neighbor bị loại tường minh, clamp số học và API không nhận query labels. Giữ10 vòng,3 láng giềng,5 inner update, prior scale100, batch75. Query1497 chia nhóm cố định theo seed, không chọn nhóm bằng nhãn. Có đối chứng chỉ ảnh; bản paired dùng `[sqrt(.75)*v,sqrt(.25)*t]` và anchors ghép tương ứng. Cấu trúc paired và phép transfer sau đây là **thiết kế chuyển thể của dự án**, không phải tái lập một phương pháp Fakeddit nguyên bản.

Để ghép lên graph/head tốt nhất mà không đếm prior hai lần, tính `delta=log(p_StatA)-log(p_native)` rồi thêm `.25*delta` vào log graph scores hoặc logits few-shot. Lưu posterior/prior, grouping, anchors và hệ số để replay. StatA dùng **ảnh/tiêu đề dev không nhãn cùng batch**, nên không mô tả kết quả này là suy luận từng mẫu độc lập; query labels chỉ vào evaluator. Kiểm end-to-end tổng hợp đổi toàn bộ nhãn dev xác nhận không thay đổi bất kỳ score nào.

| Mean Macro-F1, cùng thiết lập nền | Zero6 graph | Few6 | Zero2 graph | Few2 |
|---|---:|---:|---:|---:|
| Native hiện tại |47,85%|76,19%|58,62%|72,96%|
| Thêm DCLIP vào image prior |41,21%|75,83%|52,51%|72,18%|
| Thêm Waffle vào image prior |45,40%|75,87%|58,91%|72,36%|
| Thêm Waffle semantic vào image prior |43,34%|75,82%|56,37%|72,32%|
| Native + StatA log-ratio |49,25%|69,44%|55,37%|66,20%|
| Native + StatA có chặn norm tương đối |49,24%|74,86%|58,62%|72,96%|

Đây là bảng mean, **không phải một ensemble được triển khai**. `summary.json`/`comparison.csv` chứa mean Accuracy/Balanced Accuracy/recall và std theo từng yếu tố. `runs.json` chứa confusion matrix/recall và score key cho từng cell; có thể đọc riêng Satire, False Connection, Manipulated. Không trộn reference chỉ ảnh với solution ảnh–tiêu đề trong bảng kết luận chính.

StatA native six-way zero-shot đạt49,25±0,60% qua3 grouping seed; cả3 hơn graph, nhưng recall Imposter−8,40 điểm %, Misleading−8,70, vượt giới hạn giảm3 điểm %. True+18,34, Satire−2,27, False Connection+2,14, Manipulated+3,07 điểm %. Vì vậy **không đạt screen để thay main**, dù mean Macro-F1 tăng1,40 điểm %. Paired StatA đứng riêng49,23%, chỉ ảnh47,50%; chênh lệch này chưa chứng minh hiểu quan hệ ngữ nghĩa. Các bản thêm prompt cũ rồi StatA không hơn native+StatA; Waffle semantic+StatA graph six-way45,07%, few-shot67,96%. Không có nâng cấp few-shot đạt tiêu chí.

**Kiểm tiếp về thang điểm:** sau khi thấy lượt đầu, đo correction `.25*delta` so với centered base score. Ở native2-way, trung bình tỷ lệ std correction/base khoảng58,95 lần cho graph và14,37 lần cho head seed11/group0; không phải confidence đã calibration. Thử thêm đúng một quy tắc chuyển thể: center delta theo lớp, chỉ giảm norm, buộc norm correction≤.25×norm centered base, không dùng nhãn khi tính. Đây là follow-up thích nghi trên cùng dev đã xem, không tuyên bố preregistered. Đã chấm lại toàn bộ576 cell từ score/StatA state lưu, **không fit lại head**, không thêm mẫu hoặc chọn ngưỡng bằng test. Six-way graph vẫn49,24% và few-shot74,86%, chưa đạt screen. Với2-way, bound<1 giữ nguyên argmax theo đại số; bản này chỉ là đối chứng an toàn, không có khả năng cải thiện Accuracy binary và không được quảng cáo như cải thiện. Tất cả kết quả binary ở dòng cuối giữ nguyên theo thiết kế.

Giải thích tính toán:160 head có đóng góp ảnh/tiêu đề/quan hệ lưu và cộng lại khớp logits. Phần StatA được giữ như **một term điều chỉnh thống kê riêng**, không gán cho vùng ảnh hoặc gọi là bằng chứng Fake. Classifier kết hợp có thể replay từ base scores và log-ratio/scale. Đã kiểm tổng hợp can thiệp feature chạy lại toàn bộ batch StatA và giữ target ban đầu khi đo score; đây không phải xóa cụm/che ảnh thật. Chưa chạy bằng chứng can thiệp thật, calibration hoặc demo cho các biến thể; `evidence_status=not_computed`, `calibration_status=not_fitted`.

Code: `src/fakeddit_v3/legacy_fusion.py`; runner `tools/try_legacy_augmented.py`, `tools/try_stata_scaled.py`; audit `tools/review_legacy_augmented.py`; config `legacy_augmented_v1.json`, `stata_scale_safe_v1.json` trong `configs/fakeddit_v3/`. Kết quả chung ở `results/method_comparison/legacy_augmented/dev_n1497/{legacy_augmented_v1,stata_scale_safe_v1}/`; state/head/graph dùng chung, không copy cache/backbone cho từng nhánh. Audit tương ứng ở `artifacts/fakeddit_v3/result_audits/`. Lượt đầu100,80MiB; follow-up32,91MiB. Tổng thời gian thành phần đã đo ở lượt đầu:160 head fit22,68s, head inference0,35s;32 graph fit14,72s/inference8,04s;96 paired StatA27,39s và96 image StatA13,63s. Đây là tổng lượt tính local trên feature đã có, không phải benchmark latency end-to-end hoặc chi phí encoder. Phần ghép score chưa được đo latency serving riêng.

Đã replay1088 metric records,160 coefficient heads,32 graph,576 dự đoán kết hợp; chạy lại48 cấu hình batch StatA để đối chiếu posterior. Follow-up576 metric/logit/scale replay; tổng1664 bản ghi, không phải1664 thí nghiệm độc lập.170 unit test đạt; một HTTP loopback test không chạy lại do sandbox từng chặn bind. Ruff đạt, Graphify chỉ cập nhật AST, không gửi source đi ngoài. Không mở test, không upload/gửi job, không commit/push hoặc ghi đè main/các kết quả cũ. Không coi kiểm tổng hợp là bằng chứng metric thật.

```bash
# Prepare-only: kiểm identity/config, không tải model, encode hoặc fit.
.venv/bin/python tools/try_legacy_augmented.py --prepare-only --output artifacts/fakeddit_v3/prepared/<new_id>
# Chạy local từ feature/prompt cache đã có; output mới bắt buộc.
.venv/bin/python tools/try_legacy_augmented.py --output results/method_comparison/legacy_augmented/dev_n1497/<new_id>
.venv/bin/python tools/review_legacy_augmented.py --source results/method_comparison/legacy_augmented/dev_n1497/<completed_id> --output artifacts/fakeddit_v3/result_audits/<new_id>
# Follow-up dùng source khóa trong config; sửa source sang run mong muốn trong config phiên bản mới.
.venv/bin/python tools/try_stata_scaled.py --output results/method_comparison/legacy_augmented/dev_n1497/<new_scaled_id>
.venv/bin/python tools/review_legacy_augmented.py --scaled --source results/method_comparison/legacy_augmented/dev_n1497/<completed_scaled_id> --output artifacts/fakeddit_v3/result_audits/<new_scaled_audit>
```

Tự đánh giá lượt này: accuracy4/5 (1664 metric replay và kiểm độc lập hệ số/graph đạt, chưa test độc lập); completeness4/5 (đủ bốn nhóm phương pháp trên cả hai task, còn thiếu can thiệp thật/calibration cho biến thể); clarity4/5 (tách prompt, TTA, seed và score scale, bảng phụ vẫn nhiều cell); actionability4/5 (có code/config/replay/lệnh, chưa có nâng cấp đủ điều kiện phục vụ); conciseness3/5 (gộp một hồ sơ, phạm vi thử rộng và nhiều kết quả âm). Trung bình3,8/5. Ưu tiên: giữ giới hạn recall khi chọn ứng viên; xác nhận quan hệ và calibration trước serving; không tiếp tục chỉnh trọng số trên dev chỉ để vượt một con số. Người dùng có cơ sở chưa hài lòng vì mục tiêu few-shot tốt hơn chưa đạt, dù yêu cầu thử tích hợp đã hoàn tất.

## Chỉ ảnh: phương pháp hiện tại trên đúng dev cũ

Theo yêu cầu tiếp theo, đã chấm lại đúng3000 dev min5 cũ, cohort `807bc7cf…`, ID/thứ tự trùng các lượt đối chiếu trước. Feature ảnh `global_features` của run Task1 min5 bằng **từng phần tử** với `dev_image` của run few-shot cũ giữ lại. Không đọc member feature tiêu đề/train, dữ liệu thô hoặc test; không nạp backbone, encode hoặc fit head. Nhãn binary được đối chiếu với sáu lớp theo ID và đảo Fake0/Real1 cũ sang Real0/Fake1 hiện tại.

Đối chiếu cùng ảnh, cùng3 grouping seed0/1/2 và batch75: code StatA hiện tại với prototype binary cũ tái lập toàn bộ dự đoán và grouping của kết quả lịch sử; Macro-F1 giữ71,29±0,32%. Posterior sai khác tối đa5,85e-5, được ghi và kiểm trong tolerance1e-4, không tuyên bố bitwise parity hoặc calibration. Các dự đoán chỉ ảnh sáu lớp cũ cũng khớp reference lịch sử. Prototype binary từ chính prompt cũ đã encode bằng checkpoint pin hiện tại lệch tối đa1,49e-7 với prototype lịch sử; byte hash checkpoint/tokenizer của run cũ vẫn thiếu, nên không suy rộng thành chứng minh encoder byte-identical.

| Cùng3000 dev cũ | Prompt/prototype cũ | Prompt/prototype hiện tại |
|---|---:|---:|
| 2-way chỉ ảnh, unit prototype |63,03%|57,08%|
| 2-way chỉ ảnh + StatA |71,29%|60,59%|
| 6-way chỉ ảnh, unit prototype |26,92%|38,51%|
| 6-way chỉ ảnh + StatA |31,36%|44,40%|

Tất cả là Macro-F1. Dòng6-way StatA dùng prompt cũ là **control mới chạy**, không phải metric StatA sáu lớp lịch sử. Baseline image sáu lớp lịch sử dùng mean chưa unit đạt27,39%; bảng dùng26,92% sau unit để tách ảnh hưởng normalization khỏi thay prompt. Phần raw-mean được giữ riêng trong output, không sửa metric lịch sử. Không so71,29% binary với44,40% six-way như cùng task.

Đã chấm thêm DCLIP, Waffle, Waffle semantic và biến thể trộn50/50 với image anchor mới, đủ7 prompt seed và3 grouping seed. Trên dev cũ, binary native+Waffle+StatA trung bình71,67%, hơn old-prompt StatA0,38 điểm %, chưa đạt yêu cầu tăng≥1 điểm %. Không chọn seed tốt nhất. Six-way tốt nhất trong các family này là native+StatA44,40%; các prompt cũ hoặc trộn thêm không hơn. Tất cả family và độ lệch theo seed nằm trong `summary.json`/`comparison.csv`, không chỉ giữ biến thể có điểm cao.

Để tách nhận định về cohort khỏi nhận định về prompt, kiểm chéo nhỏ bằng cùng code/prototype trên1497 dev hiện tại, chỉ nạp member vector ảnh `v` từ cache đã có:

| 2-way, chỉ ảnh + StatA |3000 dev cũ|1497 dev hiện tại|
|---|---:|---:|
| Prototype binary cũ |71,29%|57,54%|
| Prototype hiện tại |60,59%|60,46%|

Ở six-way, prototype hiện tại+StatA44,40% trên cũ và47,50% trên mới. Tám batch dự đoán native của kiểm chéo khớp kết quả lượt mới trước đó. Các cohort khác phân bố lớp và thành phần mẫu; old Real1202/3000, new Real249/1497. Không dùng chênh lệch giữa cohort làm hiệu ứng nhân quả của ngưỡng5 từ hoặc bằng chứng data hỏng. Trên **cùng dev cũ**, thay duy nhất prototype binary làm71,29→60,59, trong khi dùng lại prototype cũ khôi phục71,29: đây là bằng chứng trực tiếp cho ảnh hưởng của vector prompt/cách dựng nhãn trong scorer. Native binary hiện tại lấy Fake anchor từ trung bình năm prototype Fake của six-way; prompt binary cũ mô tả Real/Fake trực tiếp. Chưa phân tách riêng tác động từng câu mô tả, cách pooling và đặc tính mẫu nguồn.

Runner/config: `tools/compare_image_legacy_dev.py`, `configs/fakeddit_v3/old_dev_image_v1.json`. Output: `results/method_comparison/image_only/legacy_dev_n3000/old_dev_image_v1/`; audit/16 crossed score batches: `artifacts/fakeddit_v3/result_audits/old_dev_image_v1/`. Đã replay toàn bộ273 score/metric records; đối chiếu hash/completion/ID/nhãn, kiểm checksum lỗi và overwrite. Test giả đặt member train/title dạng object không được phép deserialize để xác nhận chỉ đọc feature ảnh.171 unit test đạt, một HTTP loopback test vẫn loại khỏi lần chạy vì sandbox đã chặn bind; Ruff/compile/diff check đạt. Không thay main, support, cohort hoặc quy tắc5 từ; không fit calibration hoặc giải thích cho đối chứng này.

```bash
.venv/bin/python tools/compare_image_legacy_dev.py --output results/method_comparison/image_only/legacy_dev_n3000/<new_run>
.venv/bin/python tools/compare_image_legacy_dev.py --review-source results/method_comparison/image_only/legacy_dev_n3000/<completed_run> --output artifacts/fakeddit_v3/result_audits/<new_review>
```

Tự đánh giá: accuracy4/5 (273 score replay và historical prediction parity đạt, thiếu byte hash encoder cũ); completeness5/5 (đã chạy đúng image-only cùng old dev, cả hai task, đối chứng normalization và kiểm chéo cohort); clarity4/5 (tách historical6-way và control mới, bảng vẫn cần đọc điều kiện); actionability4/5 (code/config/CSV/audit và lệnh có sẵn, đây chưa phải xác nhận test); conciseness4/5 (gộp hồ sơ, family đầy đủ để trong artifact). Trung bình4,2/5. Cải thiện ưu tiên là kiểm thiết kế prompt binary trực tiếp với cùng ngân sách mới trước khi quy lỗi cho data; nếu muốn xác định tác động ngưỡng từ phải có thiết kế đối chứng riêng. Người dùng có thể kiểm chứng phép so cùng3000 mẫu; chưa có cơ sở khẳng định toàn bộ dữ liệu đúng hoặc sai.

## Artifact và kiểm tra

Mọi hướng giữ cấu hình ở `configs/fakeddit_v3/`, mã tái lập ở `tools/try_*.py` và artifact riêng ở `artifacts/fakeddit_v3/diagnostics/`. Audit `new_direction_audit_v1/audit.json` đã kiểm checksum và tính lại **571 bản ghi metric** từ logits lưu, gồm các baseline/control/seed chứ không phải 571 thực nghiệm độc lập. Đã đối chiếu vector và score của 180 ảnh reuse từ hai pilot với lượt toàn dev. Không thêm số liệu giả hoặc mở test.

Runner taxonomy có thể tái lập bằng `tools/try_semantic_risk.py --config configs/fakeddit_v3/taxonomy_binary_v1.json --phase taxonomy --output <new_artifact>`.

Chưa hoàn tất: cải thiện zero-shot sáu lớp ổn định và đủ lớn, bằng chứng quan hệ ngữ nghĩa vượt control, đánh giá đa ngôn ngữ có rà soát, calibration/giải thích cho backbone đối chứng, và test độc lập sau khóa phương pháp.

Kiểm phần sửa: 86 unit test liên quan đạt; Ruff và `git diff --check` đạt. Không coi kiểm unit/synthetic là xác thực chất lượng dự đoán. Test HTTP trong sandbox chưa được kiểm lại ở lượt này. Graph AST được cập nhật, chỉ đọc source và không gọi LLM.

Tự đánh giá theo skill agent-self-evaluation: accuracy 4/5 (metric replay đạt, nhưng pilot VLM nhỏ); completeness 3/5 (chưa đạt mục tiêu cải thiện zero-shot sáu lớp); clarity 4/5 (tách cohort/task/supervision, vẫn nhiều đối chứng); actionability 4/5 (có lệnh và artifact, chưa có ứng viên mới đáng triển khai); conciseness 3/5 (nhiều hướng âm tính, bảng gộp giảm phân mảnh). Trung bình 3,6/5. Ưu tiên tiếp theo là đối chứng kiểm tra khả năng học tín hiệu của nhãn nguồn và biểu diễn tương tác có supervision phù hợp; không tiếp tục mở rộng grid chỉ để chọn điểm dev cao nhất. Người dùng có cơ sở chưa hài lòng vì mục tiêu cải thiện chính chưa đạt.

## Kiểm cặp gốc và tráo tiêu đề — title_pairing_v1

Theo yêu cầu kiểm quan hệ ảnh–tiêu đề: chạy trên đúng1497 dev_model có feature đóng băng; không đọc ảnh/tiêu đề thô, không train, không encode mới, không mở test. Dùng zero weightedVT(.75/.25) và10 head few-shot VTR đã lưu (5 support seed mỗi task). Task2-way có128 support,6-way384; không so hai task như cùng ngân sách. Tráo tiêu đề theo5 seed11/23/37/53/71, không giữ nguyên sample hoặc nhóm nguồn. Hai phép tráo: toàn dev; trong cùng nhãn sáu lớp. Phép sau dùng nhãn chỉ để xây đối chứng chẩn đoán, không phải thuật toán triển khai.

| Phương pháp | Task | Cặp gốc Macro-F1 | Tráo toàn bộ | Tráo trong cùng lớp | Tỷ lệ đổi dự đoán, tráo toàn bộ |
|---|---|---:|---:|---:|---:|
| Zero weightedVT |2-way|58,87%|59,06%|58,00%|7,64%|
| Zero weightedVT |6-way|45,23%|44,16%|46,64%|19,95%|
| Few-shot VTR |2-way|72,96%|51,29%|58,97%|30,21%|
| Few-shot VTR |6-way|76,19%|34,88%|50,32%|59,51%|

Lấy trung bình đủ5 support seed và5 permutation seed cho few-shot (25 cell có liên hệ, không phải25 lần độc lập); zero-shot5 phép tráo. Không chọn seed tốt nhất. Các metric sau tráo đối chiếu với **nhãn của cặp gốc**, chỉ là độ nhạy: nhãn đúng của cặp ảnh–tiêu đề mới chưa được xác minh. Không dùng chúng như benchmark Accuracy của các cặp đã tráo hoặc tự gán cặp tráo là Fake.

Kiểm cô lập block quan hệ: giữ nguyên v,t trong hai block đầu, chỉ thay r bằng r(v,t_tráo). Đây là vector can thiệp không nhất quán, không phải đầu vào tự nhiên. Macro-F1 sau tráo toàn bộ còn56,37% binary và47,70% six-way; tỷ lệ đổi nhãn27,98%/45,27%. Khi tráo trong cùng lớp:59,05%/50,78%. Kết quả cho thấy head dùng block quan hệ và thông tin cặp cụ thể, không chỉ dùng tín hiệu nhãn từ từng modality. Tuy nhiên không phân tách được hiểu ngữ nghĩa, shortcut và nhạy với đầu vào ngoài phân bố. Trường hợp chỉ can thiệp r không được mô tả là chạy lại classifier từ một cặp thật; can thiệp full_input mới tính lại toàn bộ v,t,r.

Kết luận: few-shot phụ thuộc mạnh vào đúng cặp; zero weightedVT hiện chưa cho bằng chứng khai thác quan hệ hiệu quả. Không suy ra mọi ảnh–tiêu đề có liên quan, mọi mismatch là Fake, hoặc dataset đã được rà soát ngữ nghĩa toàn bộ. Cần annotation thủ công cặp gốc và đối chứng ghép sai hợp lý để kiểm semantic grounding; bước này chưa thực hiện annotation đó, chưa thử gate hoặc StatA trong lượt tráo này và chưa nâng cấp main.

Runner: `tools/check_title_pairing.py --output <thư_mục_mới>`; từ chối ghi đè qua exclusive_output. Kết quả: `results/method_comparison/title_pairing/dev_n1497/title_pairing_v1/`, gồm plan/provenance, thứ tự ID, truth riêng, permutations, raw scores,232 metric record và summary. Đã xác minh checksum, replay toàn bộ232 metric và đối chiếu đủ10 head với reference: cùng mọi dự đoán gốc, logits trong tolerance5e-4.5 unit test relations đạt; Ruff runner đạt. Runner sau lượt chạy chỉ đổi format/import và bind default loop variables; fingerprint source trong plan giữ nguyên bản thực thi ban đầu, không sửa provenance lịch sử.

Tự đánh giá: accuracy4/5—replay đầy đủ nhưng phép tráo không xác minh nhãn cặp mới; completeness4/5—đã có toàn dev/hai task/hai kiểu tráo, chưa annotation ngữ nghĩa; clarity4/5—tách rõ độ nhạy với độ đúng, cần ví dụ được rà soát để diễn giải sâu; actionability4/5—runner/artifact tái lập có sẵn, chưa có tập annotation; conciseness4/5—bảng gom kết quả, chi tiết nằm trong232 record. Trung bình4,0/5; ưu tiên tiếp theo là annotation cặp và kiểm đối chứng tráo hợp lý hơn. Người dùng có thể kiểm lại bằng các artifact, không cần tin lời diễn giải chủ quan.

## Triển khai nhiệm vụ phụ ghép cặp và zero-shot interaction — pair_auxiliary_v1

Đã thực thi trên cache train/dev hiện tại, cùng cohort1497 dev_model,5 support seed11/23/37/53/71. Không đọc dữ liệu thô, tải weights, mã hóa mới, thay cohort, truy cập test hoặc gửi job. Đây là nghiên cứu trên dev đã xem, không phải kiểm chứng độc lập hoặc kết quả test.

**Thiết kế và nguồn tham khảo.** [ALBEF, NeurIPS2021](https://proceedings.neurips.cc/paper/2021/hash/505259756244493872b7709a8a01b536-Abstract.html) dùng các mục tiêu contrastive, matching và masked language modeling trong pretraining; lượt này chỉ mượn ý tưởng mục tiêu phụ trên cặp, không dùng kiến trúc fusion transformer, momentum distillation, MLM hay huấn luyện backbone của ALBEF. [Fakeddit, LREC2020](https://aclanthology.org/2020.lrec-1.755/) gán nhãn bằng distant supervision; không có annotation khớp ngữ nghĩa cho mọi cặp. Vì vậy mục tiêu phụ ở đây là **cặp cùng nguồn hay bị tráo**, không phải sự thật hoặc semantic entailment. Cặp nguồn False Connection vẫn là positive về provenance; không dùng BCE phụ để gán nhãn Fake hoặc ép cosine thấp thành Fake.

Few-shot giữ nguyên saved semantic-covariance VTR base, support128 cho2-way và384 cho6-way; teacher lấy grouped support-OOF đã lưu. Thêm residual bilinear rank8 trên feature đóng băng và head provenance dùng chung projections. Chỉ cặp gốc support đi vào CE phân loại; bốn permutation support group-disjoint luân phiên đi vào BCE phụ. Hệ số BCE.25,120 epoch,Adam lr.01,dropout.1,hai regularization.1/1.0. Penalty áp lên output heads và độ lệch projections so với khởi tạo; scaling chỉ từ support. Ba mode cùng kiến trúc, số tham số, seed và ngân sách: không BCE; BCE provenance; BCE nhãn phụ tráo ngẫu nhiên cân bằng. Binary không sử dụng fine-grained labels để xây negative. Không thêm mẫu hoặc nhãn ngoài support.

Zero-shot giữ native weightedVT(.75/.25) rồi cộng `.25*100*delta`, với `delta=LME30(.75*image_descriptor_score+.25*title_descriptor_score)-.75*LME30(image_descriptor_score)-.25*LME30(title_descriptor_score)`, center theo lớp. LME được chuẩn hóa theo số descriptor; nhóm Fake binary không được ưu tiên chỉ vì có năm subtype. Đối chứng dịch vòng chỉ số title descriptor trong mỗi lớp. Đây là tương tác **mô tả nhãn**, không phải suy luận quan hệ trực tiếp giữa claim và đối tượng trong ảnh; không rewrite/encode prompt mới hoặc coi cosine là xác minh nội dung. Không sử dụng nhãn train/dev để fit zero-shot.

| Phương pháp | Regularization | 2-way Macro-F1 | 6-way Macro-F1 |
|---|---:|---:|---:|
| Zero weightedVT baseline |—|58,87%|45,23%|
| Zero descriptor interaction |—|58,24%|45,22%|
| Zero tráo descriptor control |—|58,77%|45,07%|
| Few-shot base |—|72,96±2,25%|76,19±0,78%|
| Residual không BCE phụ |0,1|68,98±2,59%|75,53±0,96%|
| Residual + BCE provenance |0,1|68,88±2,33%|75,38±0,92%|
| Residual + BCE nhãn ngẫu nhiên |0,1|68,85±2,22%|75,55±0,88%|
| Residual không BCE phụ |1,0|72,84±2,16%|76,11±0,74%|
| Residual + BCE provenance |1,0|72,84±2,16%|76,11±0,74%|
| Residual + BCE nhãn ngẫu nhiên |1,0|72,84±2,16%|76,11±0,74%|

Few-shot báo mean/sample-std qua đủ5 support seed; zero-shot deterministic không gán std giả. Với regularization.1, provenance không thắng base ở seed nào của cả hai task. Với1.0, chỉ2/5 binary và1/5 six-way tăng rất nhỏ, mean vẫn giảm; không đạt screen gain≥1 điểm %,5/5 seed wins và recall-drop≤3 điểm %. Giữ nguyên phương pháp chính.

Chẩn đoán nhiệm vụ phụ: với.1, BCE provenance cuối support trung bình.5925 binary/.6616 six-way; AUC phân biệt source-pair gốc với cặp dev tráo (cùng permutation101, không giữ nhóm nguồn) đạt.6313/.6318. Random-target control chỉ.5060/.4815. Với1.0, BCE gần.693 và AUC.5003/.5123, nhiệm vụ phụ gần như không học được tín hiệu; các điểm phân loại làm tròn bằng nhau không phải lỗi copy metric. Đây là AUC của bài toán provenance tự tạo, **không phải AUC Real/Fake**, không có annotation ngữ nghĩa và không chứng minh quan hệ nào là Fake. Kết quả cho thấy học provenance đơn giản chưa đủ cải thiện classification; không quy toàn bộ nguyên nhân cho backbone hoặc dữ liệu hỏng.

**Artifact và tái lập.** Module `src/fakeddit_v3/pair_auxiliary.py`, config `configs/fakeddit_v3/pair_auxiliary_v1.json`, runner `tools/try_pair_auxiliary.py`. Kết quả `results/method_comparison/pair_auxiliary/dev_n1497/pair_auxiliary_v1/`: plan/support/fingerprint, truth riêng,76 raw-score/metric record,60 residual model NPZ không pickle, branch contributions,60 swapped-score batches và training audit/permutation. Dung lượng19,79MiB, tổng60 lượt head fit11,92s/inference3,18s trên cache local; không bao gồm encoder hoặc replay và không phải latency serving end-to-end. Base/cache dùng chung không nhân bản. Đóng góp residual được ghi vào term quan hệ, tổng ba nhánh khớp logit; chưa có xóa cụm/che ảnh thật, `evidence_status=not_computed`, `calibration_status=not_fitted`. Việc ghép sai không được gán nhãn thật mới; swapped_scores chỉ dùng chẩn đoán.

Chạy lại vào thư mục mới (từ chối ghi đè):

```bash
.venv/bin/python tools/try_pair_auxiliary.py --output results/method_comparison/pair_auxiliary/dev_n1497/<run_id_mới>
.venv/bin/python tools/try_pair_auxiliary.py --output results/method_comparison/pair_auxiliary/dev_n1497/pair_auxiliary_v1 --review
```

Audit riêng `artifacts/fakeddit_v3/result_audits/pair_auxiliary_v1/review.json`: checksum76 metric replay,60 classifier gốc và60 classifier cặp tráo nạp lại khớp,60 branch sums khớp, mean/std replay khớp. Runtime source hash trong plan là runner tại lúc chạy; sau đó chỉ bổ sung chức năng review, không sửa hoặc ghi đè provenance run. Bốn test mới kiểm group-disjoint negatives, số tham số control, deterministic training, NPZ replay, zero-interaction fixture, cấm labels trong predict và integration đổi toàn bộ nhãn dev không đổi bất kỳ logits/branch/swapped scores; từ chối ghi đè được kiểm. Tổng178 unit test đạt; riêng HTTP loopback test không chạy do sandbox từng chặn bind, không tính là pass. Unit fixtures có synthetic train/dev/test, không mở test thật. Ruff đạt; Graphify cập nhật AST524 nodes/1633 edges, không semantic extraction hoặc gửi source ra ngoài.

**Phần chưa thực thi:** chưa annotation ngữ nghĩa thủ công cặp gốc/tráo, chưa tạo prompt bank mới có rà soát, chưa kiểm chứng chuyển giao hoặc test. Không tăng trial bằng cách tiếp tục sửa trọng số cho đến khi dev đẹp hơn. Bước nghiên cứu có giá trị tiếp theo là nhãn quan hệ được rà soát (supported/figurative/context-required/uncertain) để xác định nhiệm vụ phụ phù hợp; bộ30 item chuẩn bị trước đó vẫn chưa được tính là annotation hoàn tất. Không tự chọn biến thể mới vào main, demo hoặc calibration.

Tự đánh giá: accuracy4/5—76 record/60 model replay và chống leakage đạt, chưa xác minh semantic labels; completeness4/5—đã triển khai/chạy đủhai hướng và đối chứng, không có cải thiện để nâng cấp; clarity4/5—phân biệt provenance/semantic/truth, công thức cần đọc cùng config; actionability4/5—lệnh và artifact đầy đủ, annotation vẫn cần reviewer; conciseness4/5—bảng chính gom kết quả, raw audit giữ chi tiết. Trung bình4,0/5. Ưu tiên cải thiện: annotation quan hệ trước thử thêm heuristic; tách nguồn nhiễu và ngữ cảnh cần ngoại tri thức. Người dùng có thể xác minh bằng audit; kết quả âm được giữ nguyên.

## Đọc báo cáo MetaCLIP và đối chiếu hợp đồng encoder — metaclip_paper_contract_v1

Theo yêu cầu đọc báo cáo để tìm nguyên nhân, đã đối chiếu **MetaCLIP1** với **MetaCLIP2 Worldwide** đang dùng, bản arXivv2 và bản NeurIPS2025 chính thức (bản cuối có thêm các mục4.4/4.6, phụ lụcC–G nên không dùng riêng abstract hoặc nhầm số mục của bản đầu). Phạm vi đọc trọng tâm: mục3–4 và phụ lục triển khai/evaluation; references/checklist không được coi là bằng chứng thực nghiệm mới cho Fakeddit.

[MetaCLIP1, ICLR2024](https://arxiv.org/html/2309.16671v4) nghiên cứu curation/balancing dữ liệu pretrain với kiến trúc/lịch train kiểm soát. Thuật toán curation không phải bước chỉnh điểm inference; cảnh báo lọc text quá ngắn trong bài không tương đương quy tắc≥5 từ của cohort Fakeddit. Không có căn cứ từ đây để tự bỏ điều kiện5 từ hoặc thay cohort.

[MetaCLIP2, NeurIPS2025](https://papers.neurips.cc/paper_files/paper/2025/file/449fb670956a93b3d4d95167f72093e1-Paper-Conference.pdf) tập trung worldwide curation/training; alignment được đo trên cặp ảnh–text holdout (mục4.5), không là xác suất thật–giả. Mục4.4/phụ lụcE dùng MetaCLIP2 làm vision encoder trong MLLM có huấn luyện connector/finetuning, không phải chỉ đổi prompt cho embedding. Bài không cung cấp benchmark Fakeddit2/6-way hoặc xác nhận điểm text-text và quan hệ vector của dự án. Đây là giới hạn của bằng chứng trong paper, không phải chứng minh model không thể làm bài toán.

**Kiểm cấu hình thực tế, chưa phát hiện lỗi nạp theo contract được kiểm.** Model config đang cài khớp hash trong runtime lock và [OpenCLIP3.3.0 WorldwideH QuickGELU config](https://raw.githubusercontent.com/mlfoundations/open_clip/v3.3.0/src/open_clip/model_configs/ViT-H-14-worldwide-quickgelu.json):224px, output1024, QuickGELU, XLM-V vocab901629, context77, text24layer/16head/width1024, pooling EOS id2. [Triển khai Meta WorldWideCLIP](https://github.com/facebookresearch/MetaCLIP/blob/main/src/mini_clip/model_worldwide.py) cũng lấy hidden tại id2, không lấy token lớn nhất như CLIP BPE cũ. Probe42 chuỗi (36 descriptor hiện tại +6 tổng hợp gồm đa ngôn ngữ/phủ định) xác nhận tokenizer raw theo factory của Meta và wrapper hiện tại trả cùng token IDs; mỗi chuỗi đúng một EOS. Pool EOS khớp indexing tham chiếu. Cố tình dùng argmax-token-id thì sai42/42 probe; **pipeline hiện tại đã dùng EOS đúng**, không phải phát hiện42 lỗi trong dataset.

[Transform tác giả](https://github.com/facebookresearch/MetaCLIP/blob/main/src/mini_clip/transform.py) ở eval là bicubic resize cạnh ngắn/center-crop/RGB/CLIP normalization; runtime lock dự án ghi cùng policy224. Code `.eval().requires_grad_(False)` và unit-norm đã có, không thay model. Query/prototype cache native cùng checkpoint/tokenizer/config/context/dtype và cùng dependenciesCUDA/Pillow13.0.0; local runtime lockPillow10.2.0 khác runtime tạo cache, đã có guard từ RCA trước. Không gọi repr giống nhau là pixel-parity, không suy rộng probe tokenizer sang backbone numerical parity. Lượt này không đọc/hash lại weights hoặc chạy encoder thật; hash trọng số chỉ đối chiếu trong metadata, chưa phải xác minh độc lập với file phát hành.

**Vấn đề thiết kế được xác minh trực tiếp.** Zero-shot baseline hiện tại:

`z_c=.75*cos(v,p_image_c)+.25*cos(t,p_title_c)`

Nhánh tiêu đề là **text–text**. [Quick-start của Meta](https://github.com/facebookresearch/MetaCLIP/blob/main/README.md) tính similarity **image–text**. Việc mở rộng sang text–text có thể hữu ích nhưng là giả thuyết của dự án; paper không cung cấp phép chuyển nó thành confidence xác thực tin. Không nên mô tả baseline này như đang kiểm chứng claim hoặc suy luận ảnh có hỗ trợ nội dung tiêu đề.

Đo đủ1497 dev_model, permutation101 giữ nguyên mỗi ảnh và đổi title sang nhóm nguồn khác. Four-pair difference raw `f(v,t)-f(v,t_swap)-f(v_swap,t)+f(v_swap,t_swap)` có maxabs**1,11e-16**, bằng0 trong sai số số học; relation weight của weightedVT bằng0. Như vậy có cả hai input nhưng điểm vẫn là tổng hai nhánh độc lập. Kết quả tráo tiêu đề làm một số prediction thay đổi không tự chứng minh có tương tác; softmax hoặc argmax phi tuyến cũng không làm raw additive scorer thành quan hệ ngữ nghĩa. Few-shot VTR có block học từ r và được đánh giá riêng, không áp kết luận additive này cho head few-shot.

Một vấn đề lịch sử khác được xác nhận: normalize cosine **scalar** thành unit-vector làm mất độ lớn. Trên native query/prompt hiện tại, toàn bộ branch normalized-cosine trả1 cho mọi lớp, class-spread0; không thể phân biệt nhãn. `relation_cosine_distance` đã là đối chứng sửa từ trước; đây là audit lại lỗi cũ, **không phải nguyên nhân đang hoạt động trong weightedVT**, vì baseline không dùng branch đó. Tương tự, dùng `rho(text_description_image,text_description_title)` làm prototype cho `rho(image,title)` là chuyển miền chưa được tác giả MetaCLIP xác nhận. Các control cũ không được dùng lại làm main chỉ vì mang tên relation.

**Tín hiệu cặp tồn tại, nhưng khác tín hiệu thật–giả.** Dùng raw cosine `v·t` trên đúng1497 ID và cùng permutation101 với audit nhiệm vụ phụ:

| Đo lường chẩn đoán | Kết quả |
|---|---:|
| Mean cosine cặp gốc |0,22625|
| Mean cosine cặp tráo |0,12060|
| AUC gốc-vs-tráo, raw cosine |0,90587|
| AUC Real/Fake, score cố định `-cosine` |0,69350|
| Mean cosine True |0,26002|
| Mean cosine Satire |0,27443|
| Mean cosine Misleading |0,25864|

AUC gốc-vs-tráo biết nhãn **provenance tạo bởi phép tráo**, không có semantic annotation và không phải metric Real/Fake. Đây là một permutation cố định cho chẩn đoán, không CI hoặc mean/std nhiều grouping seed. AUC binary dùng truth source của cùng1497 ID, không chọn threshold, fit classifier, calibration hay tối ưu theo test. Được tính từ `diagnostics.npz` của audit và labels trong `title_pairing_v1/truth.json`, kiểm ID order trước. Các số có thể tính lại bằng rank-AUC/Mann–Whitney.

Đặc biệt, raw cosine có source-pair AUC0,906 cao hơn head provenance của thử pair_auxiliary_v1 khoảng0,63 trên **cùng cặp tráo**; không thể nói thêm head provenance đã sửa khả năng matching. Satire có mean cosine còn cao hơn True; vì vậy quy tắc mismatch→Fake không phù hợp như luật chung. Những bằng chứng này gợi ý lỗi gắn tín hiệu với taxonomy và cách fusion đáng ưu tiên hơn việc tiếp tục đổi backbone. Chưa tách đầy đủ nguồn nhiễu, lexical shortcut hoặc ngữ cảnh ngoài ảnh; chưa chứng minh một nguyên nhân duy nhất giải thích mọi lỗi.

**Kết luận triển khai.** Giữ encoder/checkpoint và phương án tốt nhất đã kiểm. Không có lỗi contract mới có bằng chứng để sửa model loader hoặc mã hóa lại dataset. Có bằng chứng zero-shot chính chưa đạt mục tiêu tương tác và một số giả định chuyển điểm chưa được kiểm chứng. Bước tiếp theo hợp lý là: annotation quan hệ trên tập nhỏ đã chuẩn bị; đối chứng matching dùng raw cosine trước khi thêm head; đánh giá quan hệ theo lớp thay vì map một chiều sang Fake; chỉ giữ cơ chế class-dependent nếu thắng cả additive và shuffle controls. Prompt phải tách dấu hiệu quan sát được khỏi thuộc tính xuất xứ không xác minh được bằng ảnh/tiêu đề. Chưa triển khai thêm heuristic/fusion mới trong lượt đọc paper và chưa tuyên bố tăng metric. Cũng cần gọi đúng các bảng trước: native v2 tốt hơn **các biến thể đã chạy**, không phải chứng minh tốt nhất mọi cách dùng DCLIP/Waffle; bản augmented_vt chỉ blend image anchors50/50 và giữ title anchors mới.

Sản phẩm: `tools/review_metaclip_contract.py --output <thư_mục_mới>`; artifact `artifacts/fakeddit_v3/result_audits/metaclip_paper_contract_v1/` có report/config/ID/fingerprint/source links, checksum và array cho replay, không copy ảnh/weights. Script từ chối ghi đè. Sáu test relations đạt, gồm rank-AUC hoàn hảo/đảo/tie/invalid input và những đối chứng additivity đã có. Ruff/compile đạt; source hash trong artifact giữ bản thực thi lúc đầu, sau đó script chỉ đổi lambda→def/format và thêm validation đầu vào AUC, không đổi tính toán trên input hợp lệ. Không có new encoding/training/remote job/test, không thay main hoặc ghi đè kết quả.

Tự đánh giá: accuracy4/5—paper/code/config và42 probe khớp, chưa numerical parity backbone mới; completeness4/5—đã tìm vấn đề có bằng chứng, chưa annotation semantic hoặc sửa được metric; clarity4/5—tách source matching/RealFake và lỗi lịch sử/đang hoạt động, bảng số cần đọc đúng task; actionability4/5—có script/artifact/lệnh và ưu tiên tiếp theo, chưa có phương pháp nâng cấp được xác nhận; conciseness4/5—gộp vào review chính, không thêm tài liệu trùng. Trung bình4,0/5. Ưu tiên tiếp là annotation và class-dependent relation có đối chứng, không tiếp tục dò prompt theo dev đến khi được điểm đẹp. Người dùng có thể kiểm bằng artifact; không cần chấp nhận một chẩn đoán chủ quan.

## Zero-shot có tương tác theo lớp — projected_relation_v1

Người dùng cho phép triển khai thử và kiểm chứng cơ chế quan hệ theo lớp. Lượt này **chỉ thử zero-shot**, không thay mô hình few-shot hoặc phương pháp chính. Giữ MetaCLIP2 Worldwide, native prompt bankv2, cohort1497 dev_model và binary anchors như baseline; không đọc train/support, không học classifier/gate/threshold bằng nhãn, không encode mới. Hai task2-way/6-way vẫn có scorer riêng;2-way không phải collapse argmax6-way.

**Giả thuyết.** Với anchor ảnh `a_c` và anchor tiêu đề `b_c` của lớp c, loại thành phần song song anchor khỏi từng vector đầu vào:

`u_c=v−(v·a_c)/(a_c·a_c)*a_c`

`w_c=t−(t·b_c)/(b_c·b_c)*b_c`

`R_c=cos(u_c,w_c)−cos(v,t)`

`z_c=.75*(v·a_c)+.25*(t·b_c)+lambda*R_c`

Cách tính so sánh hai vector **của cặp đầu vào** sau phép chiếu theo từng lớp, không tạo rho(text,text) rồi giả nó là prototype rho(image,text). Các dot/norm được khai triển giải tích, tránh tạo tensorN×C×D; test so với dựng vector tường minh đạt. Không normalize cosine scalar thành1. Không gán chiều match/mismatch cố định cho True/Fake và không gọi phép chiếu là entailment. Đây là giả thuyết hình học chuyển thể của dự án, chưa có semantic annotation chứng minh anchor thật sự tách được style và nội dung. Hệ số ba nhánh cố định, không gọi là learned gate hoặc xác suất modality đúng. Projection suy biến dùng correction0, lưu validity flag; không thay sample hoặc quota.

Trước khi chạy đã khóa đúng hai lambda0.1/0.25, image weight.75,5 permutation seed11/23/37/53/71 và ba mode cùng trọng số. Đối chứng gồm scalar cosine chung mọi lớp (không thể đổi argmax), chuyển điểmR_c sang lớp kế tiếp, và lấy relation term của sample khác nhưng giữ nguyên hai nhánh ảnh/tiêu đề. Phép tráo cuối là **can thiệp feature nội bộ**, không phải cặp đầu vào có nhãn thật mới. Four-pair audit tính lại nguyên scorer trên hai modality, giữ target/rival ban đầu khi đo margin; không báo Accuracy/F1 cho input bị tráo vì chưa có truth mới. Không dò tiếp trọng số hoặc đảo dấu sau khi thấy dev.

| Scorer | Lambda | 2-way Macro-F1 | 6-way Macro-F1 |
|---|---:|---:|---:|
| Baseline weightedVT |0|58,87%|45,23%|
| Projected relation |0,1|58,43%|43,90%|
| Projected relation |0,25|56,43%|42,05%|
| Scalar cosine chung mọi lớp |0,1 /0,25|58,87%|45,23%|
| Điểm quan hệ gán sang lớp kế tiếp |0,1|58,47%|45,37%|
| Điểm quan hệ gán sang lớp kế tiếp |0,25|59,34%|45,88%|
| Shuffle relation, mean5 permutation |0,1|58,23%|44,85%|
| Shuffle relation, mean5 permutation |0,25|57,92%|43,99%|

Đây là score deterministic trên toàn1497 dev; không tạo support-seed std giả.5 permutation của control không phải5 thí nghiệm train độc lập. Bảng giữ mọi trọng số/control, không lấy hàng59,34% hoặc45,88% để quảng cáo phương pháp: đó là control sai ánh xạ, chưa chứng minh cải thiện do quan hệ đúng.

**Có tương tác, nhưng chưa hữu ích.** Ở lambda.1, mean absolute class-discriminative four-pair interaction qua5 permutation bằng0,000331 cho2-way và0,000476 cho6-way; scalar control chỉ khoảng2e-17. Điều này xác nhận scorer mới không còn additive hoặc chỉ cộng hằng số chung. Tuy nhiên interaction không đồng nghĩa hiểu semantic hoặc tăng đúng nhãn. Candidate6-way không thắng shuffle control ở seed nào; binary thắng3/5(.1) và1/5(.25), không đạt screen5/5. Ở.1, recallReal binary giảm4,02 điểm %, False Connection six-way giảm5,22 điểm %; cả hai vượt giới hạn3 điểm %. Cả hai trọng số đều giảm Macro-F1, không qua mức tăng≥1 điểm %.

**Quyết định:** không promote; giữ baseline45,23% six-way và58,87% binary trong nhóm zero-shot additive này. Không sửa hoặc ghi đè main/few-shot/calibration/test. Kết quả chỉ bác bỏ cấu hình residual projection đã thử, không bác bỏ mọi phương pháp quan hệ. Cụ thể, giả thuyết loại hướng mô tả lớp rồi thưởng độ khớp phần còn lại chưa tạo được bằng chứng phân lớp hữu ích; control đảo lớp tốt hơn là lý do không nhận nó làm solution. Bước còn thiếu trước hướng tiếp là rà soát semantic relation và tính quan sát được của descriptor; chưa có annotation mới trong lượt này.

**Code/artifact:** thêm `projected_pair_scores` vào module có sẵn `src/fakeddit_v3/pair_structure.py`, không đổi các hàm thí nghiệm cũ. Config `configs/fakeddit_v3/projected_relation_v1.json`; runner `tools/try_projected_relation.py`; test `tests/test_projected_relation.py`. Kết quả `results/zero_shot/projected_relation/dev_n1497/projected_relation_v1/` có config/sourcehash/fingerprint/ID, truth riêng,34 score/metric record, contributions ba nhánh, validity, permutation và60 four-pair arrays. Dung lượng7,82MiB; không copy cache/weights. Tổng12 lần scorer native/control trên1497 mẫu khoảng0,085s, chỉ tính head trên feature local, không gồm encoder/replay và không phải latency end-to-end. Zero cell projection suy biến trên real dev; edge case suy biến được kiểm tổng hợp.

```bash
.venv/bin/python tools/try_projected_relation.py --output results/zero_shot/projected_relation/dev_n1497/<run_id_mới>
.venv/bin/python tools/try_projected_relation.py --output results/zero_shot/projected_relation/dev_n1497/projected_relation_v1 --review
```

Runner từ chối ghi đè. Audit lưu ở `artifacts/fakeddit_v3/result_audits/projected_relation_v1/review.json`: checksum,34 score/metric/branch replay,60 interaction replay, gain/recall-delta đối chiếu lại. Baseline hai task khớp mọi dự đoán reference, raw score trong tolerance1e-6. Sourcehash trong plan là phiên bản đã chạy; sau đó runner chỉ được bổ sung kiểm audit, không sửa scorer/config hoặc provenance lịch sử. Hợp đồng inference không nhận labels; integration thay toàn bộ nhãn dev xác nhận toàn bộ score/contributions/interactions/validity giữ nguyên, và chỉ đọc splitdev.5 test mới đạt: phép chiếu giải tích/tường minh, invariance phép quay chung, batch-independent, shared-shift control, suy biến, replay và overwrite guard. Tổng184 unit test đạt; một HTTP loopback test bị loại do sandbox từng chặn bind, không tính pass. Các test tổng hợp có nhãn thử, không mở test cohort thật. Ruff/compile/diff-check đạt, Graphify cập nhật AST526 nodes/1636 edges. Không tải weights, train, encode, gửi job hoặc mở test. Chưa tính xóa cụm/che ảnh hoặc calibration; `evidence_status=not_computed`, `calibration_status=not_fitted`.

Tự đánh giá: accuracy4/5—score/metric/interactions replay, chưa xác minh semantic truth; completeness4/5—đã triển khai và kiểm chứng đủ hai task/control, chưa có nâng cấp đạt tiêu chí; clarity4/5—phân biệt interaction với lợi ích và không gọi control tốt hơn là thành công, công thức cần đọc cùng code; actionability4/5—lệnh/artifact có sẵn, annotation semantic vẫn chưa thực hiện; conciseness4/5—tái dùng module và gom báo cáo, lưu đủ control nên artifact7,82MiB. Trung bình4,0/5. Ưu tiên tiếp theo: annotation quan hệ theo lớp, rồi mới chọn objective/descriptor tương ứng; không tiếp tục sửa trọng số để tìm điểm đẹp trên cùng dev. Người dùng có thể kiểm lại bằng audit và giữ kết quả âm này khi đánh giá hướng tiếp.

## Các bài metric cao: supervision và CLIP là hai trục khác nhau

Đối chiếu nguồn chính theo yêu cầu tìm hiểu các bài đi trước; chưa thống kê toàn bộ literature để tuyên bố tỷ lệ “đa số”. Ba ví dụ trực tiếp trên Fakeddit:

| Nguồn chính | Encoder/cơ chế | Học bằng nhãn Fakeddit | Kết quả tác giả báo cáo |
|---|---|---|---|
| [Fakeddit, LREC2020, mục4/bảng4](https://arxiv.org/html/1911.03854v2) | Pretrained BERT-Large + ResNet50 features; dense trainable, maximum fusion, softmax classifier; không CLIP | Có, dense/classifier, tối đa20 epoch, tune validation | Test Accuracy89,09% binary và85,88% six-way |
| [Setiawan et al., PLOS ONE2025, Experiments/table1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12173408/) | CLIP đóng băng, ghép feature ảnh/title, chỉ train MLP | Có; cấu hình đầu8000 train random/3502 eval random; bài còn cấu hình4000/4000 riêng | Binary Accuracy81,32% trong phần mô tả cấu hình đầu; bảng1 làm tròn0,813 |
| [Liu et al., Entropy2023, mục4.4/bảng1–2](https://www.mdpi.com/1099-4300/25/4/614) | ResNet152/BERT-based transformer, caption + global/object features, supervised fusion; CLIP dùng cho phân tích similarity ở mục4.6 | Có; bảng1 ghi563523 train/59283 validate/59257 test; Adam/batch32 | Accuracy92,51% binary và90,57% six-way |

Không gọi dense/head training là huấn luyện lại backbone; không suy từ việc paper dùng Adam sang kết luận mọi pretrained parameter đều được unfreeze nếu tác giả chưa nêu rõ. Điểm chung của những ví dụ là **task-specific supervision**, không phải tất cả đều bỏ CLIP. CLIP đóng băng + head supervised vẫn là supervised learning, không zero-shot. Số lượng8000/4000 hoặc563523 mẫu cũng khác128/384 support hiện tại. Các con số là tác giả tự báo cáo trên protocol của họ, chưa tái lập local.

Với [MIAN IJCAI2025](https://ijcai.org/proceedings/2025/883), mô hình dùng pretrained BERT/ViT và học attention/fusion/classifier; bảng kết quả chính trên Weibo/GossipCop/PolitiFact. Bảng bổ sung Fakeddit tập trung True/False Connection/Manipulation và binary detection; không lấy87% Avg. ở bảng đó làm full6-way Macro-F1 hoặc nhầm những số93% ở Weibo thành Fakeddit. Đây là ví dụ cần đọc task/dataset trước khi lấy số benchmark.

Hàm ý cho dự án: zero-shot vẫn là chế độ không dùng nhãn train để fit quyết định; few-shot có học head từ support; nếu dùng toàn2999 nhãn train thì phải đặt **supervised reference** riêng, không gọi few-shot64 hoặc zero-shot. Chưa chạy reference2999 hoặc fine-tune backbone trong lượt nghiên cứu này. So sánh đúng cần cùng task, ID/split, label budget và metric; Accuracy90% của paper khác cohort không phải bằng chứng model hiện tại có lỗi hoặc cam kết dự án sẽ đạt90%. Đồng thời, chưa có thực nghiệm kiểm soát nào tách riêng hiệu quả của label budget với kiến trúc/prompt, nên không quy toàn bộ chênh lệch chỉ cho train.

Tự đánh giá: accuracy4/5—đọc phương pháp/split/metric từ nguồn chính, chưa tái lập; completeness4/5—có ví dụ dùng/không dùng CLIP và frozen-head supervised, chưa systematic review toàn bộ papers; clarity4/5—tách hai trục encoder/supervision, table1 PLOS cần đọc đúng cấu hình vì bài có nhiều lượt; actionability4/5—xác định supervised reference là nhánh riêng có thể kiểm, chưa chạy; conciseness4/5—gom vào review hiện tại, không tạo file nghiên cứu rời. Trung bình4,0/5. Ưu tiên là đối chứng label-budget cùng cohort nếu tiếp tục nghiên cứu, không dùng paper score như kết quả local. Người dùng có thể kiểm qua link và bảng gốc.

## Chuyển thể feature adapter và cosine head — adapter_cosine_v1

Sau [đối chiếu paper/code](FAKEDDIT_RESEARCH.md#clip-cho-tin-tức-meme-và-quan-hệ-không-tường-minh--rà-ngày-02122026), người dùng cho phép triển khai thử. **Đã chạy đủ hai task, năm support seed, không vượt baseline.** Không thay main, zero-shot, calibration hoặc demo. Đây là thí nghiệm few-shot chuyển thể một phần MemeCLIP, không phải tái lập bài gốc.

Giữ cache frozen MetaCLIP2 Worldwide/study v3, cohort1497 dev_model, nguyên support ID11/23/37/53/71 từ `relation_learning_v1`. Binary học trực tiếp128 support (64 mỗi lớp), six-way384 support (64 mỗi lớp); không collapse nhãn dự đoán sáu lớp để thay binary. Không mở cal/test, không tải backbone, truy cập ảnh hoặc mã hóa mới. Head chỉ nhận feature; predict không nhận nhãn. Fit không nhận dev; epochs cố định, không chọn epoch theo dev.

**Kiến trúc thử:** `a=unit(v+.2*U_i(dropout(ReLU(D_i(v)))))`, tương tự text; bottleneck8, up-projection khởi tạo0, không bias, dropout.1. Nhánh image/title dùng a/b, nhánh relation dùng `unit(a*b)`; ba logit cộng với trọng số cố định1/3, scale30. Không có learned gate. Cosine mode chuẩn hóa weight từng lớp, linear mode giữ weight tự do; vector đầu vào đều chuẩn hóa. Image/title weight khởi tạo bằng native anchors đúng không gian; weight product khởi tạo ngẫu nhiên theo seed, không giả vector text là prototype product. Nhánh này chỉ dùng product để kiểm giả thuyết adapter, không thay định nghĩa `r=[abs(v-t),v*t,cosine]` của các phương án cũ.

Đối chứng additive dùng relation-logit bằng trung bình `a@W_r.T` và `b@W_r.T`, không chuẩn hóa chung a+b; vì vậy vẫn dùng đủ weight nhưng không tạo cross-input interaction. Test four-pair xác nhận additive interaction≈0, product khác0 trên dữ liệu giả. Đối chứng frozen adapter giữ hai up-projection0, chỉ học classifier, tương đương không học adapter. Ba mode có adapter cùng38.912 tham số binary/51.200 six-way; frozen control chỉ6.144/18.432 tham số được học (tổng tensor vẫn38.912/51.200). Không gọi frozen control là ngang số tham số học.

AdamW LR.001,120 full-support epochs, weight_decay .01/.1, clip gradient5. Tám cấu hình cho mỗi task, mỗi cấu hình đủ năm seed: **80 head**, không chọn seed tốt nhất. Bộ hyperparameter được ghi vào config trước chạy, không dò thêm sau khi có dev. Baseline semantic-covariance được replay từ artifact cùng support, không retrain; thời gian fit baseline ghi0 kèm lý do historical replay, không diễn giải là baseline train miễn phí hoặc so chi phí train ngang nhau.

Macro-F1 dev, **mean ± sample std**, đơn vị %:

| Phương án | Weight decay | 2-way | 6-way |
|---|---:|---:|---:|
| Baseline semantic-covariance | — |72,96 ±2,25|76,19 ±0,78|
| Adapter, additive cosine |.01|67,65 ±0,73|70,02 ±0,70|
| Adapter, additive cosine |.1|67,71 ±0,76|69,85 ±0,78|
| Adapter, product linear |.01|68,82 ±1,15|72,65 ±1,11|
| Adapter, product linear |.1|68,84 ±1,11|72,69 ±1,18|
| Adapter, product cosine |.01|69,16 ±0,96|72,21 ±0,88|
| Adapter, product cosine |.1|69,18 ±0,95|72,25 ±0,92|
| Không học adapter, product cosine |.01|71,65 ±1,33|72,78 ±0,96|
| Không học adapter, product cosine |.1|71,68 ±1,34|72,76 ±0,97|

**Phân tích:** product tốt hơn additive ngang capacity trong lượt này, nhưng bản có adapter vẫn thấp hơn baseline ở cả5/5 seed cho cả hai task. Cosine so với linear không tăng nhất quán: binary cao hơn một chút, six-way thấp hơn. Bản không học adapter còn tốt hơn bản học adapter. Cả80 head đạt100% Accuracy trên chính support ở eval mode; final training CE trung bình theo mode khoảng.0036–.1386. Đây là dấu hiệu phù hợp với quá khớp/thiên lệch quyết định chưa phù hợp dưới ngân sách nhỏ, không chứng minh chắc một nguyên nhân duy nhất. Không suy rằng dataset sai, encoder hỏng hoặc mọi adapter đều vô ích.

Ở product-cosine wd.1, binary giảm3,78 điểm % Macro-F1, recallReal giảm5,06 điểm % và Fake giảm2,87 điểm %. Six-way giảm3,94 điểm %, recallTrue giảm11,57 và Imposter giảm14,48 điểm %, trong khi False Connection tăng1,61, Manipulated tăng0,96, Misleading tăng0,88 và Satire giảm0,56. Lợi ích cục bộ không bù được đánh đổi. Paired group-bootstrap200 lần trên ID dev, trung bình đủ năm support seed, CI95 cho chênh lệch Macro-F1 là [-5,25;-2,60] điểm % binary và [-5,23;-2,95] six-way. Bootstrap điều kiện trên các seed đã có; không xác nhận độc lập sau nhiều lượt xem dev.

Không cấu hình nào qua screen đã chốt (mean≥+1 điểm %, thắng≥4/5 seed, mọi lớp recall giảm không quá3 điểm %). **Không promote.** Không tăng rank, thêm Transformer/gate hoặc dò epoch ngay sau kết quả âm. Giữ ứng viên chính hiện tại; chưa có phương pháp nâng cấp zero-shot hoặc giải thích được xác nhận từ thí nghiệm này.

**Code và sản phẩm:** `src/fakeddit_v3/adapter_cosine.py`, `tools/try_adapter_cosine.py`, `configs/fakeddit_v3/adapter_cosine_v1.json`, `tests/test_adapter_cosine.py`. Kết quả `results/few_shot/adapter_cosine/dev_n1497_shot64/adapter_cosine_v1/` dung lượng23.509.886 bytes (~22,42MiB), có plan/support/fingerprints/sourcehash/runtime,80 model NPZ không pickle,10 baseline head, raw logits/contributions, truth riêng, permutation/swap predictions, Accuracy/Balanced Accuracy/recall/confusion mỗi seed, mean/std, chi phí và comparison/bootstrap. Không đánh giá Accuracy/F1 cho cặp tráo vì không có nhãn mới được xác minh. Không sao chép ảnh hoặc feature cache vào results.

Tổng fit80 head khoảng26,88s CPU trong môi trường lượt chạy, không gồm đọc cache, bootstrap, replay hay encoder; không phải latency end-to-end. Inference time từng head được lưu trong `runs.json`. Ba đóng góp là đại lượng tính toán, chưa phải kiểm chứng nguyên nhân ngữ nghĩa. `evidence_status=not_computed`, `calibration_status=not_fitted`; chưa chạy xóa cụm/che vùng hoặc integration demo.

```bash
.venv/bin/python tools/try_adapter_cosine.py --output results/few_shot/adapter_cosine/dev_n1497_shot64/<run_id_mới>
.venv/bin/python tools/try_adapter_cosine.py --output results/few_shot/adapter_cosine/dev_n1497_shot64/adapter_cosine_v1 --review
```

Runner từ chối ghi đè. Replay xác nhận90 metric record,80 head,80 branch sums và80 swapped predictions; summary và bootstrap/screen được tính lại không fit. Audit ở `artifacts/fakeddit_v3/result_audits/adapter_cosine_v1/` có `review.json` và support accuracy từng model. Khóa fingerprint train/dev, cohort, encoder và group disjoint; sau lượt chạy bổ sung guard so encoder prototype/query và lưu prototype fingerprint cho lượt sau, không đổi model/training/scorer. Guard này cũng đã đối chiếu trên artifact đã chạy: đạt; prototype fp `ba57985c125a781f788d55cb221a4318a5c95adca3ac84940e27157c08514ef9`. Sourcehash trong plan giữ nguyên phiên bản đã thực thi, không viết lại provenance cũ.

**Kiểm tra:** test mới được viết trước module (RED vì chưa có module), sau đó4 test đạt, bao gồm deterministic/replay, branch sums, eval/batch behavior, identity initialization, additive/product interaction, invalid input, sai encoder, cấm test, overwrite và runner đổi toàn bộ nhãn dev nhưng logits/contributions/swap predictions không đổi. Coverage mới92% ở lượt trước bổ sung guard (module96%, runner91%); không gọi đây là coverage toàn dự án. Tổng188 test đạt trước guard,4 test liên quan chạy lại đạt sau guard. Một HTTP loopback test bị loại vì sandbox đã chặn bind, không tính pass; các test có tên test split chỉ dùng fixture giả. Ruff/compile/diff-check đạt; Graph AST cập nhật538 nodes/1655 edges. Không commit, push hoặc remote job.

Tự đánh giá theo agent-self-evaluation: accuracy4/5—head/metric/branch và bootstrap replay được, chưa xác minh semantic relation; completeness4/5—đủ hai task/seed/ablation, chưa cải thiện được metric; clarity4/5—phân biệt chuyển thể và paper, không gọi few-shot là zero-shot; actionability4/5—có runner/config/audit và quyết định không promote, chưa có ứng viên mới thắng; conciseness4/5—giữ review và cây result chung, phải đọc đủ các đối chứng. Ưu tiên tiếp theo là challenge quan hệ có nhãn rà soát và kiểm thiên lệch quyết định, không tăng số cấu hình chỉ để tìm điểm đẹp.

## Chẩn đoán điểm nghẽn từ lỗi ghép cặp và rà ảnh che nhãn — bottleneck_v1

Người dùng đồng ý dừng thêm kiến trúc để kiểm nguyên nhân. Lượt này **không fit hoặc chạy encoder mới**: phân tích lại196 score record của đối chứng OpenAI/MetaCLIP, cùng1.497 dev, cùng prompt/support/seed, kiểm metric và identity. Nhìn trực tiếp12 ảnh thuộc cohort đã chuẩn bị; không đọc dataraw/data_process, weights, test hoặc chạy job. Không thay nhãn và không tuyên bố assistant là nguồn nhãn chuẩn.

### Đổi backbone: tác dụng khác nhau theo task và chế độ

Giữ C1 binary/C100 six-way cho cả hai backbone và cả ba họ head, không lấy C/seed tốt nhất. Hai backbone khác dimension768/1024 và preprocessing/tokenizer tương ứng; đây là đối chứng đổi backbone trong pipeline, không tách riêng tác dụng pretraining với kiến trúc/dimension. Đơn vị Macro-F1 là%; chênh lệch/CI là điểm phần trăm.

| Task/chế độ/head | MetaCLIP2 | OpenAI CLIP | Chênh lệch | CI95 ghép theo group | Seed thắng |
|---|---:|---:|---:|---:|---:|
|2-way zero weightedVT|58,87|58,22|−0,65|[−4,56;3,20]|—|
|2-way few VT raw|69,31|72,89|+3,58|[2,05;5,06]|5/5|
|2-way few VTR raw|70,33|73,35|+3,02|[1,56;4,76]|5/5|
|2-way few semantic-covariance|72,96|74,74|+1,78|[0,20;3,23]|4/5|
|6-way zero weightedVT|45,23|35,92|−9,31|[−11,93;−6,89]|—|
|6-way few VT raw|70,75|71,40|+0,65|[−0,64;1,97]|4/5|
|6-way few VTR raw|74,13|74,91|+0,78|[−0,65;2,08]|5/5|
|6-way few semantic-covariance|76,19|76,60|+0,41|[−1,12;1,95]|3/5|

Few-shot primary mean±sample std: binary72,96±2,25 →74,74±1,59; six-way76,19±0,78 →76,60±0,37. Nhận định chung “đổi backbone không giúp” cần thu hẹp: **có tín hiệu lợi ích ở few-shot binary**, rõ ở các head tuyến tính; chưa thấy tăng chắc ở six-way, và zero-shot six-way giảm rõ. Không tự promote: primary binary chưa qua screen lịch sử5/5 seed, six-way mean tăng dưới1 điểm %. Không đổi screen sau khi thấy số. Các số metric là kết quả đã có; đóng góp mới của lượt này là đối chiếu lỗi/CI/khả năng sửa bằng head và rà input, không phải thực nghiệm encoder mới.

Bootstrap200 lần resample group dev, giữ nguyên pairing và đủ năm support seed trong mỗi lần. Không gộp7.485 sample-seed thành7.485 mẫu độc lập. CI điều kiện trên seed đã khóa, chưa hiệu chỉnh multiple comparisons và trên dev đã xem nhiều lần: không diễn giải thành xác nhận cuối cùng. Zero deterministic không tạo support-seed std giả.

### Lỗi nào chung backbone, lỗi nào đổi head được?

“Primary” là semantic-covariance C cố định. “Các head cố định” gồm VT/VTR/semantic-covariance, cùng C, năm seed:15 head/backbone/task. Không đưa cả grid C hoặc ứng viên mới vào để làm đẹp độ phủ.

| Chẩn đoán theo ID |2-way|6-way|
|---|---:|---:|
|Cả hai primary sai ở mọi seed|81|60|
|Meta primary luôn sai, OpenAI đúng ít nhất một seed|57|65|
|OpenAI primary luôn sai, Meta đúng ít nhất một seed|43|68|
|Cả hai primary đúng ở mọi seed|901|715|
|Không head nào trong30 head cố định dự đoán đúng|38|28|
|Meta primary luôn sai nhưng có head khác cùng Meta dự đoán đúng|66|52|
|OpenAI primary luôn sai nhưng có head khác cùng OpenAI dự đoán đúng|46|50|

Các hàng không phải partition loại trừ nhau để cộng thành1.497. Ví dụ125 ID six-way Meta primary luôn sai gồm60 lỗi chung+65 được OpenAI sửa ở ít nhất một seed;52/125 lại được một head Meta khác sửa. Vì thế chưa thể gán toàn bộ lỗi cho thiếu thông tin trong representation. Đây cũng **không chứng minh** chỉ cần chọn head theo từng mẫu là có điểm cao: biết head nào đúng đang dùng ground truth. Không báo oracle coverage như Accuracy triển khai hoặc dùng các nhãn dev để học router.

Trên60 lỗi chung primary six-way, nhãn chuẩn đứng thứ2 trong93/300 lượt Meta và107/300 OpenAI; đứng thứ3 trở xuống207/300 (69%) và193/300 (64,33%). Các lượt lặp cùng ID qua năm seed. Như vậy riêng nhóm khó này không chỉ là đổi chỗ hai nhãn gần nhất. Rank không phải confidence đã calibration; tie dùng strict-greater/optimistic rank được ghi rõ. Không suy tỷ lệ đó ra toàn bộ dataset.

### Rà12 cặp input trước khi xem nhãn/dự đoán

Chọn bằng hash cố định, hai ID/source class; mỗi lớp yêu cầu một lỗi chung primary và một bất đồng backbone. Manipulated không có lỗi chung primary nên một slot fallback cùng lớp được log trước: tổng5 lỗi chung,6 bất đồng,1 fallback. Không thay ảnh lỗi hoặc đổi quota âm thầm. Đây là mẫu chẩn đoán có chủ đích, **không ước lượng tỷ lệ lỗi nhãn/khả năng quan sát của toàn dataset**.

`review_packet.json` chỉ lộ mã R01–R12, ảnh và tiêu đề; thứ tự được hash trộn sau stratification, không xếp theo class. Assistant xem từng ảnh, ghi observation/candidate labels/reason_codes và bất định, seal notes trước khi mở `review_key.json`. Hash cả12 ảnh khớp prepared input. Kiểm hash chỉ chứng minh ảnh hiện tại khớp artifact đã chuẩn bị, không chứng minh URL nguồn ban đầu chưa đổi hoặc nhãn nguồn đúng. Không gọi đây là independent human ground truth; assistant có thể đã gặp mẫu trước, và không xem đầy đủ chuỗi animation nếu ảnh động.

| Mã | Quan sát ghi trước mở nhãn | Nhãn nguồn sau mở | Hàm ý, không phải sửa nhãn |
|---|---|---|---|
|R01|Cầu/sương ghép mặt và kính; câu đùa nhân cách hóa sương|Manipulated|Composite nhìn thấy được; cả hai primary đúng5/5. Slot fallback có log.|
|R02|Nhà gỗ cũ; “wafu club” thiếu tham chiếu giải nghĩa|Satire|Không suy satire từ cosine hoặc độ cảm xúc; cần ngữ cảnh.|
|R03|Ảnh reaction/khung phim với tiêu đề sự kiện có sắc thái mỉa mai|False Connection|Cả hai primary đoán Imposter5/5; tương tác có thể không literal nhưng taxonomy khác nhau.|
|R04|Chân dung dạng ảnh bắt giữ; không có thông tin xác minh vụ việc|Imposter|Cả30 head cố định đều sai, primary đềuTrue; input chưa xác định được nhãn xuất xứ. Không khẳng định nhãn nguồn sai.|
|R05|Chân dung kiểu lịch sử không chứng minh chuyện hàng xóm/chặn driveway|Misleading|Primary cùng đoánImposter; có head khác dự đoán đúng. Phân biệt nhận ra thiếu bằng chứng và gán đúng taxonomy.|
|R06|Hố/công trình, không xác định được brass object/ngăn kéo nói trong tiêu đề|Imposter|Cần kiểm bài gốc/attachment; chưa có bằng chứng pipeline đã ghép nhầm.|
|R07|Biểu thức máy tính giống mặt, ảnh–tiêu đề phối hợp có nghĩa|True|Cả30 head đều sai; primary cùngFalse Connection5/5. Không mặc định hài/pareidolia phải thuộcFake.|
|R08|Chữ bảng quảng cáo trùng tiêu đề; không biết ngữ cảnh đăng|Satire|Khớp chữ không xác nhậnReal; nghĩa hài phụ thuộc ngữ cảnh.|
|R09|Người mặc bảo hộ; tiêu đề rất mơ hồ về sự kiện|Manipulated|Rà ảnh không xác thực được chỉnh sửa; không đổi nhãn theo trực giác assistant.|
|R10|Hình điện thoại/cutout động với câu về cảnh xe buýt lịch sử|False Connection|Có khả năng meme phi literal, không được tự quy mọi composite sangManipulated.|
|R11|Ảnh trang có headline trùng tiêu đề và logo nhà xuất bản|Misleading|Meta đúng5/5, OpenAI3/5; nhìn thấy headline không kiểm chứng nội dung, xuất xứ hoặc tính gây hiểu nhầm.|
|R12|Ảnh cá mập nhỏ trên dây/móc câu phù hợp tiêu đề|True|Quan hệ literal dễ thấy; chưa xác minh mọi chi tiết provenance.|

Ứng viên nhãn trong notes là phỏng đoán/khả năng, không dùng để tính assistant accuracy hoặc thay nhãn. Chưa tìm lại post gốc hay có hai người gán nhãn độc lập, nên **chưa xác nhận data sai**. Điều đã thấy trực tiếp là đối chiếu độ khớp và dự đoán taxonomy nguồn không phải cùng một việc. R07 là ca rõ để kiểm chất lượng biểu diễn/cách phân lớp tiếp; R04/R06/R11 cần evidence nguồn để phán xét nhãn. Không sửa dataset vì model và assistant bất đồng nguồn.

### Quyết định sau chẩn đoán

1. **Không đổi toàn bộ backbone.** Giữ MetaCLIP cho zero-shot/six-way hiện tại. OpenAI là ứng viên riêng có căn cứ cho few-shot binary, cần xác nhận theo protocol khóa; không gộp hai backbone hoặc dùng metric task này biện minh cho task kia.
2. **Không tiếp tục thêm module chỉ vì có paper.** Tách lỗi ánh xạ/nhạy support, lỗi quan hệ phi literal và nhãn cần thông tin nguồn. Bằng chứng hiện có chỉ ra điểm nghẽn hỗn hợp, chưa quy được bao nhiêu phần trăm nguyên nhân cho model/data/prompt.
3. **Giữ task phân loại nguồn và đánh giá quan hệ riêng.** Nếu làm challenge được rà soát tiếp, lưu sidecar annotation/provenance mới, giữ nguyên sáu nhãn gốc và cohort; không biến matching thành nhãnFake hoặc lọc mẫu khó để tăng điểm. Đánh giá có reviewer độc lập và truy nguồn vẫn chưa hoàn tất.

**Artifact/code:** `tools/diagnose_bottleneck.py` và `tests/test_bottleneck_diagnosis.py`. `results/method_comparison/bottleneck/dev_n1497/bottleneck_v1/` khoảng1,45MB có8 so sánh, per-ID error audit, plan/fingerprint/support/hash, metric verification196, packet che nhãn và key tách riêng. Notes được seal tại `artifacts/fakeddit_v3/result_audits/bottleneck_blind_v1/`; bản mở nhãn/rank audit tại `.../bottleneck_unblinded_v1/`. Không nhân bản scores/cache/ảnh vào result. Plan giữ sourcehash phiên bản execute lúc đầu; bổ sung finish-review sau đó chỉ thêm bước join audit, không viết lại provenance hoặc metric cũ.

```bash
# Chỉ đọc prediction artifacts; chọn output mới, không train/inference.
.venv/bin/python tools/diagnose_bottleneck.py --output results/method_comparison/bottleneck/dev_n1497/<new_id>
# Chỉ chạy sau khi đã ghi và seal observations, không dùng key để viết lại notes.
.venv/bin/python tools/diagnose_bottleneck.py --finish-review results/method_comparison/bottleneck/dev_n1497/bottleneck_v1 --output artifacts/fakeddit_v3/result_audits/<new_unblind_id>
```

Ba test synthetic đạt, coverage runner89%: pairing/bootstrap theo group, identity/reversal/zero delta, phân biệt primary-hard với oracle head coverage, integration replay64 record giả, packet không có nhãn/dự đoán, unblind không sửa nhãn, mismatch fingerprint và overwrite guard. Ruff/compile/diff-check đạt; không chạy lại toàn suite vì không sửa source pipeline. Graph src538 nodes/1655 edges không đổi; đã dùng query để xác định các runner/evaluation liên quan. Main, calibration, evidence và test không thay đổi.

Tự đánh giá theo agent-self-evaluation: accuracy4/5—196 metric replay và paired analysis có artifact, nhãn ngữ nghĩa chưa được xác minh độc lập; completeness4/5—đủ so backbone/head và rà12 ảnh che nhãn, phần reviewer độc lập/truy post gốc chưa thực hiện; clarity4/5—tách zero/few và oracle/metric triển khai, cần đọc giới hạn bootstrap; actionability4/5—đủ script/packet/decision theo task, chưa có nâng cấp được xác nhận mới; conciseness4/5—gộp vào review chính và hai audit nhỏ, phần case review vẫn dài. Ưu tiên cải thiện là xác minh nhãn cần nguồn và challenge được gán nhãn độc lập, không thêm grid mới vào dev đã dùng nhiều lần.

## Kiểm toán trước khi sửa phương pháp — pipeline_integrity_v1

Theo yêu cầu kiểm tra kỹ trước khi tìm cách fix, lượt này **không sửa phương pháp, head, prompt, checkpoint, cohort hoặc nhãn**. Kiểm kỹ thuật toàn bộ train/dev đã chuẩn bị và các kết quả hỗ trợ đọc được; không tuyên bố đã kiểm chứng ngữ nghĩa toàn bộ dataset. Không mở dataraw/data_process, TSV nguồn, real test, credentials hoặc weights backbone. Không fit, encode mới, tải, upload hoặc gửi job.

**Báo cáo tổng hợp cuối lượt:** `artifacts/fakeddit_v3/result_audits/pipeline_integrity_final_v1/report.json` (gộp summary ban đầu và kiểm thêm role/within-train). Trạng thái `audit_completed_with_findings_not_all_clear`: đã hoàn tất lượt kiểm trong phạm vi này, **chưa được coi là mọi thứ đều ổn**.

### Phần đã kiểm lại

| Mục | Phạm vi và bằng chứng |
|---|---|
|Dataset/ảnh|Đủ5.996 bản ghi:2.999 train và2.997 validate;1.497 dev_model/600 cal_fit/450 cal_eval/450 dev_review. Decode ảnh, hash byte/pixel, EXIF/kích thước, ID, group, text và sidecar nhãn khớp. Không thấy duplicate ID/text casefold/pixel chính xác trong/giữa train–dev. 5.511 JPEG/485 PNG. Không có ảnh decode lỗi; điều này chưa chứng minh ảnh chứa nội dung hữu ích.|
|Điều kiện tiêu đề|Toàn5.996 mẫu đạt≥5 từ theo english_words_v2. Tokenize lại không truncation: tối đa73/77 token, EOS2 đúng. Không phải điều kiện “hơn5”; đúng yêu cầu “ít nhất5”.|
|Cache MetaCLIP|Cả5.996 cặp feature1024 chiều hữu hạn/unit norm; thứ tự ID, tiêu đề, hash ảnh khớp dataset. Fingerprint và encoder của train/dev/prototype khớp; labels không nằm trong encoder identity. Không xác minh lại numerical forward với weights trong lượt này.|
|Cache OpenAI|Kiểm toàn3.268 cặp (1.497 dev+1.771 hợp support),768 chiều, đúng ID/nội dung/fingerprint/prototype, hữu hạn/unit norm. Tokenize lại đủ context: tối đa72/77, không overflow. Historical forward parity1,34e-5 được ghi là bằng chứng cũ, không gọi là forward mới.|
|Support|Chọn lại từ train theo code/protocol và đối chiếu khớp hoàn toàn ID/thứ tự: năm seed11/23/37/53/71,64 mỗi lớp;128 binary/384 six-way. Không có dev làm support hoặc group lặp trong support.|
|Metric độc lập|Tính lại bằng scikit-learn **2.971 bản ghi từ13 nhóm thí nghiệm** có score/truth schema phù hợp1497-dev: Macro-F1/Accuracy/Balanced Accuracy/recall/confusion đều khớp. Giữ đúng hard routing so với soft argmax, binary suy từsix và binary trực tiếp. Replay số học của score can thiệp vẫn không biến cặp tráo thành dữ liệu có truth mới.|
|Head/calibration|Nạp năm native head, replay20 tổ hợp seed×role và tổng alpha×branch khớp logit; kiểm lại NLL/Brier/ECE cal_eval đủ năm seed và identity weights/model/calibration. Support/calibration/dev_model phân vai đúng. Seal bundle/protocol hợp lệ. Chưa gọi encoder live.|
|Source/kiểm thử|Wheel build từ bản sao source tạm đạt; compile đạt.194 test trong sandbox đạt, thêm test HTTP loopback chạy riêng ngoài sandbox đạt sau khi được phép: **195 test khác nhau đạt**, không bỏ HTTP khỏi kết luận. Coverage `src/fakeddit_v3`86,22%, không phải100% và không bao gồm mọi tool audit.|

Source inspection xác nhận encoder eval/no-grad, tokenizer/context guard; `r` gồm abs/product/cosine; scaling/covariance và học head dùng support. Native semantic-covariance là phương án đã chọn, không phải learned gate; zero weightedVT có relation weight0 nên không mô tả nó như đã hiểu tương tác. Temperature không đổi argmax. Nhãn dự đoán và evidence status độc lập. Kiểm AST hẹp113 file Python source/tool không thấy literal credential assignment theo rule hoặc builtin eval/exec; không đọc credential state và không gọi đây là chứng nhận bảo mật toàn diện. Static type checker chưa cấu hình, không đánh dấu type-check pass.

### Những vấn đề thực sự tìm thấy, chưa sửa

**1. Exact dedup chưa đủ cho độc lập ảnh.** Đã so8.988.003 cặp train×dev bằng dHash64 threshold4 bit, ra29 ứng viên. Xem trực tiếp đủ29 cặp:4 cùng ảnh khác resize/nén/tone,2 cùng ảnh nền với chỉnh sửa nội dung,23 collision không cùng ảnh. Không xóa29 mẫu theo hash; không gọi mọi shared family là sai nhãn.

|Train ID → dev ID|Quan sát|Role dev|Seed support có train ID|
|---|---|---|---|
|6n1ai7 →85ctbn|Cùng ảnh mèo trong bồn|dev_review|six11|
|6trypf →93z1o0|Cùng poster khác kích thước|cal_eval|Không thuộc support đã khóa|
|6pje70 →254eu2|Cùng poster người áo đỏ|cal_fit|binary37 vàsix37|
|2bbci8 →cj3qjkj|Cùng ảnh thằn lằn; dev ghép thêm đồ vật|dev_model|binary11/71 vàsix37/53|
|cac1oa →b4hz9v|Cùng đàn cá đuối, khác tone|dev_model|six53|
|dn8mj8l →d3iqlli|Cùng nền tòa nhà/album; khác chi tiết ghép|dev_model|Không thuộc support đã khóa|

Cặp thằn lằn có nhãnTrue/Manipulated khác nhau là điều có thể hợp lý vì một bản đã chỉnh sửa; vẫn cần phân biệt family overlap với sai nhãn. Quan hệ train–cal_fit/dev_review cần được ghi khi đánh giá độ độc lập. Không suy rằng6 cặp này giải thích toàn bộ điểm thấp; overlap còn có thể làm đánh giá lạc quan hơn. Screen này không bảo đảm bắt hết crop/biến thể/ngữ nghĩa trùng.

**Đã kiểm thêm trước khi chốt:** dùng cùng dHash cho các cặp within-train và các cặp dev khác role. Có25 ứng viên within-train và8 ứng viên cross-role, đã xem đủ bằng ảnh; các ảnh đã xem ở nhóm trước được tái sử dụng để đối chiếu, không gán theo cosine. Within-train:2 cặp cùng ảnh,2 họ ảnh chỉnh sửa,21 collision; không cặp liên quan nào cùng xuất hiện trong một support seed đã khóa của cả hai task, nên chưa có bằng chứng OOF leakage từ4 cặp này ở các support đó. Cross-role: `baz1fw`(dev_model)–`8fdhh5`(cal_eval) cùng ảnh ba chân dung; `8l0z20`(cal_eval)–`dt5jt4o`(dev_model) cùng cảnh phim có một bản ghép; `4tp2pu`(dev_model)–`3e2ew6`(cal_eval) cùng meme template khác chữ;5 cặp khác là collision. Tổng62 ứng viên từ ba nhóm đã được đối chiếu bằng ảnh:7 same-image variant,5 edited-family,1 meme-template và49 collision. Không gọi template trùng là nội dung/nhãn giống nhau hoặc dùng toàn bộ62 làm danh sách loại mẫu. Artifact `pipeline_integrity_roles_v1/` lưu hash/ID để replay screen; `pipeline_integrity_final_v1/` lưu adjudication và kết luận cuối.

**2. File ảnh hợp lệ có thể gần trống.** Rà thêm toàn5.996 ảnh theo grayscale std<2 hoặc≥98% pixel gần trắng/đen tìm6 ứng viên, đã xem cả6. Hai ảnh train `5xyz7z`/`7y29yn` trắng/đen hoàn toàn; `7l1po8` gần trắng; `bb3fq0` ảnh web rất nhạt; dev_model `5bckiz` chủ yếu nền trắng và logo/menu. `5elmm9` là poster màu có nội dung: heuristic luminance gắn cờ nhầm, không được loại tự động. Hai ảnh trắng/đen hoàn toàn không nằm trong support đã khóa; ảnh web nhạt `bb3fq0` nằm trongsix11/71, `7l1po8` nằm trongsix23. Không âm thầm bổ sung ảnh/mẫu hoặc đổi quota. Chưa xác minh vì sao nguồn có ảnh này nên chưa gán là download lỗi hay nhãn sai.

**3. Runtime serving không tương thích training cache.** Cache MetaCLIP dùng Pillow13.0.0/Torch2.11.0+cu130; máy hiện Pillow10.2.0/Torch2.11.0. Guard `validate_training_runtime` từ chối vì Pillow, đúng thiết kế. Cache/prototype native vẫn khớp nhau nên đây chưa phải bằng chứng metric đã lưu bị tính sai. Tuy nhiên không được gọi bundle “ready” theo metadata cũ là sẵn sàng inference hiện tại; chưa fresh encoder parity. OpenAI cache dùng runtime localPillow10.2.0, cũng là giới hạn khi tách riêng tác dụng backbone/preprocessing implementation.

**4. Phạm vi phục vụ/giải thích chưa đủ hai task.** Runner nghiên cứu có2-way và6-way độc lập; demo, calibration và output contract chính vẫn nhận6 logit và suy nhómReal/Fake. Chưa có serving/calibration/evidence contract cho classifier binary trực tiếp. Evidence micro-v3 chỉ6 mẫu/462 can thiệp, audit_passed=false, available rate0 và chưa multi-seed stability; không có cơ sở gọi phần giải thích đã đạt. Calibration languages của bundle chưa được xác minh đa ngôn ngữ, không coi tokenize thành công là dự đoán/calibration tốt.

**5. Code quality còn tồn tại nhỏ.** Full lint có5 lỗi import (I001/F401) trong `tools/try_binary_first.py`; không có lỗi lint mới ở auditor. Chưa sửa theo yêu cầu chỉ kiểm. Wheel/compile/test đạt không đồng nghĩa mọi kiểm chất lượng đều pass.

### Phân biệt lỗi checker với lỗi dự án

Artifact vòng đầu giữ nguyên hai lỗi của **auditor mới**: đọc `contributions` trong khi native head trả`alpha/branches`, và lấy argmax soft score thay cho hard routing. Sau khi đọc lại API/decision rule, đã sửa riêng auditor và thêm test phân biệt hard/soft/collapse. Vòng follow-up replay pass20 head-role và2.971 metric; **không có bằng chứng metric dự án sai do hai thông báo ban đầu**. Không đổi score hoặc ghi lại artifact lịch sử để làm chúng pass. Auditor trả exit code khác0 nếu có check thất bại; kết quả check đã chạy thành công vẫn có thể chứa warning như runtime không tương thích.

Build probe đầu cũng dùng nhầm symlink đã resolve ra Python hệ thống; probe chính thức dùng đúng `.venv/bin/python` và build đạt. HTTP test đầu bị sandbox chặn bind; đã chạy riêng ngoài sandbox và đạt. Không ghi các giới hạn môi trường/checker này thành lỗi phương pháp.

### Chưa thể đánh dấu hoàn tất tuyệt đối

- Chưa đối chiếu mới mọi label/source_row/title với TSV nguồn vì ranh giới truy cập hiện tại; hash/ID khớp trong cohort không thay cho xác minh nguồn chính thức.
- Chưa có reviewer độc lập/truy post gốc để xác minh nhãn ngữ nghĩa toàn5.996 cặp.12 cặp rà che nhãn ở lượt trước là chẩn đoán của assistant, không phải ground truth độc lập.
- Chưa fresh hash/numerical forward weights backbone, benchmark đa ngôn ngữ, chứng minh bắt hết mọi kiểu semantic/crop duplicate hoặc đánh giá test độc lập. DHash đã screen cross-role/within-train và rà đủ ứng viên, nhưng không phải công cụ dedup toàn tri. Không mở test để kiểm lại phương pháp đang được chọn trên dev nhiều lần.
- Chưa đo mức tác động nhân quả của từng vấn đề lên Macro-F1; không thể gán một nguyên nhân duy nhất hoặc cam kết sửa xong sẽ tăng điểm.

Đây là **sổ phát hiện trước sửa**, không là đề xuất thêm model/module. Tạm giữ main và kết quả; các phát hiện data independence, chất lượng input và runtime cần được phân biệt với hướng cải tiến thuật toán. Không dùng việc sửa cohort/lọc mẫu để âm thầm làm tăng score cũ.

**Tái lập:** auditor `tools/audit_pipeline_integrity.py`, test `tests/test_pipeline_integrity.py`. Data audit gốc ở `pipeline_integrity_v1/`, sửa checker/replay ở `pipeline_integrity_replay_v1/`, review29 cặp/quality screen ở `pipeline_integrity_images_v1/`, bổ sung hash/ID cross-role/within-train ở `pipeline_integrity_roles_v1/`, kết luận cuối và verification ở `pipeline_integrity_final_v1/` (đều dưới `artifacts/fakeddit_v3/result_audits/`). Summary đầu `pipeline_integrity_summary_v1/` giữ provenance trước bổ sung role, không dùng thay bản final. Sourcehash trong mỗi artifact giữ đúng phiên bản lúc chạy; không ghi đè. Các token/model cache chỉ dùng bản nghiên cứu đã có, không mở cache/credentials ngoài scope. Source graph538 nodes/1655 edges không đổi vì không sửa `src/`; đã dùng Graphify để định vị luồng trước audit.

```bash
# Đọc train/dev prepared, decode ảnh, kiểm cache/support/tokenizer, không fit/encode/test.
.venv/bin/python tools/audit_pipeline_integrity.py --output artifacts/fakeddit_v3/result_audits/<new_audit>
# Chỉ replay head/metric và kiểm metadata runtime, tránh decode lại ảnh.
.venv/bin/python tools/audit_pipeline_integrity.py --replay-only --output artifacts/fakeddit_v3/result_audits/<new_replay>
```

Tự đánh giá theo agent-self-evaluation: accuracy4/5—5.996 image records/9.264 paired cache records và2.971 metric có kiểm thực, hai lỗi checker được ghi và khắc phục; completeness4/5—đã rà62 ứng viên ảnh và support exposure, nguồn TSV/semantic labels/semantic duplicate toàn bộ chưa xác minh; clarity4/5—tách check chạy thành công với chất lượng chưa đạt, không đánh đồng decode với nội dung; actionability4/5—có ID/seed/role và audit tái lập, chưa có đánh giá nhân quả từng lỗi; conciseness4/5—giữ một review và một họ artifact, phần bằng chứng kỹ thuật dài. Ưu tiên là đóng các khoảng trống xác minh theo phạm vi cho phép trước khi nhận một phương pháp nâng cấp; không coi bài test pass là bảo đảm khoa học.


## Rà ảnh mở rộng và thử loại mẫu — image_quality_sensitivity_v1

Đã xem trực tiếp thêm24 ảnh:9 ứng viên pixel thưa/nền gần trống,5 ảnh kích thước nhỏ và10 đối chứng chọn bằng hash cố định. Packet không hiển thị label/prediction; đây vẫn là nhận xét của assistant, không phải reviewer độc lập. Đóng băng danh sách trước khi xem tác động metric. Tìm thêm `17yz32` (train, placeholder “Sorry, this file is not available”) và `6pfre0` (dev_review, trang gần trống). Logo, ảnh chụp headline, meme, nền trắng và ảnh nhỏ có nội dung không mặc định là ảnh lỗi. Không suy tỷ lệ lỗi toàn cohort từ mẫu rà có chủ đích này.

Danh sách strict gồm7 ID đã rà (5 cũ +2 mới); broad gồm12 ID, thêm logo/screenshot để kiểm độ nhạy chính sách, không phải danh sách được duyệt xóa. Trong dev_model1497 chỉ có1 ID strict và4 ID broad. [24 ảnh và nhận xét](../artifacts/fakeddit_v3/result_audits/image_quality_sensitivity_v1/reviewed_examples.md).

### Chỉ bỏ mẫu đánh giá, giữ nguyên dự đoán

Macro-F1 (%), MetaCLIP2; few-shot là mean qua5 seed, không chọn seed tốt nhất:

|Phương án|Đủ1497|Strict1496|Broad1493|
|---|---:|---:|---:|
|Zero-shot2-way|58.8710|58.8647|58.8990|
|Zero-shot6-way|45.2323|45.2738|45.3636|
|Few-shot2-way|72.9603|72.9544|73.0415|
|Few-shot6-way|76.1892|76.2012|76.2692|

Thay quần thể đánh giá không làm model đoán tốt hơn trên cùng mẫu. Không dùng các số sau lọc để thay bảng benchmark gốc.

### Bỏ khỏi support, fit lại head, giữ cùng1497 mẫu đánh giá

Giữ feature cache, prompt prior, classifier và C cũ; chỉ học head nhỏ trên support train. Đối chứng bỏ ngẫu nhiên khớp số lượng từng lớp nguồn sáu lớp, kể cả task binary. Không bù mẫu hoặc đổi quota âm thầm.

|Support|2-way Macro-F1 mean±std (%)|6-way Macro-F1 mean±std (%)|
|---|---:|---:|
|Gốc refit|72.9603±2.2521|76.1892±0.7834|
|Bỏ strict|72.9603±2.2521|76.0644±0.7442|
|Bỏ ngẫu nhiên tương ứng strict|72.9603±2.2521|76.2346±0.7444|
|Bỏ broad|72.9953±2.2957|75.9829±0.7061|
|Bỏ ngẫu nhiên tương ứng broad|72.9980±2.2992|76.0186±0.5388|

Strict không chạm binary support; sáu lớp còn383 hoặc384 mẫu theo seed. Broad binary còn127 hoặc128; sáu lớp còn381–383. Vì quota thay đổi, đây là sensitivity study, không được gọi là đối chứng64-shot/lớp hoàn chỉnh. Mười refit gốc khớp prediction lịch sử; logits trong tolerance5e-4. Có50 head records,26 fit thực nhờ tái sử dụng support giống nhau; tổng thời gian fit CPU5.62s, không phải latency toàn pipeline.

**Kết luận:** có thêm ảnh cần xử lý chất lượng, nhưng loại nhóm đã xác định chưa tạo cải thiện rõ; không chứng minh ảnh còn lại đều tốt hoặc dữ liệu không có vấn đề khác. Không sửa cohort, nhãn, support chính hoặc mở test. Không promote phương pháp mới từ phép lọc này.

**Bàn giao và kiểm tra:** `tools/try_quality_sensitivity.py`,3 test tổng hợp đạt;296 metric được tính lại độc lập bằng sklearn,50 head được replay, audit passed. Artifact ở `results/method_comparison/image_quality/dev_n1497/image_quality_sensitivity_v1/`; audit ở `artifacts/fakeddit_v3/result_audits/image_quality_sensitivity_v1/`. Log codehash giữ phiên bản khi thực thi, các guard/replay bổ sung sau không thay scorer. Lint các file mới đạt. Chưa rà ngữ nghĩa toàn5.996 ảnh, chưa có kiểm nhãn độc lập.

```bash
# Replay, không fit lại và không mở test
.venv/bin/python tools/try_quality_sensitivity.py --review --output results/method_comparison/image_quality/dev_n1497/image_quality_sensitivity_v1
# Chạy lại thí nghiệm vào thư mục mới; từ chối ghi đè
.venv/bin/python tools/try_quality_sensitivity.py --support-ablation --output results/method_comparison/image_quality/dev_n1497/<new_run>
```

Tự đánh giá: accuracy4/5—296 metric và50 replay có kiểm độc lập; completeness4/5—24 ảnh bổ sung và cả eval/support controls, chưa rà toàn bộ ngữ nghĩa; clarity4/5—tách thay population khỏi cải thiện model; actionability4/5—có ảnh/ID và lệnh replay, chưa áp dụng cohort mới; conciseness4/5—gom kết quả trong một mục và một họ artifact.


## Binary cùng ngân sách và hai tầng — equal_budget384_v1

Đối chứng theo yêu cầu kiểm tra ngày02/12: dùng feature MetaCLIP train/dev đã có, cùng384 support (64 mỗi lớp nguồn), năm seed11/23/37/53/71, toàn2997 validate, không mở test. C binary=1, six/subtype=100 cố định từ cấu hình lịch sử, không chọn bằng kết quả lần này. Binary128 giữ làm tham chiếu khác ngân sách. Binary384 có64Real/320Fake: tăng support đồng thời đổi tỷ lệ lớp, nên không phải learning curve tách riêng tác dụng số mẫu. Chưa xác nhận mọi ảnh-family độc lập ngoài group_id; các phát hiện dedup trước vẫn áp dụng.

|Phương án|Macro-F1 binary mean±std (%)|Macro-F1 six mean±std (%)|
|---|---:|---:|
|Binary trực tiếp128 support|72.65±2.26|—|
|Binary trực tiếp384 support|72.42±2.53|—|
|Six384 rồi collapse|80.92±1.53|76.47±0.75|
|Hai tầng hard384|72.42±2.53|72.94±0.95|
|Hai tầng soft384|76.93±2.09|74.85±0.87|

Hai tầng học binary trên384 và subtype trên320Fake thuộc đúng support đó; tổng nhãn độc nhất384. Hard dùng nhãn binary để route; soft nhân xác suất softmax binary/subtype rồi argmax6. Soft collapse có thể khác argmax binary gốc. Những xác suất này chưa calibration. Score/nhãn quyết định hard được lưu riêng để replay, không dùng argmax soft thay quyết định hard. Head sáu lớp refit khớp logits lượt full-dev cũ trong5e-4.

Kết quả bác bỏ phỏng đoán rằng chỉ tăng binary support lên384 hoặc thêm hai tầng hiện tại sẽ cải thiện. Head6 giữ tín hiệu phân lớp Fake và collapse cho kết quả tốt hơn trong đối chứng này; chưa chứng minh nguyên nhân duy nhất là supervision subtype, vì prior/regularization và cân bằng lớp cũng có thể ảnh hưởng. Không thay task binary độc lập bằng collapse hoặc gọi collapse là model mới. Chưa có lợi ích mới vượt baseline; không promote hierarchy.

Mã `tools/check_binary_budget.py`; kết quả `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/equal_budget384_v1/`; kiểm chứng `artifacts/fakeddit_v3/result_audits/equal_budget384_v1/`. Đã kiểm40 metric bằng implementation metrics của dự án so với sklearn khi thực thi, replay10 head binary/six và lint đạt. Chưa replay5 head subtype độc lập; chưa confidence/evidence. Đây là exploratory validate đã được dùng thích nghi trước đây, không là test mới. Protocol chọn cấu hình/calibration hoàn toàn từ train vẫn chưa triển khai và chưa được giải quyết bởi runner này.

Tự đánh giá: accuracy4/5—40 metric và10 head replay đạt, chưa independent reviewer; completeness4/5—cả equal-budget và hai tầng đủ5seed, chưa đối chứng cân bằng lớp; clarity4/5—phân biệt hard/soft và support128/384; actionability4/5—artifact và script tái lập, không có nâng cấp để promote; conciseness4/5—gom trong một mục.


## Chọn head bằng train và cân bằng binary — train_selected_v1

Đã kiểm trên cùng384 support theo seed, binary64Real/320Fake: dùng lại `binary_first.fit_stage(balance=True)` đã tồn tại, không thêm backbone hoặc thuật toán mới. Chế độ này cân bằng cả loss của prompt-prior và residual covariance theo lớp. Đây là sửa cấu hình thí nghiệm binary chưa bật cân bằng, không phải phát hiện encoder hoặc nhãn bị đảo. So sánh ghép cặp C=1 giữ nguyên feature/support/phương pháp90/10 và query, khác chính sách cân bằng.

Tách nhóm train ngoài **hợp support của cả5seed**: selection377,cal_fit376,cal_eval373,review372 (1498 nhãn bổ sung tiềm năng, lần này chỉ selection377 được dùng). Những role này tách nhau theo group_id và không trùng support. Group_id không bảo đảm độc lập mọi biến thể ngữ nghĩa ảnh đã phát hiện trước đây. Grid cố định C=[.1,1,10,100], hai cấu hình balance cho binary và unbalanced six; mỗi cấu hình đủ5seed, không chọn seed tốt nhất. Lưu selection.json **trước** khi nạp validation. Chỉ semantic-covariance head, không phải pipeline chọn giữa mọi phương pháp. Dữ liệu validation đã có lịch sử được xem nên vẫn exploratory.

|Phương án|Macro-F1 dev2997 mean±std (%)|
|---|---:|
|Binary384,C1,không cân bằng|72.42±2.53|
|Binary384,C1,cân bằng,được chọn trên train|79.46±0.99|
|Six384,C100,cũ|76.47±0.75|
|Six384,C10,được chọn trên train|76.59±0.66|

Binary cùng budget tăng7.04 điểm phần trăm; cả5seed tăng (+7.87,+7.41,+8.62,+7.58,+3.72 điểm). So baseline binary12872.65%, chênh6.81 điểm nhưng khác ngân sách nhãn nên không coi là cùngfew-shot budget. Recall Real của binarybalanced khoảng69.62%, Fake91.82%: có đánh đổi theo lớp, không đồng nhất Macro-F1 tăng với mọi lớp tốt hơn. Binary từ six collapse vẫn80.92% trên cùng384support, nên chưa vượt mọi tham chiếu. Six tăng0.11 điểm chưa đủ gọi cải thiện rõ.

Các lựa chọn này là ứng viên sau nghiên cứu trên dev, chưa promote serving hoặc kết luận test. Runner `tools/run_train_selected.py`; kết quả `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1/`. Audit `artifacts/fakeddit_v3/result_audits/train_selected_v1/` xác minh60head replay,60metric đối chiếu sklearn,roletrain disjoint và5seedgain; lint đạt. Chưafit temperature hoặc ngưỡngreview, các role đã dành riêng; chưa sửa demo/evidence cho binary và chưa test độc lập. Sourcecodehash giữ phiên bản khi thực thi, format/import lint saurun không đổi tính toán.

```bash
.venv/bin/python tools/run_train_selected.py --output results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/<new_run>
```

Tự đánh giá: accuracy4/5—60replay vàmetric độc lập, hạn chế lịch sửdev; completeness4/5—có so cùngbudget vàtrainselection,confidence/evidence chưa hoàn thiện; clarity4/5—nêu budget và recall tradeoff; actionability4/5—có code/artifact nhưng chưa serving; conciseness4/5—gom một mục và hai artifact kết quả/audit.


## QA từ đầu đến cuối — qa_end_to_end_v2 (02/12)

Theo yêu cầu kiểm thử toàn hệ thống, đã kiểm prepared train/dev, source code, cache và artifact. Không đọc dataraw/data_process, không tải/nạp weights mới, không gửi job và không mở real test. Không thể tuyên bố kiểm mọi tình huống hoặc mọi nhãn ngữ nghĩa; phân biệt phần kiểm bằng executable evidence với khoảng trống còn lại.

|Tầng|Đã kiểm thực tế|Kết luận|
|---|---|---|
|Cohort/ảnh|5996 records, decode frame encoder dùng,byte/pixel hash,ID/split/group,word count|Đạt tính toàn vẹn file; có ảnh trống đã biết, không đồng nghĩa nhãn đúng|
|Cache/tokenizer|2999train/2997dev,unit1024D,finite,label-free input,fingerprint,checkpoint/tokenizer metadata,5996title,max73/77token|Không xác nhận lỗi cache/tokenizer; chưa fresh encoder forward parity|
|Support/protocol|5seed,384unique/seed,64 mỗi lớp nguồn,rolestrain tách hợp support mọi seed|Artifact thực tế đạt; thiếu guard duplicate trong runner mới được sửa|
|Fit|Weighted loss/gradient finite difference maxerror<1e-6,balanced/unbalancedcovariance,không đổi support|Không phát hiện gradient có trọng số sai|
|Inference|10head mới,reorder,single/batch,branchsum,headreplay,scorefinite|Đạt; inference affine không phụ thuộc nhãn đánh giá|
|Metric|3267record lịch sử1497dev từ14nguồn tính lại sklearn;60record ứng viên mới đã kiểm từ audit trước|Metric khớp sau sửa subsetauditor; không thay metric lịch sử|
|Giải thích|Replay tổng branch bằng logits của cả2/6way,stress tráo title|Đóng góp đại số đúng; chưa chứng minh lời giải thích đáng tin hoặc hiểu quan hệ|
|Confidence/serving|Metadata/runtime guard,source API,20headrole/5calibration bản6way trước|Binary mới chưa có confidence/output/demo; runtime mismatch chặn live đúng thiết kế|
|Phần mềm|200test hiện có,4test mới,lint toànsrc/tools/tests,compile,wheel build|Đạt theo phạm vi kiểm bên dưới|

### Phát hiện cần sửa và giới hạn

1. **P1—ứng viên binary chưa được tích hợp phục vụ.** `calibration.probabilities`,outputschema vàdemo nhận6logit; nhãn2way độc lập chưa có hợp đồng serving tương ứng. Không dùng score binary như confidence đãcalibration; không nói dự án hoàn tất inference2task. Không sửa validator nhận tùy tiện2logit trong lượtQA vì cần đồng bộ label/schema/template/evidence.
2. **P1—runtime live chưa khớp cache.** TraincachePillow13/current10.2,Torchcùng2.11khácCUDA suffix chấp nhận. Guard báo serving_runtime_compatible=false. Auditcheckpass nghĩa là guardphát hiện đúng, không nghĩa môi trường sẵn sàng. Cần chốt runtime hỗ trợ và kiểm parity trước demo; không âm thầm bỏ guard/càiđè môi trường.
3. **P1—protocol chưa khóa độc lập hoàn toàn.** Có lịch sử chọn nhiều lần trêndev. Runner mới lưu trainselection trước khi nạpdev và dành riêngtrain377/376/373/372roles, nhưng calibration/ngưỡng chưa fit; một lượtvalidation lớn không tạo test độc lập mới. Selection dùng377nhãn bổ sung, phải khai báo ngoài384support.
4. **P2—image families không khớp group_id toàn diện.** Sáu cặp crosssplit đã biết:4sameimagevariant,2editedfamily. Một trainmember vào cal_fit, một vào review, còn lại thuộc supportunion. Tạm bỏ6devID để đo sensitivity: n2991,binary79.4519%,six76.5715%; gần baseline79.4607%/76.5853%. Không coi đây là cohort sạch hoàn chỉnh hoặc lợi ích thuật toán; chưa áp dụng loại mẫu.
5. **P2—nguồn gán nhãn chưa xác minh độc lập.** Hashcohort không thay đối chiếu TSVnguồn/chứng cứpostgốc; chưa có rà toàn bộ semanticlabels/ảnh hữu ích. Zero-shot/few-shot cohort khác paperfullsupervised, metric phải cùng định nghĩa; không so89%Accuracy paper với79%Macro-F1.
6. **P2—ngân sách và đánh đổi binary.** Binary384balanced tốt hơn unbalanced cùngC1,cùng384,cùngfeature/cùngdev ở5/5seed. Bootstrap1000stratifiedquery ghép cặp: CI95gain[5.54,8.54] điểm phần trăm, conditional nămseed hiện có, không là độ chắc tổng thể/test. RecallReal giảm so binary128 trước,Fake tăng; không gọi mọi lớp cùng tốt hơn. Source sixway balanced dùng64mỗi lớp, binary saucollapse tỷ lệ1:5.

### Đã sửa trong lượtQA

- `run_train_selected.validate_support` chặn trùngID,nhóm,mẫuunknown,saiquota,thiếuseed,splitngoàitrain. Trước đâylen384/quota không chặn việc mộtID lặp trong cùng lớp; dữ liệu thực tế không mắc lỗi này nên score đã lưu không đổi. Ba regressiontests mới đạt.
- Auditor metric cũ đánh giá toàn1497 dùrecord làsubset1496/1493; báo mismatch giả6.34e-5. Đã thêm `evaluation_mask`, dùngremovedIDs vàkiểmcount, thêm1regressiontest. Bản auditđầu giữ statusfailed đểtruyvết; bảnreplayv2đạt3267metrics. Đây là lỗi checker mới được mở rộng scope, không là metric classifier sai.
- Sáu lintissue (5importunused/order cũ +1order runnerfull-dev) đãsửa riêng import; không đổi công thức/weights. Toàn lint hiện đạt.

### Kiểm bằng can thiệp và xác suất

Tráo title cùngpermutation cố định rồi chạy lại cảfeaturequan hệ: binaryselectedMacro-F1 xuống45.65–48.95%,sixxuống30.87–35.95%. Đây là stressđộnhạy; nhãn cặp tráo không được xác minh, nên không coi metric đó là chất lượng trên dữ liệu hợp lệ. Rawsoftmax sai vẫn có mẫu≥.9: binary4–12mẫu/seed,six9–19mẫu/seed. Confidence cao không bảo đảm đúng và chưacalibration. Không dùng stresschọn mô hình mới.

### Bằng chứng và tái lập

- Fullaudit `artifacts/fakeddit_v3/result_audits/qa_end_to_end_v2/`: kiểmdata/cache đạt,metricreplay banđầu faildoauditor.
- Followup `qa_end_to_end_replay_v2/`:3267metrics/14nguồn vàbundle/runtimeguards đạt.
- `qa_train_selected_v2/`:10headorder/singlebatch/branchsum,weightedgradient,trainrole/selectionreplay,querybootstrap; runner `python -m tools.audit_train_selected` outputđộcquyền,nên muốnlặp phải đổi đườngdẫnoutputtrongtooltrước.
- `qa_known_families_v2/`:ID đãreview từtrước vàsensitivity2991.
- 200test hiện có:199đạttrongsandbox,1HTTPbind bịsandboxchặn, chạyriêngngoàisandboxđạt. Thêm4test mớiđạt; lượt targeted7testcuốiđạt. Không nói suite204đãchạy một lượt;204unique tests đãđược thực thi qua các lượt. Chưacoverageđịnhlượng cho2toolmới. Compile/wheelbuildđạt. Khôngtạo metric hoặc chọnseedminh họa.

Đánh giáQA: nghiên cứu có số liệu replayđược; chưa đủ đánh dấu ready cho demo2task hoặc đánh giátestđộc lập. Hướng ưu tiên: khóa runtime/inference, hoàn thiện calibration/output2task trên roletrainđãdành, kiểmnguồn/groupcònthiếu, rồi khóa phương pháp trước test. Không thêmmodule mới chỉ để tăng điểmdev.

Tựđánhgiá: accuracy4/5—dataaudit/replay/gradient/bootstrap có bằngchứng,có giớihạnsemantic; completeness4/5—bao phủ từngtầng,encoderlive/multilingual/source/testchưakiểm; clarity4/5—táchpasschecker vớireadyserving; actionability4/5—cóseverity vàartifact,haiP1chưahoàn thiện; conciseness3/5—chi tiếtQA dài để giữhạnchế vàtruyvết.


## Kiểm các giả thuyết còn lại — remaining_diagnostics_v1 (02/12)

Đã thực thi thêm400 fit head nhỏ từ feature đóng băng. Không tải weights, mã hóa ảnh mới, đọc dữ liệu raw hoặc mở test. Các đầu vào, holdout train và2997 mẫu validate giữ nguyên. Mỗi cấu hình chạy đủ5 seed; lựa chọn C qua mean Macro-F1 trên377 mẫu selection thuộc train. Vai trò cal_fit/cal_eval/review vẫn loại khỏi pool support của mọi learning curve. Lưu selection trước khi nạp dev. Lịch sử đã xem dev vẫn tồn tại, không coi đây là test độc lập mới.

### Giả thuyết1: dùng ảnh và tiêu đề/quan hệ làm hại dự đoán?

Đối chứng logistic tuyến tính, cùng384support, C=[.1,1,10,100], scaling block RMS học từ support, binary dùng class_weight=balanced. Khác main semantic-covariance có prompt prior; chỉ so ablation trong cùng họ logistic. Số chiều/khả năng biểu diễn khác giữa các phương án, không quy toàn bộ tăng điểm cho hiểu quan hệ ngữ nghĩa. Relation-only gồm abs(v-t),v*t,cos nên vẫn chứa thông tin của hai modality.

|Feature|Macro-F1 binary (%)|Macro-F1 sáu lớp (%)|
|---|---:|---:|
|Ảnh|67.38±0.77|61.46±0.27|
|Tiêu đề|73.10±0.99|55.12±0.51|
|Nối ảnh–tiêu đề|75.11±1.79|70.78±0.93|
|Chỉ feature quan hệ|73.43±1.52|64.19±0.86|
|Ảnh–tiêu đề–quan hệ|78.88±1.10|75.44±0.63|

Kết quả không ủng hộ việc bỏ tiêu đề hoặc bỏ relation. Feature tương tác có ích trong đối chứng này; chưa chứng minh causal grounding hay thêm quan hệ luôn tốt trên mọi dataset/backbone.

### Giả thuyết2: feature đóng băng không còn học thêm được?

Dùng head semantic-covariance hiện tại; binary cân bằng loss/covariance. Support lồng nhau theo seed: lấy prefix mỗi lớp của support64 cũ ở mức16/32, giữ nguyên mức64, bổ sung mẫu ngoài các train holdout cho128/200. C chọn bằng cùng377 mẫu train ở mỗi mức. Tổng nhãn support tăng, không gọi mức128/200 là cải thiện cùng điều kiện64shot. Binary quota theo **lớp nguồn sáu lớp**, không phải quota mỗi lớp binary.

|Support mỗi lớp nguồn|Nhãn support/seed|Macro-F1 binary (%)|Macro-F1 sáu lớp (%)|
|---|---:|---:|---:|
|16|96|74.42±0.59|68.65±1.25|
|32|192|75.92±0.96|72.04±0.64|
|64|384|79.46±0.99|76.59±0.66|
|128|768|80.98±0.60|79.23±0.85|
|200|1200|81.20±0.55|80.67±0.33|

Curve cho thấy representation còn khai thác được bằng supervision bổ sung; chưa có bằng chứng đã chạm trần. Tăng binary từ128 lên200/lớp nguồn cho lợi ích nhỏ hơn, sáu lớp vẫn tăng. Không suy ra backbone chắc chắn tối ưu hoặc dự báo tiếp mức256 sẽ đạt bao nhiêu. Mọi mức dùng cùng heldout nhưng pool mở rộng, không thay quota để che mẫu lỗi.

### Giả thuyết3: mọi lỗi đều là phân vân giữa hai nhãn?

Ứng viên384support train-selected: sáu lớp sai trung bình697.2/2997 mẫu qua5seed. Trong lỗi, nhãn đúng đứng thứ2:433.4 (~62.2%), thứ3:167.2 (~24.0%), thứ4–6:96.6 (~13.9%). Không phải tất cả lỗi có thể sửa bằng tie-break/top2. Oracle top2 không là phương pháp triển khai. Đóng góp3nhánh có thể bất đồng, nhưng mỗi nhánh là phần của logit tổng được học chung, không phải classifier có calibration độc lập. Sáu lớp trung bình0.8 lỗi có cả3nhánh đồng nhãn; binary12.2. Không suy ra gate/majority vote sẽ sửa được những lỗi khác, vì trường hợp đúng cũng có bất đồng. Chưa thêm gate từ quan sát này.

Phân tích mô tả lưu nhóm tiêu đề5–7/8+từ, ảnh có cạnh ngắn<128/≥128, confidence và class rank. Các nhóm có phân bố nhãn khác nhau; không dùng để tự lọc vì performance hoặc khẳng định điều kiện5từ gây lỗi. Không xác minh danh tính/tính thật của sự kiện chỉ từ ảnh.

### Giả thuyết4: confidence và ngưỡng review đã đáng tin chưa?

Đã thêm runner riêng cho confidence2/6way: `tools/calibrate_train_selected.py`. T fit trên train.cal_fit376, ngưỡng chọn trên train.review372, kiểm trên train.cal_eval373; không dùng selection hoặc dev để fit. Đánh giá dev chỉ sau khi đã lưu T/ngưỡng. Đây là artifact nghiên cứu, chưa tích hợp schema/demo/main. Đích ngưỡng được cố định risk≤.10,coverage≥.50 trên review; không phải bảo đảm risk ngoài mẫu.

|Task|Heldout train NLL thô → T|Heldout train ECE thô → T|Dev ECE thô → T|
|---|---|---|---|
|Binary|.3032 → .2860|.0618 → .0464|.0570 → .0198|
|Sáu lớp|.6999 → .6983|.0536 → .0485|.0460 → .0193|

Temperature giữ nguyên argmax/Accuracy. Trên cal_eval, risk binary ở5seed:7.35%,8.46%,11.57%,7.51%,7.65%; sáu lớp:15.45%,12.28%,13.39%,11.21%,13.62% (đều vượt đích10%). Coverage mean binary87.35%,six63.97%. Vì vậy không chứng nhận SLA10% hoặc promote threshold thành cam kết deployment. Calibrated scores vẫn có thể sai. Không mặc định kết quả tiếng Anh đúng cho mọi ngôn ngữ. Chưa calibration head quota200; không ghép calibration384 với model200.

### Kiểm lại và sản phẩm

- `tools/diagnose_remaining.py`; kết quả `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/remaining_diagnostics_v1/`:400fit,100head được lưu; đã replay100head/metric, selection rule và supportnested/disjoint. Audit `artifacts/fakeddit_v3/result_audits/remaining_diagnostics_v1/`.
- `tools/analyze_residual_errors.py`; artifact `artifacts/fakeddit_v3/result_audits/residual_errors_v1/` giữ ID,rank và nhóm lỗi, không đổi label.
- Confidence artifact `artifacts/fakeddit_v3/calibration/train_selected_v1/` có T,reviewcurve,reliabilitySVG,heldout/devmetrics.20NLL/Brier/bincount check đối chiếu sklearn và3unit tests cho2/6class/invalidinput/abstention đạt. Audit `result_audits/train_confidence_v1/`. Lint toàn code/test đạt, compile tool mới đạt.

Các khoảng trống cần dữ liệu/tài nguyên/triển khai khác: rawlabel/source và reviewer độc lập, fresh encoder parity sau khóa runtime, hoàn thiện serving/output/evidencebinary, multilingual có bản dịch rà soát, test độc lập sau khóa. Không khẳng định mọi giả thuyết có thể tưởng tượng đã được kiểm. Những kiểm hiện tại đủ bác bỏ hướng bỏtext/relation hoặc kết luận feature đã hết khả năng học; chưa có bằng chứng một lỗi kỹ thuật lớn âm thầm làm mọi metric bị thấp. Hướng có bằng chứng nhất là head đúng cân bằng cộng supervision bổ sung có khai báo ngân sách, giữ baseline64shot riêng.

Tự đánh giá: accuracy4/5—100headreplay và20confidence check, chưa sourceindependent; completeness4/5—ablation/curve/error/confidence đã kiểm, chưa encoderlive/test; clarity4/5—khai báo ngân sách và không oracleclaim; actionability4/5—có script/artifact,serving chưađóng; conciseness3/5—chi tiết kiểm dài để tránh hiểu sai metric.


## Zero-shot: prompt bank, tổng hợp và thang điểm — zero_readout_v3

Theo yêu cầu tập trung zero-shot, đã tính lại trên cùng2997dev cả2task từ MetaCLIP và3bank đã mã hóa: main,observable,style rewrite. Không nạp weights hoặc tạo prompt embeddings mới; vì runtime chưa khớp cache, không trộn encoder khác chỉ để có prompt mới. Đây là kiểm promptbank đã có, không khẳng định đã thử mọi câu prompt có thể viết. Bank đã có lịch sử được xem dev, không là thiết kế blind mới.

Mỗi task có333readout:7aggregation (unitmean,meanscore,max,logmeanexp30,3prompt đơn),3scales (raw,rowstd,prob100/25),5imageweight (0,.25,.5,.75,1) trên3bank, cộng18geometry/control.666records là ứng viên/đối chứng tương quan, không666thực nghiệm độc lập hoặc prompt mới. Label không vào scorer. Nhánh geometric dùng residualcosine có điều kiện lớp; sharedscalar/permutedclass làcontrol, không coi làverified entailment.

### Kết quả cấu hình cố định

Macro-F1 (%) trên2997dev, không cóstd giả cho scorer cố định:

|Bank/cách đọc|Binary|Sáu lớp|
|---|---:|---:|
|Main,unitmean,raw,.75ảnh|56.64|44.46|
|Main,meanscore,raw,.75ảnh|52.71|38.11|
|Main,max,raw,.75ảnh|52.65|41.91|
|Main,unitmean,rowstd,.75ảnh|58.66|45.25|
|Main,unitmean,prob100/25,.75ảnh|57.96|42.37|
|Observable,unitmean,raw,.75ảnh|57.31|36.08|
|Style rewrite,unitmean,raw,.75ảnh|59.65|36.30|

Bank tốt hơnbinary có thể xấu hơnsix. Không chọn bank/tỷ lệ tốt nhất trêndev rồi gọi làzero-shot độc lập. Devoracle (chỉ mô tả upper bound tronggridđãthử) binary60.37%,six45.25%; không dùng làm phương án đãchốt. Độ phân tán điểmimage/title mean theo lớp:main6way.0206/.0166;observable.0270/.0215;style.0222/.0212. Có chênh thang điểm nhưng chuẩn hóa không sửa được phần lớn lỗi.

### Chọn bằng train và guard eligibility

Dùng377 mẫu trainselection đãdành, ghi lựa chọn trước khi nạpdev. V1 cho cảcontrol/unimodal tham gia gridselection và chọn cảpermutedrelation; đây là lựa chọn chẩn đoán không hợp lệ làm main. V2 loạicontrols/unimodal nhưngbinaryrowstd vẫn suy biến. V3 loại thêmbinaryrowstd. Giữ3artifact đểtruyvết, không dùng kết quảdev để chọn giữa3version; thay eligibility theo yêu cầu cấu trúc model và phép chứng minh toán học.

Với2lớp, chuẩn hóa mỗi hàng theo mean/std cho dạnggần[+1,-1]. Nếu hai modality bất đồng, nhánhweight>.5 thắng, mất độ lớn margin của nhánh còn lại. Vì vậy binaryrowstd có vẻ fusion nhưng phần lớn suy vềnhánhnặnghơn; không chọn vào main yêu cầu ảnh+tiêuđề. Trong2way maxpoolFake có15prompt soTrue3, nên cócardinalitybias; logmeanexp có trừlog sốprompt để đối chứng.

|Train-selected trong các ứng viên hợp lệ|Binary Macro-F1|Sáu lớp Macro-F1|
|---|---:|---:|
|Baseline hiện tại|56.64%|44.46%|
|V3 selected:mainlogmeanexp/prob50-50 cho2way;classconditionedgeometryr.1 cho6way|57.18%|43.15%|

Binary sửa158mẫu nhưng làm sai thêm377mẫu so baseline; Macro-F1 tăng nhẹ trong khi Accuracy giảm vì đánh đổiReal/Fake. Six sửa29 nhưng sai thêm60. Do đó khôngpromote, không ghiđè main hoặc gọi đây làcải thiện chung. Chọnreadout bằngnhãntrain làlabel-informed tuning, phải báo cáo riêng khỏi strictuntuned zero-shot.

### Kết luận và kiểm lại

Các bank hiện tại mô tả FalseConnection thiên vềpareidolia, Misleading thiên vềpropaganda, True thiên vềảnhđờithường; phạm vi hẹp có thể làgiảthuyết coverage prompt nhưng chưađược xác nhận bằng source annotation. Sửa cáchtổnghợp/thangđiểm hiện có chưa tạo bướcnhảy. Không kết luận CLIPkhôngthểcải thiện hoặc cứthêm prompt sẽhiểu quan hệ. Muốn kiểm câu prompt mới cần encodertext native đúngidentity/runtime và một bộ mô tả được rà soát, không lấy dev sai để bịa lýdo.

Code `tools/check_zero_readout.py`;3unit tests kiểm nativegroupanchor,logmeanexpduplicatebias,eligibilitycontrol/unimodal/binaryrowstdđạt. Audit `artifacts/fakeddit_v3/result_audits/zero_readout_v3/` replay666metric bằngimplementationproject so sklearn và12sharedscalarcontrols giữ nguyênargmax,trainselectionreplayđạt. Kết quả `results/zero_shot/readout_audit/dev_n2997/zero_readout_v3/` lưu logits,recall/confusion,IDđược sửa/sai thêm vàbranchstats. Không gán nhãn mới/test/calibration/mainpromotion.

Tựđánhgiá: accuracy4/5—666replay/12control,khôngencoderfresh; completeness4/5—3bank/aggregation/scales/weights/geometry2task,chưacópromptmới; clarity4/5—táchstrict/trainselected vàtradeoff; actionability4/5—cócode/ID,sixchưacải thiện; conciseness3/5—giữchi tiết đểkhônghiểu nhầmgridsearch làbằngchứngđộc lập.


## Hoàn thiện zero-shot và thử prompt mới — zero_completion_v1

Sau yêu cầu chốt lại phạm vi, đã đọc protocol và code LEMMA cùng bài GPT-4o, rồi mới thử chuyển thể. LEMMA dùngbinary trên806mẫu, GPT-4V có tìmnguồnảnh/web; nhómUnverified trongrefinement khôngphảiImposter củaFakeddit. Khôngchuyểnynguyên6nhómđó hoặcCoT sangCLIP. BàiGPT-4o dùng300mẫu, cóabstention vàmô tảthangđiểm/quytắcđổiRealFake cầnlàmrõ; khônglấy23%Accuracy làmchuẩnchấtlượng. Code gốc [LEMMA](https://raw.githubusercontent.com/fan19-hub/LEMMA/main/lemma.py), [paper](https://arxiv.org/html/2402.11943v2), [GPT4opaper](https://arxiv.org/html/2509.22377v1).

Chuyển thể nhỏ phùhợpCLIP: mởrộngcoveragecủamô tảlớp,giữtaxonomyFakedditvà3prompt/class/modality. Bank `configs/fakeddit_v3/zeroshot_bank_taxonomy_v4.json` làthiếtkếcủadựán,khôngtáihiệnLEMMA. Viếtbank trướcencode/chấmdev,lịch sử đãxemdevđượckhaibáo. KhôngbổsungOCR,môhìnhsinh hoặcwebretrieval. Lượt bịngắttheoyêucầuưu tiên kiểmphạmvi khôngtạoartifacthoàntất; lượtchạylạisauủyquyềnmới đãthànhcông.

Đãdùngcheckpoint7.44GBlocal,đúngtokenizer,eval/frozen;khôngdownload hoặcgửijob.12textcanarycũmaxerror4.1723e-7<1e-5; sauđóencode36promptmới. Đây lànumericalparity cógiớihạncủatext,khôngsuyraảnhcachePillow13khớpruntime10.2. Khôngmãhóalạicohọrtảnh.

|Fixedunitmean,.75ảnh/.25title|BinaryMacro-F1|SixMacro-F1|
|---|---:|---:|
|Baseline|56.64%|44.46%|
|Banktaxonomy mới|54.64%|31.99%|

Khôngpromotebankmới. Mean-scorecontrolmới:binary28.40%,six29.55%. Scorer khôngnhậnnhãn,khôngfithead/gate;8metricđượcreplaysklearn. PromptmôtảrộnghơnkhôngtựđộngkhớpfeatureCLIPtốthơn. Khônglấykếtquảfewshot80%thayzero.

**Luồng đã hoàn thiện:** `zero_demo.FrozenPromptHead` + loaderkiểmcontract/hash/canaryproof;CLI/HTTPnhận`--zero-config`,task2/6độclập,khôngfitclassifier. Giữbaselinebank. Binaryanchor2nhãnđượcnhómtrướckhichấmscore,khôngcollapseargmax6. Outputcótask,regime,logits/rawscores/reasoncodes/contributions/evidencevàreplay;validatorkiểmcảpredicted_name vàscorekhớplogits/T. Schema vàrecord6waycũtươngthíchngược.

Evidencehỗtrợ2/6class,cốđịnhtargetvàrivalvàchặnthayđổisốlớptrongcanthiệp. Explainchạylạiđủzeroscoring;zero khôngcógatehọc,nêncontributionsR=0. Khônggọiablationlàbằngchứnggiảmạo. Chưacalibrationzero;outputreview_required,UIghisoftmaxthôvàregime/task,JSONreplaykhôngnạpmôhình. Bundlefewshotvẫngiữruntimeguardcũ.

**Kiểmthựctế:** nativeencoder+mộtcặpdevđãchuẩnbị→2task→JSON→replayđạt,khôngtínhqualitymetrictrên1mẫu. Browser2task/infer/replay/375,768,1440pxđạttrênservicegiả(đánhdấusynthetic).213unit tests trong sandbox đạt +1HTTPtest ngoài sandbox đạt;4testzerodemo trong tổng214. Linttoànbộ/compile/wheelbuild/CLIreplayđạt. Artifact `results/smoke/zero_native_two_tasks_v1/`, `result_audits/zero_demo_browser_v1/`, `result_audits/zero_completion_v1/`;kếtquảprompt`results/zero_shot/taxonomy_prompts/dev_n2997/taxonomy_transfer_v1/`. Graph557nodes/1745edgescậpnhậtAST,noknowledgeLLM.

Chạy:`.venv/bin/python -m fakeddit_v3 serve --zero-config configs/fakeddit_v3/zero_demo_fixed_v1.json`rồimởhttp://127.0.0.1:8765. Chitiet[IMPLEMENTATION.md](IMPLEMENTATION.md#demo-zero-shot-hai-task--zero_demo_fixed_v1).

Giớihạnkhôngđượcche: chưa cózero-shotcải thiệnrõ,livetextparitykhôngthayimagecacheparity,chưađánhgiátestđộclập/đangônngữhoặcfaithfulnessbằngreviewerđộclập. Đãhoànthiệnluồngtriểnkhaiđượckiểm;khôngđồngnghĩađãgiải quyếtđộtin cậy/chấtlượngkhoahọc.

Tựđánhgiá:accuracy4/5—native12canary/8metric/214tests,cònimageparity;completeness4/5—hai taskdemo/replay/promptđãchạy,zeroqualitychưacải thiện;clarity4/5—nêugiớihạnvàsốliệuthật;actionability4/5—cólệnhlocal,loadmodelnặng;conciseness3/5—bằngchứngdàiđểtránhnhầmlẫnvớifewshot.


## Quay lại mục tiêu tăng zero-shot — unlabeled_offsets_v1

Theo nhắc của người dùng, demo không tính là cải thiện thuật toán. Rà confusion cho thấy image-only dự đoán Imposter1588/2997, title-only dự đoánTrue1774/2997;fusion baseline dự đoánImposter1144 dù thực tế500. Đây là lệch phân bố quyết định, chưa chứng minh hỏng tokenizer/encoder. Mean score ảnh Imposter~.182 so lớp khác~.145–.163.

Đã thử giả thuyết score-class bias: ước lượng mean/std từng cột score từ2999cặp train không dùng nhãn đểfit; giữfixed.75ảnh/.25title. Đây là thích nghi bằng reference không nhãn, phải báo cáo riêng khỏi zero-shot khôngreference; cohort thamchiếu vốn được lấy quota bằng nhãn, không coi phân bố thamchiếu là tự nhiên. Khôngtrainhead. Strengths .25,.5,1 ghi trước khi chấmdev;commonoffset vàpermutedclassoffset làcontrol, không chọnmain bằngdev.

Six Macro-F1:baseline44.46%;offset.25→45.24%,offset.5→45.73%,offset1→45.00%,zscore43.91%. Binary:56.64%;offset.25→56.87%,offset.5→57.18%,offset1→52.80%,zscore52.68%. Commonoffset khôngđổiargmax;controlhoánvịoffset.5 chỉ43.51%six/53.22%binary. Đây là tínhiệu lệchscore có ảnhhưởng, không khắc phụcphầnlớnlỗi hoặcchứngminh semantic reasoning. Chưa chọn .5 làm main chỉ vì tốt nhấtdev. Code`tools/check_zero_offsets.py`;results`results/zero_shot/unlabeled_offsets/dev_n2997/unlabeled_offsets_v1/`;18metricreplayđạtở`result_audits/unlabeled_offsets_v1/`. Khôngupdate demo/giải thích/cấuhìnhmain từ kết quảnày.

## Cải thiện zero-shot bằng tham chiếu không nhãn — zero_candidate_v1

Mục tiêu lượt này là nâng chất lượng dự đoán, không tính hoàn thiện demo là cải thiện phương pháp. Đã thử score-marginal transport, proxy chuyển từ prompt sang không gian dữ liệu, graph, StatA, centering/whitening, nhiều mẫu tham chiếu giả và các cách gộp năm loại Fake. Các kết quả dưới đây cùng 2.997 mẫu official validate, cùng MetaCLIP2 Worldwide đóng băng và feature đã xác minh. Không mở test, không tải weights, không gửi job.

### Cơ chế đề xuất

**Sáu lớp:** ghép vector ảnh/tiêu đề với trọng số .75/.25; prompt tạo pseudo-label trên 2.999 cặp train tham chiếu. Fit sáu proxy bằng pseudo-label (200 bước, teacher temperature .01, proxy temperature .04). Mỗi lớp giữ 50 cặp tham chiếu có margin prompt cao nhất; không chọn bằng nhãn thật. Tính log-mean-exp similarity với 50 mẫu (beta 30), trộn .5 với cosine prompt gốc, softmax scale 100. Điểm cuối = .75 điểm proxy + .25 điểm memory. Có đối chứng memory weight .5 và các ngân sách 5/20/50/100/200. Predictor dùng lại: `zero_adapt.predict_proxy_memory`; state đã lưu và replay được.

Đây là **thích nghi bằng reference không nhãn và pseudo-label**, không phải zero-shot không reference hoặc không fit tham số. Nhãn Fakeddit thật không đi vào bước fit; cohort tham chiếu vẫn được lấy quota bằng nhãn ở bước chuẩn bị, phải công bố điều đó. Chuyển thể từ ý tưởng proxy của InMaP, không tuyên bố tái lập nguyên bản. Không học gate ba nhánh bằng nhãn. Similarity giữa các cặp có dùng cả ảnh và tiêu đề, nhưng chưa chứng minh hiểu sự thật hoặc quan hệ ngữ nghĩa; tráo tiêu đề làm đổi 16,42% quyết định không phải bằng chứng xác minh nội dung.

**Hai lớp độc lập:** giữ binary prompt scorer riêng, trộn .75 softmax(100×cosine) + .25 posterior StatA từ ensemble prompt. Không suy hai lớp bằng argmax sáu lớp. Đây là **thích nghi không nhãn theo batch query**, phụ thuộc thành phần batch; batch75,10 vòng,3 neighbors. Báo cáo đủ năm grouping seed 11/23/37/53/71, không chọn seed tốt nhất. Không xem seed chia batch là seed support hoặc phép thử độc lập.

### Kết quả thực đo

Các số là **Macro-F1**, không đánh tráo thành Accuracy.

| Task / cấu hình | Macro-F1 | Accuracy | Đánh đổi |
|---|---:|---:|---|
| Sáu lớp, baseline không reference | 44,46% | 43,88% | Mốc so sánh |
| Sáu lớp, proxy + memory .25 | **51,24%** | **50,52%** | Recall cả sáu lớp tăng trên full reference |
| Sáu lớp, proxy + memory .5 | 52,74% | 52,45% | Recall Imposter giảm 2,8 điểm; Misleading giảm 1,2 điểm |
| Sáu lớp, đỉnh screen memory K200 | 54,23% | Xem runs.json | Không đạt ràng buộc recall; không chọn chỉ vì điểm cao nhất |
| Hai lớp, baseline không reference | 56,64% | 73,74% | Nhãn lệch 499 Real / 2.498 Fake |
| Hai lớp, baseline + .25 StatA | **60,77 ± 0,57%** | **74,51% trung bình** | Recall Real 46,01%, Fake 80,21%; đủ năm seed giảm Fake dưới 3 điểm |

Tăng sáu lớp thận trọng **6,78 điểm Macro-F1**, hai lớp **4,13 điểm**. Với năm tập tham chiếu 90%, sáu lớp memory .25 đạt **50,89 ± 0,23%**, cả năm nằm trong giới hạn giảm recall 3 điểm. Memory .5 đạt **52,59 ± 0,47%**, nhưng hai tập vượt giới hạn giảm recall nhẹ (tệ nhất 3,8 điểm), vì vậy không gọi cấu hình này ổn định theo tiêu chí cũ. Không tự hạ tiêu chí để promote.

Whitening/ZCA, tăng proxy lên 2.000 bước và transport prior hai lớp không cải thiện; gộp nhiều mode Fake tốt nhất cũng không vượt binary StatA blend. OT prior có thể làm gần toàn Fake: khớp soft marginal không đồng nghĩa phân bố argmax đúng. Kết quả sáu lớp cao nhất khoảng54% vẫn chưa giải quyết phần lớn lỗi. Cấu hình và nhãn chế độ học được ghi ở `configs/fakeddit_v3/zero_candidate_v1.json`; baseline/demo chưa bị thay tự động.

### Kiểm chứng và giới hạn

- 311 metric replay của các hướng đầu và **88 replay bổ sung** bằng sklearn độc lập; tổng399 bản ghi. Kiểm checksum nguồn, replay state, đổi thứ tự và chạy từng query đều đạt cho memory predictor. Graph và một batch StatA được replay riêng.
- Bootstrap ghép cặp phân tầng 1.000 lần cho memory .25: khoảng95% của chênh Macro-F1 **+5,46 đến +8,15 điểm**. Đây là khoảng có điều kiện trên cấu hình đã chọn, **không sửa được thiên lệch do thử nhiều lần trên dev**.
- 14 unit test liên quan proxy/memory/graph/fusion đạt. Lưu score, state, pseudo-reference ID, cấu hình và checksum; không bịa số liệu hoặc đổi nhãn/mẫu để tăng điểm.
- Chưa có đánh giá test độc lập; chưa calibration, explanation intervention hoặc tích hợp serving cho ứng viên memory/StatA mới. Không dùng đóng góp estimator như đóng góp ba modality hoặc xác suất modality đúng. Điểm softmax chưa phải confidence đã hiệu chuẩn.

Artifact: `results/zero_shot/pipeline_search/dev_n2997/` gồm các thư mục từ `zero_pipeline_search_v1` đến `zero_binary_modes_v1`; audit độc lập ở `artifacts/fakeddit_v3/result_audits/zero_pipeline_search_v1/` và `zero_memory_v1/`. Lệnh audit bổ sung: `.venv/bin/python tools/audit_zero_memory.py` (output độc quyền; từ chối ghi đè audit đã có). Không chạy lại job backbone để replay các kết quả này.

Tự đánh giá theo skill agent-self-evaluation: accuracy4/5 (399 replay và state khớp, còn dev selection bias); completeness4/5 (hai task có cải thiện thực đo, chưa tích hợp explanation/test độc lập); clarity4/5 (tách Macro-F1/Accuracy, reference và transductive, còn nhiều cấu hình nghiên cứu); actionability4/5 (predictor, config và state đầy đủ, binary serving phụ thuộc batch chưa triển khai); conciseness4/5 (bảng tóm tắt, chi tiết audit ở artifact). Trung bình4,0/5. Ưu tiên tiếp theo là đánh giá độc lập sau khóa cấu hình, kiểm bằng chứng và chỉ sau đó tích hợp serving; chưa tuyên bố dự án đã đạt độ chính xác mong muốn.

## Tiếp tục zero-shot trước, chuyển cải thiện sang few-shot — zero_candidate_v2

Theo yêu cầu tiếp tục cải tiến, đã kiểm thêm lựa chọn reference đa dạng, mật độ soft assignment, tinh chỉnh pseudo-label qua lân cận và ba cách chuyển sang few-shot. Cùng cohort/backbone/cache, 2.997 validate; không mở test hoặc gửi job. Nhãn train thật chỉ dùng ở nhánh few-shot với đúng384 support/seed cũ; nhánh zero-shot không nhận nhãn thật trong fit.

### Cải thiện zero-shot được giữ làm ứng viên

Không chọn mẫu đa dạng hơn một cách mặc định: top50 theo margin vẫn tốt hơn các mức phạt redundancy đã thử. Hướng có tín hiệu là **mật độ class-conditional mềm**: từ assignment prompt, tính log-mean-exp similarity có trọng số với reference train, chuẩn hóa theo tổng mass mỗi lớp. Khi tinh chỉnh reference, bỏ self-neighbor và trừ mass của chính mẫu khỏi mẫu số; tránh mẫu tự xác nhận nhãn của nó. Ba vòng cập nhật assignment = .5 assignment prompt ban đầu + .5 softmax((.5 density + .5 prompt cosine)/.01). Không thêm query vào bước fit.

Với query, refined cosine = .25 prompt cosine + .75 density (beta30). Softmax scale100; điểm cuối = .75 ứng viên proxy-memory v1 + .25 điểm refined. Đây là thiết kế thực nghiệm riêng có nhãn giả, không gọi là tái lập InMaP/OT-CLIP hoặc hiểu ngữ nghĩa ảnh–tiêu đề. Predictor `zero_adapt.predict_refined_memory` không nhận nhãn; chạy từng mẫu và đổi thứ tự query không đổi kết quả.

| Sáu lớp | Macro-F1 full reference | Accuracy | Macro-F1 năm reference subsets90% |
|---|---:|---:|---:|
| Baseline reference-free | 44,46% | 43,88% | Không áp dụng |
| Proxy-memory v1 | 51,24% | 50,52% | 50,89 ± 0,23% |
| **Refined mixture v2** | **52,92%** | **52,55%** | **52,96 ± 0,33%** |

V2 tăng **8,46 điểm Macro-F1** so baseline, **1,68 điểm** so v1 trên full reference. Recall full theo thứ tự True/Satire/FalseConnection/Imposter/Manipulated/Misleading:25,45/38,40/42,48/64,00/81,80/63,13%; tất cả cao hơn baseline. Năm reference subsets đều đạt screen giảm recall không quá3 điểm; tệ nhất giảm0,4 điểm. Đây là các tập con chồng lấp để kiểm độ nhạy reference, không phải năm test độc lập. Không chọn seed tốt nhất.

Refinement riêng đạt54,63% sáu lớp nhưng Imposter giảm19,6 điểm; binary độc lập đạt61,32% nhưng recall Fake giảm15,77 điểm. Không tự nới tiêu chí để chọn các đỉnh này. Binary thận trọng vẫn giữ prompt+StatA60,77±.57%; thêm refinement nhẹ chỉ60,86%, chưa phải bước tăng rõ và vẫn phụ thuộc batch StatA.

### Chuyển kiến thức zero-shot sang few-shot: kết quả thực đo

Đã thử ba cơ chế, không mặc định zero-shot tốt hơn sẽ kéo few-shot lên:

1. **Trộn xác suất cố định:** weights0/.05/.1/.25, đủ5seed. Không tăng rõ sáu lớp, làm binary giảm. Bỏ hướng trộn trực tiếp.
2. **Đổi semantic prior bằng proxy đã thích nghi không nhãn:** blend50%/100% proxy vào anchor, giữ cùng support/C/head. Six76,05%/75,27%, binary76,68%/75,62%; thấp hơn baseline. Không thay prompt prior cũ.
3. **Thêm đặc trưng phi tuyến từ reference:** sáu density score hoặc300 kernel response; support học trọng số, giữ nguyên prior, raw VTR và covariance residual. Reference để tính đặc trưng loại toàn bộ support của seed hiện tại; không dùng self-match. Chuẩn hóa đặc trưng chỉ bằng support. Giữ đúng384 nhãn, C chọn trên train trước đây và5seed. Với refined density, raw feature và classifier đủ coefficient để replay trên query mới.

| Few-shot384, mean±std Macro-F1 | Baseline | Density bổ sung tốt nhất trong grid |
|---|---:|---:|
| Sáu lớp | 76,59 ± 0,66% | 76,86 ± 0,61% |
| Hai lớp độc lập | 79,46 ± 0,99% | 79,30 ± 0,68% |

Sáu lớp gain theo seed:+.384,+.570,+.489,+.185,−.254 điểm. Chỉ4/5seed tăng và mean chỉ+.275 điểm, **không đạt tiêu chí +1 điểm và5/5seed**. Binary chưa cải thiện. Giữ few-shot baseline hiện tại; không promote một nâng cấp chỉ vì vài seed đẹp. Artifact memory_feature_bridge_v1 trước đó lưu covariance residual trên query để replay lượt nghiên cứu; không coi đó là model serving tổng quát. Refined_feature_bridge_v1 đã lưu covariance coefficient và audit replay đủ30 head bằng coefficient/reference.

### Kiểm tra và bàn giao

- 398 metric record mới replay độc lập bằng sklearn;30 head refined-feature replay từ coefficient; state zero v2 replay, singleton và query-order invariance đạt.17 test proxy/memory/graph/fusion đạt, lint/compile/diff-check đạt; Graphify cập nhật575nodes/1793edges, AST-only.
- Bootstrap ghép cặp phân tầng1.000 lần: gain v2 so baseline CI95% **+7,03 đến +9,81 điểm**; so v1 **+.95 đến +2,50 điểm**. Khoảng có điều kiện trên ứng viên đã chọn; **không hiệu chỉnh repeated dev selection**. Không dùng để khẳng định kết quả test.
- Cấu hình phiên bản mới `configs/fakeddit_v3/zero_candidate_v2.json` giữ state cũ, thêm state refinement/hash và fingerprint reference. Không ghi đè v1/default demo. Chưa kiểm calibration, can thiệp giải thích hoặc serving cho ứng viên v2.
- Kết quả zero trong `results/zero_shot/pipeline_search/dev_n2997/`: `diverse_memory_transfer_v1`, `refinement_bridge_v1`, `refined_mix_v1`, `refined_mix_confirmation_v1`. Few-shot ở `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/memory_feature_bridge_v1` và `refined_feature_bridge_v1`. Audit `artifacts/fakeddit_v3/result_audits/zero_transfer_v1/`.

Hướng được bằng chứng ủng hộ hiện tại: giữ prior prompt gốc làm neo, bổ sung mật độ reference mềm có regularization; không thay toàn bộ anchor bằng pseudo-label proxy hoặc cộng mù điểm zero-shot vào few-shot. Phần chuyển sang few-shot còn yếu; chưa có cơ sở hứa tăng mạnh hoặc coi vấn đề đã giải quyết. Đánh giá độc lập sau khóa cấu hình, kiểm faithfulness và calibration vẫn chưa thực hiện.

Tự đánh giá theo agent-self-evaluation: accuracy4/5 (398replay/30head, còn selection bias); completeness4/5 (đã thử cảZS vàfewshot, thiếu đánh giá độc lập/serving/evidence); clarity4/5 (tách gain và lớp bị giảm, tài liệu nghiên cứu vẫn dài); actionability4/5 (state/hash/predictor/config đủ, chưa tích hợp production); conciseness4/5 (bảng kết quả và link audit). Trung bình4,0/5. Ưu tiên là giữ một ứng viên có thể kiểm chứng, bổ sung đánh giá độc lập, và chỉ giữ cầu nối few-shot nếu vượt screen đã đặt.

## Giảm hubness và kiểm tra giải thích thật — zero_candidate_v3

Lượt này kiểm riêng chất lượng dự đoán và chất lượng giải thích. Dùng cùng cache/cohort, không mở test, không gửi job. Thử hub correction và chọn lại reference theo assignment đã refinement; không dùng nhãn thật để fit.

### Phương pháp và kết quả

Một reference có similarity cao với nhiều mẫu có thể ảnh hưởng nhiều query. Thử giảm trọng số reference này bằng `exp(-.5*(h_j-mean(h)))`, trong đó h_j là log-mean-exp similarity với train reference khác, bỏ self-neighbor. Hệ số này không dùng nhãn hoặc query dev để fit. Tính lại density có trọng số và mẫu số theo mass có trọng số; giữ neo prompt, kết hợp .5 proxy-memory v1 + .5 refined density. Đây là giả thuyết kỹ thuật riêng, không gọi tái lập CSLS hoặc một bài báo khác.

| Sáu lớp, cùng validate2.997 | Macro-F1 | Accuracy | Macro-F1 năm reference subsets90% |
|---|---:|---:|---:|
| Baseline reference-free | 44,46% | 43,88% | — |
| V2 | 52,92% | 52,55% | 52,96 ± 0,33% |
| Hub-corrected v3 | 53,60% | 53,85% | 53,54 ± 0,18% |

V3 giảm recall tối đa2,8 điểm so baseline ban đầu, đủ giới hạn3 điểm ở cả năm reference subsets. Nhưng **so trực tiếp v2, Satire và Imposter cùng giảm3,2 điểm**. Bootstrap ghép cặp phân tầng1.000 lần cho gain v3−v2 CI95% **−.16 đến +1,53 điểm**; còn chưa hiệu chỉnh việc chọn nhiều lần trên dev. Vì vậy chưa có cơ sở khẳng định v3 vượt v2 rõ rệt hoặc promote thay v2. Trộn cố định50/50 v2/v3 đạt53,35%, không tạo bước tăng lớn. Đỉnh refined-top50 đạt54,86% nhưng giảm recall Imposter16,2 điểm so baseline; không chọn. Binary hub correction chưa vượt ứng viên prompt+StatA hiện tại.

Cấu hình `configs/fakeddit_v3/zero_candidate_v3.json` là **ứng viên nghiên cứu**, không thay default. Loader kiểm state/hash, fingerprint reference, thứ tự reference, teacher và hằng số recipe; từ chối cấu hình khai báo khác công thức thực chạy. Nhãn train được loại khỏi dữ liệu trước khi tạo scorer.

### Đã kiểm tra giải thích bằng can thiệp thật

Đã nối `RefinedZeroHead` vào `evidence.explain`: mỗi can thiệp chạy lại đầy đủ scorer, gồm proxy-memory, refined density và hub correction. Logits tương đương là log của decision score chưa calibration; đo margin giữa **target và rival ban đầu**, không đổi lớp mục tiêu sau can thiệp. Hai estimator đóng góp cộng được vào decision score; **không gọi chúng là đóng góp ảnh/tiêu đề/quan hệ hoặc đóng góp vào logit**. Không có gate học ba nhánh trong ứng viên này.

Pilot cố định hai cặp đã có span review (`8klg54`, `bi8yig`), không chọn ví dụ đẹp sau khi xem giải thích. Chạy native frozen encoder cho66 ảnh nguyên/che và7 tiêu đề nguyên/xóa;78 lượt classifier của v2. Sau đó replay đủ78 lượt từ feature đã lưu và chấm mới v3 trên cùng can thiệp, không mã hóa backbone lại. Đây là engineering pilot hai ví dụ, không phải metric faithfulness/accuracy của dataset. Runtime ảnh local vẫn chưa có parity với runtime image cache lịch sử; phép đối chiếu can thiệp dùng cùng runtime local, không lấy native pilot thay metric cache.

Mỗi vùng của lưới2×2 có ba đối chứng ngẫu nhiên khác nhau, cùng kích thước; so che màu với Gaussian blur. Tiêu đề giữ offset code point về chuỗi gốc, bảo vệ `no`/`ussr` ở mẫu tương ứng; không tự phân đoạn ngôn ngữ khác. Các cụm được xóa không có đủ ba đối chứng khớp độ dài hợp lệ. Không được thay bằng đối chứng sai kích thước rồi gọi là tương ứng.

**Kết quả:** không có vùng/cụm ứng viên ổn định qua hai cách che ở cả hai ví dụ. Một số vùng vượt đối chứng khi che màu nhưng không còn vượt khi blur. Chưa thể từ đó nói vùng giả mạo hoặc lý do mô hình đúng; cả hai trả `insufficient`, có reason codes cho thiếu matched control, mask instability và rule chưa được kiểm định. Điểm dự đoán cao không làm evidence tự thành available.

Phát hiện và sửa lỗi deadline: trước đây lần gọi predictor cuối có thể vượt thời gian mà không gắn `EXPLANATION_BUDGET_EXCEEDED`; nay kiểm cả sau khi predictor trả về. Bổ sung `controls_per_intervention` (mặc định1 để tương thích; pilot dùng3), controls độc nhất, lưu estimator contribution trước/sau và phân biệt rule chưa audit với không tìm được ảnh hưởng cục bộ. Không tự bật `audit_passed` cho method mới.

[RISE](https://arxiv.org/abs/1806.07421) dùng randomized masks và đánh giá deletion/insertion; lưới và blur ở đây chỉ là **occlusion**, không phải tái lập RISE. [ROAR](https://research.google/pubs/evaluating-feature-importance-estimates/) nhắc rằng giải thích cần kiểm chứng so ngẫu nhiên; dự án không chạy remove-and-retrain và không gọi pilot này là ROAR. Chưa có pointing annotation, reviewer độc lập, kiểm đa ngôn ngữ hoặc metric faithfulness toàn tập.

### Artifact và giới hạn bàn giao

- Trang xem hai ví dụ: `results/explanations/refined_zero_v3/two_pairs_replay_v1/review.html`. Lưới chỉ là tọa độ can thiệp; không tô như bằng chứng đã xác thực. Bảng lưu delta margin, delta đối chứng và số matched controls.
- Native capture: `results/explanations/refined_zero_v2/two_pairs_v1/`; replay mới: `results/explanations/refined_zero_v3/two_pairs_replay_v1/`. Có feature, input hash/index, trace, score trước/sau, offset/box và budget/latency; có checksum.
- Phương pháp: `results/zero_shot/pipeline_search/dev_n2997/hub_correction_v1/` và `hub_confirmation_v1/`; so tradeoff/CI ở `artifacts/fakeddit_v3/result_audits/hub_tradeoffs_v1/`.
- 66 metric replay bằng sklearn độc lập;78 native classifier-call replay; state v3 full-dev khớp scores lưu;33 test liên quan đạt, gồm deadline cuối, controls độc nhất và recipe bị sửa. Lint/compile/diff check đạt.
- **Chưa hoàn tất:** giải thích batch-context cho binary prompt+StatA. Không dùng scorer từng mẫu để giả vờ giải thích classifier transductive; cần giữ context cố định và chạy lại đủ batch. Chưa phục vụ v2/v3 qua demo chính, chưa calibration hoặc test độc lập. Không thay few-shot baseline từ lượt này.

Tự đánh giá theo agent-self-evaluation: accuracy4/5 (replay thật và phản chứng được, còn dev selection/runtime parity); completeness4/5 (cải tiến và giải thích sáu lớp đã kiểm, còn binary batch-context và faithfulness toàn tập); clarity4/5 (phân biệt điểm tăng với bằng chứng yếu, tài liệu vẫn dài); actionability4/5 (scorer pin/config/HTML/trace có thể kiểm lại, chưa demo serving); conciseness4/5 (bảng và link artifact thay log dài). Trung bình4,0/5. Kết luận giữ v2 làm ứng viên thận trọng, v3 là nhánh đánh đổi; không gọi điểm tăng nhỏ là cải thiện chắc chắn và không dựng giải thích khi can thiệp chưa đủ bằng chứng.

## Sửa prior và chọn reference đúng điểm nghẽn — contextual_zero_upgrade_v1

Theo yêu cầu tiếp tục tăng độ chính xác, lượt này chẩn đoán lỗi trước khi thêm bước mới. Tất cả metric dưới đây trên cùng2.997 official validate và MetaCLIP2 Worldwide đóng băng. Không mở test, không tải weights, không mã hóa dataset lại hoặc gửi job. Có đọc nhãn sau fit để chẩn đoán và đánh giá; **không dùng nhãn thật để fit proxy, chọn ID reference hoặc cập nhật StatA**. Việc thiết kế/chọn cấu hình sau khi xem dev là supervision lịch sử, không gọi toàn bộ nghiên cứu là strict zero-shot không có lựa chọn bằng nhãn.

### Điểm nghẽn xác nhận được

V2 có1.422 lỗi; chỉ38,54% lỗi có nhãn đúng đứng thứ2. Sửa top2 không xử lý được phần lớn lỗi. V2 sửa368 lỗi của baseline nhưng làm sai thêm108 mẫu. Predicted counts `[400,237,421,987,577,375]` so support `[499,500,499,500,500,499]`: vẫn dư Imposter và thiếu Satire.

Reference do prompt gán nhãn giả **True** có độ nhiễu cao: top50 chỉ8True nhưng28Manipulated. Đây là **nhãn giả sai**, không chứng minh nhãn dataset bị đảo hoặc ảnh bị lỗi. Đối chứng cùngK200: reference cũ có53True/77Manipulated; reference theo margin sau refinement có67True/36Manipulated. Chưa sạch, nhưng nhiễu Manipulated giảm. Các nhãn thật chỉ được đọc khi audit sau khi ID đã cố định; không lọc reference bằng chúng.

Đã thử bảy teacher, hai ngân sách và ba mức trộn: image-heavy, title-only, title-majority, equal-modal, minimum log probability, rank consensus và refined pseudo-label. Chỉ tăng vai trò title/đồng thuận không cải thiện đủ. Hướng tốt hơn là **chọn top margin của log refined assignment so với lớp cạnh tranh mạnh nhất**, thay vì dùng teacher prompt ban đầu. Giữ200reference/lớp, proxy temperature.04, memory beta30, trộn cosine prompt/memory50/50 và proxy/memory50/50. Inductive Macro-F1 sáu lớp54,99%; năm reference subsets54,62±.27%. Một số subsets vượt giới hạn giảm recall Imposter nên chưa chọn làm default. Đỉnh55,70% có đánh đổi lớn hơn.

### Cơ chế contextual zero-shot

StatA trước đây khởi tạo từ prior prompt yếu. Đã mở rộng API nhận **prior class không nhãn tường minh**; mặc định giữ nguyên công thức cũ và kiểm array-equality với code lưu trữ. Sáu lớp nhận prior từ repaired memory và centroid của pseudo-reference. Binary dùng style prompt bank đã có, với hai anchor riêng; không collapse argmax sáu lớp. Với binary, prior tương đương điểm style prompt gốc: không gán lợi ích của việc đổi bank cho một thuật toán mới.

Thử batch75/150/300, neighbors3/10, ba hình học VTR/quan hệ và PCA64/256 chỉ fit trên train không nhãn. VTR/PCA chưa vượt paired geometry; không thêm chúng vào ứng viên. Kiểm riêng Gaussian likelihood temperature25/50/100/200, giữ hệ số graph sau chuẩn hóa cố định để tách hiệu ứng likelihood khỏi smoothing. Đây là tham số thích nghi, **không phải temperature scaling của Guo để calibration**.

| Phương án | Task | Macro-F1 mean±std (%) | Điều kiện |
|---|---|---:|---|
| Prompt + StatA cũ | 2way | 60,77±.57 | Mốc trước lượt này |
| **Style Prompt + StatA, batch150** | 2way | **63,97±.33** |150query/batch, neighbors3, likelihoodT50 |
| V2 trước contextual | 6way |52,92 | Inductive reference adaptation |
| **Repaired-Margin Memory + Reference-Centroid StatA** |6way| **58,17±.16** |75query/batch, likelihoodT25 |
| **Reference-Prior Context Fusion** |6way| **54,73±.06** |90% v2 +10% contextual score |

Các± trong bảng contextual là **grouping seed**, đủ11/23/37/53/71, không phải train/support seed hoặc chọn seed tốt nhất. Binary Accuracy76,75%; recall Real51,62%,Fake81,77%, so mốc cũ46,01%/80,21%. Mức tăng Macro-F1 **+3,20 điểm** đến từ style prior phù hợp hơn và batch ổn định hơn; style+StatA batch75 đã đạt63,32±.39%, batch150 tăng thêm khoảng.65điểm. Không gộp tác dụng tăng batch vào riêng công thức prior mới.

Sáu lớp raw58,17% tăng **5,25 điểm** so v2, nhưng recall Imposter giảm4,36điểm và Misleading giảm7,82điểm. Không xem đây là nâng cấp đạt mọi tiêu chí. Trộn contextual10% đạt54,73%, cao hơn v2 **1,81 điểm**, giảm recall ít hơn. Qua **6reference pools ×5grouping seeds**, nhánh10% có worst matched recall−2,20điểm; mean qua5reference subsets sau khi lấy trung bình grouping là **54,54±.33%**. Không coi30cells là30replicate độc lập. Mức15% đạt55,38% full reference nhưng worst recall−3,006điểm, vượt giới hạn3điểm rất nhẹ; vẫn không tự nới tiêu chí sau khi xem số. Raw contextual trên5reference subsets đạt58,29±.19%, nhưng worst recall−8,42điểm.

Cohort-prior-constrained decoding trên toàn query không nhãn cho binary64,14±.57%, nhưng giảm recall Real khoảng10điểm so raw63,97% và giả định tỷ lệ cohort1:5. Không giữ làm ứng viên thông thường. Six ép prior đồng đều mạnh làm Imposter giảm lớn. Đây là điều chỉnh quyết định dùng quota đã biết, không phải confidence calibration hoặc chế độ dự đoán độc lập một ảnh.

### Confidence và few-shot: không lấy tăng Macro-F1 để che phần giảm

Đánh giá confidence thô, không fit T/ngưỡng trên dev, NLL dùng common probability floor1e-15:

| Phương án | NLL | Brier | ECE |
|---|---:|---:|---:|
|Binary cũ|.506|.340|.049|
|Binary Style–StatA150|1.137|.425|.207|
|Six v2|1.336|.617|.104|
|Six contextual raw|11.615|.856|.428|
|Six contextual10%|1.332|.607|.101|

**Raw posterior StatA rất quá tự tin**, dù Macro-F1 cao hơn; không gọi score đó là confidence đáng tin. Nhánh conservative giữ confidence diagnostic gần v2, chưa phải calibrated. Model output mới vẫn cần review khi chưa fit calibration/threshold; không gắn calibration của classifier cũ sang classifier mới.

Đã thử chuyển prior của head few-shot384 vào cùng cơ chế contextual, support mean prototypes, temperature prior1/2 và đủ **5support seeds ×5grouping seeds**. Cả hai task giảm: nhánh tốt nhất trong grid (blend25%,priorT1) binary77,68±1,62% theo support marginal, sáu lớp75,20±1,08%, so79,46%/76,59% baseline cùng support. Giữ few-shot cũ; không giả định zero-shot cải thiện sẽ tự tăng few-shot. Không chọn một factorial cell đẹp hoặc gọi25cells là25seed độc lập.

### API, giải thích và sửa lỗi phần mềm

- `RepairedMemoryHead` và `predict_proxy_memory(memory_count=200,memory_weight=.5)` phục vụ prior mới; mặc định50/.25 của v1 giữ nguyên. Config `zero_candidate_v4.json` là prior inductive nghiên cứu.
- `ContextualZeroHead.predict_batch` và `predict_pair` buộc truyền context rõ, chạy lại toàn bộ StatA khi target thay đổi; singleton trả `fallback_no_context`, không gán metric batch cho dự đoán một mẫu không context. Config `zero_context_candidate_v1.json` là raw branch, `zero_context_candidate_v2.json` là fusion thận trọng. Loader kiểm state/prompt hash, recipe, task và prototype khớp style bank. Demo/launcher mặc định chưa thay.
- Phát hiện nguy cơ `log(0)` do dùng floor float64 trên array float32; cast float64 trước log để logits luôn hữu hạn. Đây là sửa API mới, **không phải nguyên nhân giải thích metric cũ thấp**. Thêm regression test posterior chứa0/1.
- Sửa reason code: thiếu threshold review trả `REVIEW_THRESHOLD_NOT_FITTED`, không gọi thành `LOW_CONFIDENCE` khi raw score có thể cao. Prediction/evidence status vẫn độc lập.
- Với explanation từ posterior gần0/1, log-margin nhạy với floor số học. Bổ sung `score_space=decision_score`, đo margin bounded trên score nguyên bản, lưu vector đo trước/sau và đơn vị. Không dùng đóng góp logit tuyến tính như đóng góp xác suất. Giữ target/rival ban đầu và chạy lại **đủ batch context** sau từng che/xóa.
- Đã replay hai native pairs cho **cả hai task**, context149/74mẫu cố định chọn bằng hash, không dùng nhãn.156full-batch updates,148intervention score replays, không mã hóa backbone lại. Trên decision-margin không có candidate ổn định qua mean/blur ở bốn trường hợp; evidence vẫninsufficient. Có4structured outputs schema-valid với prediction_status=review_required. Không gắn available từ rule audit của model cũ.

### Bằng chứng và phạm vi còn lại

768 metric records đối chiếu sklearn độc lập,15 contextual runs (đủ5grouping seed cho2task và conservative6) replay khớp model API, finite logits và prior inductive cũng khớp state. Bootstrap ghép cặp phân tầng1.000 lần, trung bình gain trên5grouping seeds: binaryCI95% **+1,17 đến +5,11 điểm**, conservative six **+1,13 đến +2,49 điểm**. Đây là **conditional CI sau adaptive reused-dev selection**, không sửa được selection bias hoặc chứng minh generalization lên test.

Artifact nghiên cứu nằm trong `results/zero_shot/pipeline_search/dev_n2997/` từ `teacher_repair_v1` đến `context_reference_confirmation_v1`. Audit: `artifacts/fakeddit_v3/result_audits/zero_error_focus_v1`, `zero_context_upgrade_v1`, `zero_context_confidence_v1`, `context_evidence_score_v1`. Few-shot transfer: `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/support_prior_context_v1`. Giải thích: `results/explanations/contextual_zero/two_tasks_two_pairs_v2`; `_v1` giữ bản log-margin để đối chiếu, không ghi đè.

Nhánh contextual là **transductive zero-shot adaptation**, có fit thống kê bằng query không nhãn, không phải baseline reference-free/không cập nhật tham số. Six còn dùng2.999reference train không nhãn; binary tốt nhất không cần reference train cho prototype, chỉ style prompts và query context. Không tuyên bố semantic verification từ kết quả hoặc vùng có ảnh hưởng. Test chính thức, calibration mới, kiểm đa ngôn ngữ, faithfulness quần thể và tích hợp demo/job vẫn chưa thực thi. Giữ cấu hình nghiên cứu có thể replay, không tự publish/deploy hoặc thay default.

Tự đánh giá theo agent-self-evaluation: accuracy4/5 (768replay,15runtime runs,148interventions, còn selection bias); completeness4/5 (hai task tăng và bridgefewshot đã kiểm, thiếu independenttest/calibration/serving); clarity4/5 (tách raw/conservative/confidence và các trục seed, tài liệu nghiên cứu dài); actionability4/5 (API/config/state/structuredoutputs có thể replay, chưa launcher mới); conciseness4/5 (bảng và audit thay toàn log). Trung bình4,0/5. Không nhận tăng F1 làm chứng cứ confidence hay giải thích đã tốt hơn; ưu tiên khóa một chế độ context/recipe trước kiểm độc lập.

## Kiểm riêng few-shot cùng384 support — few_extensions_v1

Đã tiếp tục theo yêu cầu kiểm tra few-shot, giữ cohort, MetaCLIP2 đóng băng,384 support/seed (64/lớp nguồn) và đủ5support seeds11/23/37/53/71. Chỉ dùng377train.selection đã có để chọn cấu hình; cal_fit/cal_eval/review giữ nguyên. Không đọc raw, mã hóa dataset, tăng nhãn support hoặc mở test. Mọi lựa chọn mới được ghi `selection.json` trước khi nạp validate. Đây vẫn là nghiên cứu trên dev đã dùng nhiều lần.

### Các hướng đã thực thi

1. **Regularization / Semantic–Covariance tuning:** mở rộng C, độ mạnh prior prompt, regularization nhánh quan hệ, covariance shrinkage và mức trộn covariance. Ba family, mỗi family8config, đủ5seed. Mỗi head vẫn là affine VTR nhỏ; không thêm backbone hoặc dữ liệu. Family mới kế thừa C được chọn ở lượt trước nên không tuyên bố tổng ngân sách tìm kiếm lịch sử hoàn toàn tương đương.
2. **OOF Decision Correction:** bốn fold trong384support, tách theo group và sáu lớp nguồn. Score của mỗi mẫu được tạo bởi head không thấy nhãn mẫu đó. Fit bias/diagonal/full score correction bằng những nhãn support này; lựa chọn penalty bằng train.selection. Có identity và scalar-temperature controls. Scalar T giữ argmax; correction ma trận có thể đổi dự đoán, không gọi nó là confidence calibration đã được xác nhận. Fold correction về đúng một affine head, kiểm bằng đại số/prediction replay.
3. **OOF RBF Score Mapper:** OvR kernel nhỏ trên score OOF, có normalization chỉ fit từ support OOF; lưu dual coefficients không pickle. Các cấu hình kernel bị train.selection bác bỏ ở cả hai task; không mở dev để chọn kernel đẹp hơn.
4. **Support-Conditioned Prior:** trộn prior prompt với mean VTR theo lớp của384support, định mức norm để tách hiệu ứng hướng prior và độ lớn. Có thông tin quan hệ trong empirical prior. Không dùng mean hoặc nhãn của selection/dev vào bước fit.
5. **Learned-Geometry Context:** thử StatA trên support-scaled VTR, VTR ghép logit của head đã học, và score geometry có hằng số để giữ độ lớn margin binary. Tách support-seed và grouping-seed; đánh giá25cells cho candidate binary được chọn. Thay geometry chưa tạo nâng cấp hữu ích.
6. **Joint-Rotation Relation Ensemble:** năm phép xoay trực giao cố định, dùng chung cho ảnh, title và prompt anchors. Cosine / điểm prompt giữ nguyên (parity1e-10), còn abs-difference/product trong hệ tọa độ mới tạo các relation readout khác. So với năm bootstrap heads và identity; cùng384nhãn gốc. Bootstrap lặp lại ID trong support có chủ đích, giữ quota source-class, không thay dataset hoặc bổ sung nhãn. Ensemble có chi phí/head count lớn hơn; không trình bày là cùng dung lượng model.

### Kết quả trên2.997 official validate

Các số là Macro-F1 mean±std qua5support seeds; bảng là các candidate được chọn trên train trong từng family, không phải chọn seed tốt nhất.

| Family / candidate | 2way | 6way |
|---|---:|---:|
| Baseline Semantic–Covariance cũ |79,46±.99%|76,59±.66%|
| C grid mở rộng |78,91±.52%|76,47±.80%|
| Relation regularization / semantic prior |79,46±.99% (baseline)|76,46±.97%|
| Covariance shrinkage / mixing |79,09±1,16%|76,65±.68%|
| OOF affine decision correction |79,46±.99% (identity)|76,34±.73%|
| OOF kernel score correction |79,46±.99% (identity)|76,59±.66% (identity)|
| Support-conditioned prior |79,46±.99% (baseline)|75,97±.77%|
| Learned-geometry context |79,37±1,04%|76,59±.66% (identity)|
| Rotation/bootstrap policy được chọn tổng thể |79,32±.95% (bootstrap25%)|76,59±.66% (identity)|

Riêng phép so sánh rotation-only đã định trước đạt **76,85±.68%** sáu lớp, nhưng thấp hơn identity trên train.selection nên không phải policy thắng; cũng không vượt mốc nghiên cứu density-feature76,86±.61% của lượt trước. Hiệu ứng so với baseline76,59% chỉ+.26điểm và cần5head. CI95% conditional paired bootstrap1.000lần là **−.045 đến +.550điểm**. Covariance candidate76,65% chỉ+.065điểm, CI **−.004 đến +.140điểm**. Cả hai không vượt screen +1điểm ổn định; không tự hạ tiêu chí để tạo “cải thiện”.

Train.selection377 còn có nhiễu xếp hạng: ví dụ C=.3 binary tăng trên selection nhưng thấp hơn C=1 trên validate. Không kết luận có lỗi code vì một thay đổi train-selected giảm dev, cũng không quay lại chọn config dựa trên dev để báo thành công. Các thử nghiệm này chưa chứng minh đã chạm trần backbone hoặc dataset có nhãn sai.

### Kiểm tra và quyết định giữ/bỏ

- **760model/metric records** của cả train.selection và dev được dựng lại từ weights/state rồi đối chiếu sklearn độc lập; không chỉ đọc lại bảng JSON. Support/selection tách nhau; số nhãn không đổi; reserved calibration roles không được dùng fit/chọn các candidate mới.
- Các default của `fit_stage`/`fit_prompt_prior` giữ nguyên. Runner replay10head baseline của hai task trên toàn validate, logits khớp artifact cũ trong1e-6. Có kiểm signed coordinate permutation, norm/shape guards, OOF fold algebra/common-logit-shift invariance và kernel coefficient replay.
- Các API mới là tùy chọn nghiên cứu; không thay job/demo, weights hoặc calibration của baseline. Model chọn identity vẫn đúng baseline. Chưa fit calibration mới cho các candidate đã bị bác bỏ.
- Các tham số prior/support-mean/covariance chỉ fit từ384support;377selection là ngân sách chọn model dùng chung với baseline, không che giấu là không có nhãn ngoài384 trong toàn bộ protocol.

**Kết luận lượt này:** chưa có nâng cấp few-shot đủ bằng chứng ở cùng384support. Giữ baseline2way79,46%/6way76,59%; mốc76,86% vẫn là tín hiệu nghiên cứu nhỏ, không phải cải thiện chắc chắn. Không ghép StatA hoặc nhiều head vào default khi chúng chưa hơn đối chứng.

Các learning-curve đã có vẫn cho thấy tăng ngân sách lên1.200support (200/lớp nguồn) đạt binary81,20±.55% và six80,67±.33%. Đó là **tăng ngân sách nhãn**, không phải cải tiến cùng64shot; không lấy các số đó để che kết quả âm ở384support.

Artifact nằm dưới `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/`: `few_regularization_v1`, `oof_correction_v1`, `oof_kernel_v1`, `support_prior_v1`, `learned_context_v1`, `rotation_relation_v1`. Audit `artifacts/fakeddit_v3/result_audits/few_extensions_v1/report.json`. Code dùng lại ở `decision_correction.py`, các tham số tùy chọn của `block_heads.py`/`binary_first.py`; mặc định cũ không đổi. Không có data/manifest/protocol cũ bị ghi đè.

Tự đánh giá: accuracy4/5 (760replays và baseline parity, còn reused-dev bias); completeness4/5 (sáu hướng đã chạy đủ protocol, chưa có gain ổn định); clarity4/5 (phân biệt family control với policy được chọn, tài liệu dài); actionability4/5 (code/state/selection tái lập được, chưa có nâng cấp để deploy); conciseness4/5 (bảng và link audit thay toàn log). Trung bình4,0/5. Không tuyên bố đã đạt mục tiêu tăng few-shot; bằng chứng hiện tại ủng hộ giữ baseline và không thêm bước làm giảm chất lượng.

## Few-shot: kiểm chứng mục tiêu 80% ở384support — metric_residual_v1

Tiếp tục trên cùng384support (64/lớp nguồn),5seed11/23/37/53/71 và2.997validate; không thay metric chính Macro-F1. Cấu hình được chọn bằng377train.selection trước khi đánh giá validate. Việc đã xem validate qua nhiều lượt khiến các kết luận vẫn mang tính nghiên cứu; test chưa mở. Mặc định baseline/job/demo không đổi.

Hai hướng mới: (1) kernel góc với khoảng cách Mahalanobis shrinkage học từ covariance trong lớp của support, có kernel góc thông thường làm đối chứng; (2) residual quadratic dùng phương sai riêng từng lớp, shrink về phương sai chung và chuẩn hóa cường độ trên support. Kiểm tra thêm ngưỡng quyết định nhị phân chọn trên train.selection; đây là ngưỡng phân lớp, khác ngưỡng confidence/review. Không fit bằng nhãn validate hoặc calibration.

| Candidate chọn trên train, mean±std5seed | 2way Macro-F1 | 6way Macro-F1 |
|---|---:|---:|
| Baseline Semantic–Covariance |79,46±0,99%|76,59±0,66%|
| Angular kernel |79,39±1,16%|76,21±0,78%|
| Mahalanobis angular kernel |45,46±0,00%|74,67±1,01%|
| Class-variance quadratic residual |79,55±0,84%|76,49±0,79%|
| Binary decision threshold |79,46±0,99% (ngưỡng0)|—|

Mahalanobis binary suy biến về dự đoán toànFake. Không coi đây là bằng chứng dataset sai; hướng học khoảng cách này không chuyển tốt từ support sang query trong cấu hình đã thử. Chưa xác lập nguyên nhân cơ chế riêng bằng thí nghiệm can thiệp. Residual binary chỉ tăng0,088điểm, không đạt tiêu chí nâng cấp ổn định+1điểm. Sáu lớp giảm nhẹ. Vì vậy không đưa các candidate vào phương pháp chính, không tuyên bố đạt80% với384support.

Đã replay **320record** (180kernel,140residual/threshold), tính Macro-F1 bằng sklearn độc lập và so logits lưu: sai khác tối đa0. Kiểm lại support384duy nhất/seed, selection377 không giao support và lựa chọn đúng bảng train. Test tổng hợp đối chiếu Woodbury với nghịch đảo covariance trực tiếp, tính đối xứng/đường chéo/PSD kernel, dự đoán theo từng mẫu và replay hệ số SVM. Các phép thử giữ ảnh, tiêu đề và đặc trưng quan hệ; không thay backbone hay tải weights.

Artifact: `results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/metric_kernel_v1` và `covariance_residual_v1`. Audit: `artifacts/fakeddit_v3/result_audits/few_metric_residual_v1/report.json`; lệnh replay `.venv/bin/python tools/audit_few_metric_residual.py`. Runner mới ở `tools/try_few_metric_kernel.py` và `tools/try_few_covariance_residual.py`; từ chối ghi đè output đã có.

Mốc1.200support đã đo trước đó là **81,20±0,55% binary /80,67±0,33% six**. Đây là ngân sách200/lớp nguồn, không phải cải thiện ở384support; không bảo đảm một phương pháp tốt hơn ở384 sẽ tốt hơn ở1.200. Không đổi tên Accuracy thành Macro-F1 hoặc chọn seed tốt nhất để vượt80.

Tự đánh giá: accuracy4/5 (320replay và dense oracle; reused-dev bias còn); completeness4/5 (đã kiểm hai hướng cùngngân sách, chưa đạt mục tiêu80); clarity4/5 (phân biệt ngân sách và hai task); actionability4/5 (runner/audit tái lập, giữ baseline); conciseness4/5 (bảng tổng hợp, không chép log).

## Kiểm luồng giải thích ảnh–tiêu đề — evidence_integrity_v1

Giữ nguyên phương pháp, cohort, support, prompt và tham số phân loại. Lượt này kiểm kỹ thuật giải thích; không tối ưu metric, không train thật hoặc tải/chạy backbone. Dùng fixture tổng hợp và replay trace có sẵn, không đọc dataraw/test.

### Lỗi đã tái hiện và sửa

- `evidence.py` từng nhận span chồng nhau, span chỉ có khoảng trắng, offset boolean và protected offset ngoài chuỗi. Nay kiểm toàn bộ offset theo Unicode code point trước khi gọi predictor; từ chối các trường hợp sai, không tự đoán tên riêng/phủ định. Nếu gửi hơn8span, ghi `TEXT_SPAN_LIMIT_EXCEEDED` và không báo available.
- Với1đối chứng, random image control có thể trùng chính ô đang đo. Nay tất cả đối chứng phải khác ô can thiệp và khác nhau, cùng kích thước. Ảnh/grid không đủ vị trí hợp lệ được ghi thiếu đối chứng, không bịa control.
- Ảnh EXIF xoay có thể được encoder xoay nhưng demo/overlay dùng kích thước raster chưa xoay. Nay demo chuẩn hóa EXIF trước, rồi dùng chung raster cho encoder, occlusion, PNG hiển thị và tọa độ. Không sửa quy tắc encoder/cohort hoặc các artifact cũ.
- Replay trước chỉ kiểm nhãn/điểm dự đoán, chưa kiểm chặt bằng chứng. Nay từ chối trạng thái trong/ngoài evidence không khớp, target sai nhãn, span sai chuỗi gốc, vùng ngoài raster, score/delta/direction sai và selected pair không tồn tại khi available. Đây là kiểm nhất quán dữ liệu, không phải chứng nhận tính đúng khoa học của giải thích.
- Lưu thêm gate weights và branch logits trước/sau từng can thiệp để rà việc chạy lại gate. Kiểm budget/threshold bằng chứng hữu hạn, fill RGB hợp lệ. Đóng góp trên logit hoặc margin vẫn giữ đúng đơn vị; estimator contribution của scorer phi tuyến không bị đổi tên thành đóng góp modality.

### Phần đã kiểm và giới hạn

Fixture dùng gate thật trên encoder giả xác nhận mỗi lần xóa cụm/che ảnh chạy lại cả classifier, giữ target/rival ban đầu; tổng đóng góp nhánh bằng margin và logits sau can thiệp tái dựng được từ gate/branches. Có kiểm Unicode chứa emoji/tiếng Việt, ảnh EXIF xoay, đối chứng cùng kích thước, lớp đổi sau xóa, mean/blur, ảnh grayscale/palette, timeout và tamper khi replay. Việc này không chứng minh vùng ảnh hưởng là vùng giả mạo, hoặc cụm bị xóa là nguyên nhân sự thật/giả.

Replay **536can thiệp lưu sẵn**:74từ2native pairs `refined_zero_v3/two_pairs_replay_v1`,462từ6pairs `diagnostics/evidence_micro_v3`. Score trước/sau, delta, hướng thay đổi và offset text khớp; sai số tối đa0; không có image control trùng ô chính trong hai tập trace này. Mọi variant trong các trace được kiểm vẫn không có trạng thái available. Chỉ replay số học; không chạy lại encoder thật và không coi các classifier lịch sử là kiểm định cho phương pháp few-shot mới nhất.

**Phân biệt hai luồng:** classifier chính nhận toàn ảnh và toàn tiêu đề đã chuẩn hóa. Occlusion và xóa cụm là kiểm tra ảnh hưởng sau dự đoán, không phải detector tự chọn crop/token rồi dùng crop/token đó làm đầu vào chính. Demo hiện cần span đã được người rà soát cung cấp; không tự trích cụm đa ngôn ngữ/NER. Khi không có span, trả `UNSUPPORTED_SPAN_SEGMENTATION` và chỉ kiểm vùng ảnh. Chưa xác nhận độ ổn định mean/blur/nhiều seed hay calibration của bằng chứng cho mọi ứng viên hiện tại; không tự bật `audit_passed` trong cấu hình thật. Main few-shot2way serving vẫn là hạng mục tích hợp riêng chưa được lượt này hoàn tất.

Code: `src/fakeddit_v3/evidence.py`, `demo.py`, `output.py`; regression `tests/test_evidence_integrity.py`. Audit có seal ở `artifacts/fakeddit_v3/result_audits/evidence_integrity_v1/report.json`; runner `.venv/bin/python tools/audit_evidence_integrity.py` từ chối ghi đè. Không ghi đè trace, prediction hoặc artifact cũ.

Kiểm tra sau sửa: **78/78 unittest đạt**, evidence coverage89%, output71%, tổng82% hai module; Ruff, compile và `git diff --check` đạt. HTTP replay trên localhost bị sandbox chặn mở cổng; lượt yêu cầu nâng quyền đã dừng khi chưa được duyệt, không tính vào78test đạt. Chưa chạy browser screenshot hoặc inference thật của classifier tốt nhất. Graph AST được cập nhật3module, không rebuild toàn dự án.

Tự đánh giá: accuracy4/5 (536replay và test tái hiện trước sửa, chưa có native parity mới); completeness3/5 (đã sửa lỗi engine/hiển thị/replay, còn HTTP/browser và kiểm định native cho classifier hiện tại); clarity4/5 (phân biệt input chính với post-hoc và giới hạn span thủ công); actionability4/5 (test/audit chạy lại được, runner audit từ chối ghi đè); conciseness4/5 (báo cáo dài để giữ bằng chứng, tóm tắt trong phản hồi). Trung bình3,8/5. Ưu tiên kế tiếp là native micro-pilot đúng classifier/runtime, sau đó stability nhiều kiểu mask/seed và kiểm UI; không gắn available hoặc lời giải thích nhân quả chỉ vì test kỹ thuật pass.

## Dev bổ sung đủ3.000 mẫu — cohort v3.4

Cohort v3.3 có2.997 validate: lớp True, False Connection, Misleading Content thiếu mỗi lớp1 do hai ảnh quảng cáo bị loại và một tiêu đề rời chữ cái không còn đạt quy tắc english_words_v2. Từ danh sách ứng viên dự phòng official validate đã có provenance/tokenizer audit, lấy đúng3 whole rows cùng clean_title/label/source ID. Không ghép ảnh khác vào row cũ, không chọn theo dự đoán. Ba ảnh tải HTTP200, decode được và xem trực tiếp; không thấy placeholder/quảng cáo. Người rà soát là Codex, không phải adjudication độc lập nhãn ngữ nghĩa.

| ID | Lớp nguồn | Source row | Từ | Token | Ghi chú rà ảnh |
|---|---|---:|---:|---:|---|
|4s3lpv|True|36895|21|26|Ảnh cô gái và cảnh sát; ảnh nội dung|
|7jjzce|False Connection|44236|19|25|Khung phim “Oh hi Mark”; giữ nhãn nguồn|
|ar9zq1|Misleading Content|26001|5|8|Tranh chính trị lịch sử; giữ nhãn nguồn|

`data/sources/fakeddit_v3/balanced_ctx77_quality_v34_dev3000` là bản riêng, hardlink ảnh cha bất biến để tránh nhân đôi425MB. Dev đủ3.000,500/lớp; train giữ2999 như cohort cha. Chia lại validate roles theo group trên toàn3.000: dev_model250/lớp, cal_fit100/lớp, cal_eval75/lớp, dev_review75/lớp. Replay `partition_validate` sinh lại đúng role map. Fingerprint `16738109ab05b1a556806c1f1a6f77ab83081accf8be70608ef097495f715a6c`; checksum seal đã xác minh. Test đóng.

Config mới `configs/fakeddit_v3/hierarchy_trials_dev3000_v34.json`; config v33 không sửa. Cache cũ và kết quả dev_n2997 không dùng với fingerprint mới. `study_ready=false`: cohort sạch đủ quota nhưng cần tạo cache MetaCLIP2 mới và chạy lại thí nghiệm nếu muốn kết quả cho3.000. Chưa chạy encoder/inference. Pipeline tạo/kiểm tra ở `tools/refill_dev_cohort.py`, `tools/finalize_dev_roles.py`; ảnh tải/receipt và visual review ở `artifacts/fakeddit_v3/acquisition/dev_refill_v34_*`. Audit cohort: `data/sources/fakeddit_v3/balanced_ctx77_quality_v34_dev3000/audit.json`.
