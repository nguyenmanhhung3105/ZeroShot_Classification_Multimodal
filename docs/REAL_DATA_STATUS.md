# Trạng thái dữ liệu và model thật

**Mới nhất 30/11:** data train/dev và code zero-shot v1 đã upload riêng tư, Kaggle ready. Đã thử thật zero-shot trên 12 feature dev; chưa chạy GPU/job đầy đủ hoặc test. [Hướng dẫn chạy/thu kết quả](KAGGLE_RUN.md) là trạng thái ưu tiên so với các mốc lịch sử phía dưới.

Mốc kiểm tra trước upload: [KAGGLE_PREFLIGHT.md](KAGGLE_PREFLIGHT.md). Đã audit lại 9.000 mẫu, đạt 47/47 test và chuẩn bị ZIP train/dev 6.000 mẫu (~432,77 MB), kiểm chuyển đường dẫn bằng wheel. Chưa upload, kiểm GPU Kaggle hoặc hoàn thiện runner zero-shot chính.

## Mới nhất: đã hoàn tất cohort 9.000 mẫu

Dataset `fakeddit_balanced500_ctx77_v3.2` ở `data/sources/fakeddit_v3/balanced500_ctx77_v32/`: **3.000 train + 3.000 dev + 3.000 test, mỗi lớp đúng 500 mẫu**. Bộ tải đã kết thúc theo quota, không tải tiếp toàn nguồn. Ảnh cohort chiếm **657.720.156 bytes**, khoảng 658 MB; pool tải trước được giữ riêng, không cộng vào số mẫu cohort.

[Kiểm tra độc lập](../artifacts/fakeddit_v3/balanced500_final_audit/report.json) đã đạt: decode/hash toàn bộ 9.000 ảnh, kiểm 9.000 ID/pixel/title duy nhất trong tập chọn, sidecar/schema, clean_title ≥5 từ, đối chiếu từng ID/nhãn/hàng/tiêu đề với TSV chính thức và checksum nguồn. Tokenizer-only audit 14.400 ứng viên loại rõ một train 87 token >77; mọi mẫu giữ lại nằm trong context. Không gọi backbone hoặc chạy dự đoán test khi audit.

Train ưu tiên tái sử dụng ảnh URL-verified đã tải; dev/test xếp hạng metadata trước tải. Mẫu lỗi/trùng được thay cả sample kế tiếp cùng split/lớp, có log/fingerprint và quota guard. Cohort cân bằng có điều kiện availability, không nhận đại diện prior tự nhiên hoặc xác minh sự thật cho từng nhãn distant supervision. Pixel audit chỉ áp dụng ảnh được thử/giữ, không toàn bộ nguồn chưa tải.

Đã lưu `support.json` (384 mẫu/seed, 64/lớp, 5 seed) và `validate_roles.json` trong thư mục audit. Đây là chuẩn bị metadata, chưa học head/gate. Zero-shot là trọng tâm; cơ chế mới trên [một hình PNG](assets/zero_to_fewshot.png) là thiết kế chuyển thể cần kiểm nghiệm, runner/prompt bank chưa triển khai hoàn chỉnh. Bộ hình cũ đã xóa. Chưa train/encode dataset mới, chưa có metric khoa học hoặc job Kaggle.

Regression **43/43 đạt**, coverage khoảng **87%**; lint/format, compile, wheel/sdist và diff whitespace đạt. Phân tích bài báo/giới hạn nằm ở [đặc tả, mục 13](FAKEDDIT_V3_SPEC.md#13-đối-chiếu-bài-báo-và-thiết-kế-zero-shot-đề-xuất).

Các mục sau là mốc lịch sử trước cohort 9.000; trạng thái mới ở trên được ưu tiên.

## Mốc trước: dừng tải toàn bộ, triển khai zero-shot trước

Người dùng làm rõ solution zero-shot riêng là trọng tâm, few-shot bổ sung để đo cải thiện; chỉ tải số mẫu cần dùng. Đã dừng có kiểm soát lượt tải toàn bộ: **17.945 ảnh hợp lệ, 1.332 lỗi, 426.846 chưa tải, không còn request đang chạy**; trạng thái `paused_by_stop_file`, khóa tiến trình đã được nhả. Giữ STOP để ngăn tự tiếp tục. Các mục nói “đang tải toàn bộ” phía dưới là mốc lịch sử trước chỉ đạo này.

Pool ảnh hiện có phần lớn thuộc train, không thể lấy số tổng này để kết luận đã đủ query/dev/test. Cần chọn mẫu theo split/lớp cho zero-shot và few-shot rồi chỉ bổ sung phần thiếu. Code head/gate được học hiện có phục vụ few-shot; runner zero-shot v3 còn phải triển khai. Chưa có metric phương pháp thật hoặc job Kaggle.

## Cập nhật mới nhất: đang tải toàn bộ ứng viên ≥5 từ

Theo yêu cầu tiếp theo, đã mở bộ tải URL cho cả ba split chính thức: **446.123 ứng viên** gồm 368.783 train, 38.607 validate và 38.733 test public. Đây là số trước kiểm ảnh/dedup; không phải số ảnh tải xong. Bộ tải đang chạy có resume, kiểm decode/hash, retry lỗi tạm thời và lưu lỗi theo ID. Không thay ảnh khác dưới ID cũ. Dung lượng trống tối thiểu giữ lại 10 GiB; không tự giảm quota.

Trạng thái tức thời: `data/sources/fakeddit_v3/min5_download/progress.json`; [hướng dẫn theo dõi/dừng/resume và điều kiện pilot](DATA_ACQUISITION.md). Tải/audit ảnh test đã được cho phép, **chưa dự đoán hoặc tính metric test**. Chưa dựng cohort nghiên cứu từ pool tải đầy đủ, chưa khóa support 64/lớp cho 5 seed, chưa có so sánh phương pháp thật.

Regression mới sau bổ sung bộ tải: **38/38 test đạt**, gồm resume, hash ảnh hỏng, disk reserve, retry/404 không thay mẫu, sharded image layout và HTTP loopback. Coverage tổng khoảng **88%**; lint/format đạt. Kiểm tích hợp thật bên dưới vẫn là lượt nhỏ đã hoàn tất, không được đổi tên thành pilot.

[Biên bản readiness mới nhất](../artifacts/fakeddit_v3/readiness_20261129T211405/report.json) ghi snapshot 7.100 ảnh hợp lệ, 526 lỗi, khóa tiến trình đang hoạt động, kiểm checksum lượt tích hợp và phần chưa chạy. Số này là mốc chụp, không thay `progress.json` đang cập nhật. Wheel/sdist đã build thành công; chuẩn bị pilot offline đã kiểm checksum. Chưa chạy builder pool đầy đủ. Config sharded đã chuẩn bị tại `configs/fakeddit_v3/dataset_min5.local.json`.

[Hình tổng quan mới](assets/zero_to_fewshot.png) thay bộ sơ đồ cũ đã xóa. Hình là thiết kế đề xuất zero-shot chính và few-shot bổ sung; chưa có số liệu hiệu quả phương pháp.

## Kiểm tích hợp nhỏ đã hoàn tất trước lượt tải đầy đủ

Theo yêu cầu bổ sung dữ liệu để chạy thử, đã chọn cách tải từ `image_url` nguồn, không tải archive 113,62 GB. Danh sách cố định trước khi tải gồm 192 ứng viên train/validate, 16 mẫu/lớp/split; không thêm ứng viên thay thế khi có lỗi. Đã loại tiêu đề normalized/casefold trùng giữa split từ toàn bộ metadata nguồn trước khi lập danh sách; không lọc cosine hoặc cảm xúc.

- **182 ảnh tải thành công**, 9 URL trả 404 và 1 URL là ảnh placeholder đã bị nhà cung cấp gỡ. Mọi lỗi được lưu trong `data/sources/fakeddit_v3/url_trial/downloads.json`.
- Có 14–16 ảnh hợp lệ/lớp/split trong pool; không phát hiện trùng pixel/title giữa các split ở pool này. Chọn cố định **12 train + 12 validate, mỗi lớp 2 mẫu mỗi split** để kiểm tích hợp.
- Tất cả 24 tiêu đề nằm trong context thật của tokenizer; không cắt ngầm. Không tải ảnh hoặc chạy dự đoán test.
- Đã chạy MetaCLIP2 thật, batch 1, giữ frozen; encode/cache 24 mẫu, fit **bảy head chỉ bằng train, 2 epoch, seed 11**, và dự đoán validate. Tất cả logits finite, shape `[12,6]`, gate có tổng trọng số 1.
- Tại mốc kiểm tích hợp này, **32/32 regression test đạt**, coverage khoảng **88,62%**; mốc mới nhất ở trên đã bổ sung kiểm bộ tải toàn cohort. Test acquisition/trial có RED trước triển khai, sau đó GREEN; không commit vì chưa được yêu cầu.

Manifest tập thử: `data/sources/fakeddit_v3/trial_dataset/trial_manifest.json`; kết quả và weights/logits/cache ở `artifacts/fakeddit_v3/real_trial/`; báo cáo kiểm tra ở `artifacts/fakeddit_v3/image_trial/verification.json`. Checksum đã được kiểm lại sau chạy.

**Đủ chạy thử nhỏ, chưa đủ pilot/cohort khoa học đầy đủ.** Tập thử có purpose `integration_only_not_scientific_cohort`, `pilot_ready=false`; quota 2/lớp ở đây không thay quota 64/lớp của spec. Không tính hoặc tuyên bố Macro-F1/Accuracy từ lượt kiểm tra này, không chọn phương pháp hay seed đẹp nhất, chưa calibration thật.

Đã dọn dữ liệu/cache/môi trường cũ không được v3 tham chiếu; dự án còn khoảng **20,85 GB** theo cách đếm hard link một lần, giảm khoảng **35,9 GB** so với trước dọn. Dung lượng trống đo ngay sau dọn tăng từ 71,7 lên 107,3 GB; số trống có thể dao động khi hệ điều hành dùng swap/cache trong lúc nạp model. Giữ backup mới nhất và lịch sử source/report/results-final.

Các mục bên dưới là kiểm kê trước khi bổ sung tập thử; những ghi chú “chưa có ảnh train” hoặc “chờ chọn cách tải” đã được thay bằng trạng thái mới ở trên. Nguồn, checkpoint và giới hạn không đánh giá test vẫn giữ nguyên.

Cập nhật sau khi người dùng cho phép tải nguồn/model, đọc nguồn Fakeddit để audit và chạy kiểm tra tích hợp nhỏ. Chưa cho phép train/inference lớn hoặc đánh giá test. Báo cáo này thay trạng thái “chưa tải weights” ở các biên bản triển khai trước.

## Đã tải và xác minh

Ba TSV mới từ thư mục `multimodal_only_samples` trong [nguồn Fakeddit chính thức](https://github.com/entitize/Fakeddit), lưu tại `data/sources/fakeddit_v3/annotations/`; giữ nguyên các bản cũ.

| Split nguồn | Số dòng | Tiêu đề ≥5 từ, trước kiểm ảnh/dedup |
|---|---:|---:|
| Train | 564.000 | 368.783 |
| Validate | 59.342 | 38.607 |
| Test public | 59.319 | 38.733 |

Đây là số kiểm kê annotation, không phải số mẫu cohort cuối hoặc kết quả model. Test public chỉ được đọc để audit nguồn/dedup theo quyền mới; không chạy dự đoán hoặc tính metric test.

- Checkpoint MetaCLIP2 Worldwide H/14 QuickGELU 224: **7.435.369.778 bytes**, tải từ URL Meta chính thức. SHA256 `9d28636c949d20d9c2e4cb4fd3824082e12d383851b6bfcd65eb33e165c63e37`. Đã đối chiếu đủ bytes và S3 multipart ETag `68597a98ae9a86eb38580a3bf7e30497-887`.
- Tokenizer `facebook/xlm-v-base`, revision `68c75dd7733d2640b3a98114e3e94196dc543fe1`; chỉ tải tokenizer/config, không tải model XLM-V riêng.
- Đã cài extra encoder vào `.venv`, tạo runtime lock ghi checksum, config, preprocessing, context, dtype và dependency versions.

Các asset/receipt nằm trong `artifacts/fakeddit_v3/assets/`, được gitignore. `official_annotations.json`, `checkpoint_source.json`, `runtime-lock.json` ghi đường dẫn và provenance cụ thể. Các lượt tải trực tiếp trùng hoặc dở đã được dọn sau khi có bản tải đầy đủ, lưu receipt trong `acquisition_status.json`.

## Phát hiện khi audit

- Không có nhóm ID trùng trong/giữa ba TSV mới.
- Có **6.068 nhóm tiêu đề normalized/casefold ≥5 từ bị trùng**, gồm **2.152 nhóm xuất hiện giữa nhiều split**. Đây là trùng metadata sơ bộ; builder còn phải kết hợp pixel hash ảnh để xác định connected components đầy đủ.
- Bản validate cũ khác bản vừa tải: 14 ID có ở nguồn mới nhưng không có ở bản cũ, 14 ID cũ không còn trong nguồn mới, và 1 `clean_title` thay đổi ở ID chung. Không dùng bản cũ thay nguồn mới để dựng cohort.
- Thư mục ảnh local cũ có 1.036 ảnh decode được, một nhóm pixel trùng; tất cả ID khớp validate, không có ảnh train/test khớp nguồn. Có 958 ảnh local đi cùng tiêu đề đạt ≥5 từ. Đây chưa phải xác minh ảnh với toàn bộ archive chính thức.

Chi tiết: `artifacts/fakeddit_v3/assets/source_audit.json` và index SQLite audit. Không sửa dữ liệu cũ, không dựng cohort từ số ảnh thiếu rồi gọi là hoàn tất.

## Kiểm tra tích hợp model thật đã đạt

Đã nạp checkpoint/tokenizer thật và kiểm trên CPU, batch 1, với đúng ba ảnh local được ghi ID trước khi chạy. Các ID và tiêu đề cũng được đối chiếu lại với validate chính thức mới tải. Provenance ảnh vẫn ghi rõ chưa xác minh với archive đầy đủ.

- Feature ảnh và tiêu đề có shape `[3, 1024]`, finite và unit norm.
- Backbone eval mode, toàn bộ parameters đóng băng.
- Mã hóa trực tiếp hai chuỗi tiếng Việt/Anh, shape `[2, 1024]`; không đo chất lượng chuyển giao ngôn ngữ.
- Văn bản vượt context bị từ chối đúng lỗi `TEXT_CONTEXT_EXCEEDED`.
- Cache đọc lại khớp bitwise.
- Cả bảy head chạy được, trả sáu logits finite; alpha tổng 1 và tổng đóng góp nhánh khớp logits.

**Head dùng trọng số khởi tạo, không được huấn luyện, không tính Accuracy/F1 hoặc tuyên bố phân loại tốt.** Tổng thời gian tích hợp khoảng 103 giây gồm nạp model và các kiểm tra, không phải benchmark inference chuẩn.

Bằng chứng: `artifacts/fakeddit_v3/real_integration/report.json`, cache có checksum, và `assets/integration_provenance_check.json`. Regression sau cài dependency được ghi riêng tại `assets/post_assets_regression.json`; phép thử HTTP cần sandbox approval và không tự tính là đã chạy lại nếu không có kết quả.

## Bối cảnh lựa chọn cách tải trước đây

Gói ảnh chính thức `public_images.tar.bz2` có Content-Length **113.623.359.224 bytes**, khoảng 113,62 GB trước giải nén. Ổ hiện tại không đủ để giữ file nén và bản giải nén. Chưa tải archive này, chưa dựng cohort mới, chưa lấy support 64/lớp hoặc chạy dev/calibration thật.

Các phương án đã xem xét trước khi người dùng chọn tải URL. Hiện đã chọn và đang thực hiện phương án 2; không còn chờ lựa chọn này:

1. Cấp đường dẫn ổ/thư mục khác có khoảng ≥250 GB trống để tải archive chính thức và giải nén; cần kiểm lại dung lượng thực khi thực thi.
2. Cho phép chuyển sang tải theo `image_url` gốc trong TSV; ghi provenance/checksum/lỗi và báo cáo rõ ảnh mất/không tải được. Không gọi cách này là đã có toàn bộ archive, không thay mẫu lỗi hoặc giảm quota ngầm.

`assets/cohort_build_pending.json` có `ready_to_execute=false` và `image_root=null`; đó là kế hoạch cohort nghiên cứu chưa sẵn sàng, không phải tập thử nhỏ đã chuẩn bị. Không có test executor, metric khoa học thật, job, commit hoặc push trong bước này.

## Biên bản kiểm tra trước lượt tải toàn cohort

Sau cài dependency encoder, 25 test không cần HTTP loopback chạy lại đều đạt; một test HTTP không được chạy lại trong lượt này vì cần quyền sandbox riêng, không tính vào 25 test. Ruff và diff whitespace đạt. Hash ba annotation mới, checksum artifact tích hợp thật và liên kết tài liệu đã được đối chiếu lại.

Tự đánh giá theo agent-self-evaluation: chính xác 4/5 (checksum/ETag và encoder thật đã kiểm; provenance ảnh chưa xác minh với archive); đầy đủ 3/5 (annotation/model/integration xong, ảnh đầy đủ/cohort còn bị chặn bởi dung lượng); rõ ràng 4/5 (tách kiểm kê, kiểm đường chạy và kết quả khoa học; cần đọc cùng biên bản cũ để thấy tiến triển); khả năng hành động 4/5 (có receipts/runtime lock, bước ảnh cần người dùng chọn nơi lưu/cách tải); súc tích 4/5 (trạng thái tập trung một tài liệu, artifact chi tiết local). Trung bình 3,8/5. Cải thiện ưu tiên là giải quyết nơi lưu hoặc chiến lược ảnh rồi mới audit ảnh/dedup và dựng cohort. Không khắc phục giới hạn đầy đủ bằng cách báo một cohort thiếu ảnh là ready; người dùng có thể đánh giá mức đầy đủ thấp hơn cho tới khi phần ảnh hoàn tất.
