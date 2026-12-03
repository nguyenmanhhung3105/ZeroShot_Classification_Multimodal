# Lượt cuối: 3.000 train / 3.000 dev / 3.000 test

Lệnh hiện tại từ root dự án:

```sh
.venv/bin/python tools/run_final_kaggle.py
```

Bundle đã chuẩn bị cục bộ ở `artifacts/fakeddit_v3/final9000_kaggle_v2`, khoảng716MB. Lệnh tự in quota trước, upload dataset riêng tư (bao gồm code/scorer đã khóa), đợi ready, gửi một kernel GPU, theo dõi rồi tải và kiểm checksum. Nếu gián đoạn, chạy lại đúng lệnh để resume; không tự push job mới khi receipt chưa xác định trạng thái. Trường hợp API auth lỗi, đăng nhập bằng `.venv/bin/kaggle auth login` rồi chạy lại.

Phương pháp: zero-shot ContextualZero conservative v2, tham chiếu train lịch sử được đóng băng và đóng gói cùng scorer; few-shot Semantic–Covariance, binary C1 balanced, six C10 unbalanced. Cả hai task độc lập. Few-shot64mẫu/lớp nguồn=384support/seed,5seed11/23/37/53/71; đây không phải lượt1.200support. Binary dùng cùng384support nguồn, không phải128support của runner hai-task cũ. Không tìm grid mới hoặc đổi cấu hình theo dev/test.

Support giữ nguyên ID từ plan train-selected đã kiểm. Calibration fit/eval/review đều dùng train riêng, không giao union support5seed hoặc nhau; role chia từ dev trong manifest kế thừa không được final executor dùng. Toàn bộ dev3.000 được đánh giá; test3.000 chỉ mở để dự đoán sau khi ghi `test_lock.json` chứa hash head, calibration, zero state và cấu hình. Việc kiểm input/hash của test trước đó là QA dữ liệu. Tất cả lựa chọn được ghi là đã tiếp xúc dev lịch sử; không gọi kết quả là zero-shot thuần không có chọn phương pháp bằng nhãn.

Output: `results/final_evaluation/metaclip2_worldwide/train3000_dev3000_test3000/<timestamp>/.../final9000/`, có summary/runs, logits, ID/nhãn riêng, head, calibration, risk–coverage, test_lock, feature fingerprint inputs và seal. Std zero-shot là seed chia batch; std few-shot là support seed. Không chọn seed tốt nhất. Test không được dùng chỉnh temperature hoặc threshold. Bulk explanation được đánh dấu not_computed/FINAL_BULK_EXPLANATION_NOT_RUN; lượt này không tạo bằng chứng giả. Runtime/weights/input chỉ ở/tmp trên Kaggle, không trả về.

Đã kiểm local: parity serialize/restore cả2zero scorers trên feature tổng hợp; đầy đủ9.000ID/3split và support/role disjoint;23test model/scorer/launcher cũ +3test guard launcher cuối; Ruff/compile. Chưa chạy GPU Kaggle và chưa upload ở bước setup này. Không dùng launcher mặc định `tools/run_kaggle.py` cho lượt cuối vì vẫn thuộc job dev cũ.

---

# Chạy dev zero-shot và thu kết quả

## Lượt so sánh toàn bộ v3 — 30/11/2026

Đây là cấu hình hiện hành cho yêu cầu chạy tất cả phương pháp. Các phần v1/v2 bên dưới là lịch sử, không dùng để khởi chạy lượt mới.

- Bundle local: `artifacts/fakeddit_v3/full_comparison_v3/kaggle/`.
- Config: `configs/fakeddit_v3/zeroshot_v3_all.json`; cohort v3.3, dev_model 1.497 mẫu; test đóng.
- Zero-shot: 20 phương án, 28 lượt metric gồm control seed. Đã chạy bằng cache thật, replay metric và lưu `results/zero_shot/<method>/dev_n1497/20261130_full_comparison_v3/`.
- Few-shot: bảy head, 64 support/lớp/seed, năm seed, sáu cấu hình tối ưu, 200 epoch: tổng 210 fit. Chưa chạy trên cohort thật ở thời điểm chuẩn bị này.
- Code dataset mới cần upload: `nguyenhung3105/fakeddit-v3-code-c20ea4a40c6f`. Data train/dev v3.3 dùng lại dataset riêng tư đã có; không upload lại ảnh hoặc đưa test vào job.

Sau khi code dataset mới đã upload và ready, lệnh sau in quota, kiểm input, gửi đúng một job `both`, theo dõi và thu output:

```sh
.venv/bin/python tools/run_kaggle.py
```

Launcher mặc định đã chuyển sang `full_comparison_v3/kaggle/kernel_both`. Không chạy cùng lúc lệnh này và một launcher khác cho cùng bundle. Receipt là nguồn xác nhận job thực sự được gửi; chuẩn bị bundle không đồng nghĩa upload/chạy thành công.

Sau khi thu output, kiểm lại metric và support bằng:

```sh
.venv/bin/python tools/review_study.py --source artifacts/fakeddit_v3/studies/<run_id>/few_evaluation --output artifacts/fakeddit_v3/result_audits/<run_id>_few
```

Runner lưu mọi candidate cùng log tiến trình; chọn hyperparameter bằng dev, không chọn seed tốt nhất. Kết quả vẫn là exploratory dev vì cohort đã được xem nhiều lần; chưa phải xác nhận độc lập.

**Cohort chất lượng v3.3:** bộ chuẩn bị local mới ở `artifacts/fakeddit_v3/quality_v33_study/kaggle/`, 1.497 dev_model; đã upload riêng tư; chưa xác minh ready/chạy. Xem [hướng dẫn v3.3](COHORT_QUALITY.md#lượt-đối-chứng-sau-sửa). Các lệnh mặc định và bundle v2 bên dưới vẫn thuộc cohort cũ.

**Trạng thái mới nhất 30/11/2026:** v1 đã chạy và được chẩn đoán; [báo cáo v2](ZEROSHOT_DIAGNOSIS.md) là nguồn kết quả hiện tại. Bundle v2 đã chuẩn bị local tại `artifacts/fakeddit_v3/zeroshot_setup_v2/kaggle/`, **chưa upload**. Launcher mặc định trỏ v2; chưa dùng lệnh launch trước khi upload đúng code dataset v2. ID code dataset đọc từ `preparation.json`. Các ID/lệnh v1 bên dưới chỉ phục vụ lịch sử và replay. Chưa có lịch 7:30.

Cập nhật 30/11/2026. Dataset train/dev và code v1 đã upload riêng tư, đều báo `ready`, version 1. Chưa gửi kernel hoặc chạy job GPU. Test không nằm trong input job.

- Data: `nguyenhung3105/fakeddit-v32-train-dev-min5-balanced500`.
- Code: `nguyenhung3105/fakeddit-v3-code-9c04145731a4`.
- Config: `configs/fakeddit_v3/zeroshot.json`; bank: `zeroshot_bank.json` cùng thư mục.
- Bank v1 có ba cặp mô tả/lớp, viết theo định nghĩa nguồn, chưa được người rà soát độc lập. Đây là ứng viên để đánh giá dev, không phải phương pháp đã chứng minh hiệu quả hay bản tái lập nguyên bản DCLIP/CAFE/RISE.

## Đã kiểm

Zero-shot có 11 biến thể: tên lớp, mô tả chỉ ảnh, chỉ tiêu đề, fusion hai nhánh, ba nhánh cố định/thích nghi, ba ablation block quan hệ, xáo cặp mô tả và prompt ngẫu nhiên. Nhánh quan hệ và routing entropy là giả thuyết của dự án. Không có learned gate hoặc StatA ở zero-shot. Không fit tham số bằng nhãn query.

Kiểm thật dùng 12 feature dev đã mã hóa từ MetaCLIP2 thật, đóng băng; encode mô tả bằng đúng tokenizer/checkpoint. Mọi biến thể trả score `[12,6]` finite và trọng số có tổng 1. Lưu tại `results/smoke/zeroshot_v1_20261129/`. Không tính metric từ smoke để chọn phương pháp. Kiểm GPU/Linux/Kaggle thực tế và chất lượng dự đoán dev vẫn chờ job do người dùng khởi chạy.

## Chạy zero-shot trước

Tại root dự án, chạy trong terminal:

```sh
.venv/bin/python tools/run_kaggle.py
```

Đây là lệnh **khởi chạy job**, tự in quota trước, kiểm input ready/chống gửi trùng, gửi kernel, theo dõi mỗi 20 giây, tải output và kiểm checksum/bố trí kết quả khi thành công. Không cần chạy các lệnh status/output/collect riêng bên dưới trong luồng bình thường; chúng chỉ là thao tác thủ công khi cần. Theo dõi là trạng thái queued/running/complete do Kaggle trả, không phải phần trăm hay epoch trực tiếp. Quota lỗi thì không gửi job; push không được tự retry. Lặp lại lệnh thường tự theo dõi receipt gần nhất, không push lại kể cả khi lần trước bị lỗi đọc URL. Khi thực sự muốn thí nghiệm mới, dùng `--new-run` (vẫn kiểm job đang hoạt động). Receipt/log ở `artifacts/fakeddit_v3/kaggle_launches/<timestamp>/` ghi đúng kernel version để theo dõi và tải lại.

Nếu bị ngắt theo dõi, dùng một lệnh resume với `launch.json` đã in trên màn hình: `.venv/bin/python tools/run_kaggle.py --resume /path/to/launch.json`. Lệnh này không gửi lại job. Kernel riêng tư, Internet bật, yêu cầu CUDA; không tự fallback CPU. Job tải checkpoint khoảng 7,44 GB từ URL chính thức và tokenizer ở revision khóa, kiểm SHA256 rồi tạo runtime lock tại môi trường đích. Không gộp weights hoặc bản sao dataset vào output trả về.

Job encode 3.000 dev một lần, batch 1; chỉ tính metric trên **1.500 dev_model**, giữ riêng cal_fit/cal_eval/dev_review. Các đối chứng dùng cùng query và feature. Biến thể cố định chỉ chạy một lần, không tạo std giả; hai đối chứng ngẫu nhiên dùng đủ năm seed. Điểm chưa calibration, không coi trọng số routing là xác suất nhánh đúng.

Theo dõi:

```sh
.venv/bin/kaggle kernels status nguyenhung3105/fakeddit-v3-zero-shot-dev
```

Chỉ khi trạng thái hoàn tất thành công mới thu kết quả. Lỗi tải asset, thiếu CUDA, sai hash hoặc dependency dừng job; không tự đổi checkpoint, tokenizer, batch hay mẫu.

## Tải và bố trí kết quả

Dùng thư mục tải mới cho mỗi phiên bản job. Ví dụ cho lần chạy đầu:

```sh
.venv/bin/kaggle kernels output nguyenhung3105/fakeddit-v3-zero-shot-dev -p artifacts/fakeddit_v3/kaggle_returns/zero_shot_v1_run01
.venv/bin/python tools/collect_kaggle.py --input artifacts/fakeddit_v3/kaggle_returns/zero_shot_v1_run01
```

Collector offline kiểm checksum và mọi xung đột đường dẫn trước khi chuyển các run; từ chối ghi đè hoặc gói sai hash. Cache/hồ sơ chung chuyển vào `artifacts/fakeddit_v3/studies/<run_id>/`; kết quả vào:

```text
results/zero_shot/<method>/dev_n1500/<run_id>/
├── summary.tsv
├── summary.json
├── config.json
├── identity.json
├── bank.json
├── ids.json
├── labels.json
├── fixed/ hoặc seed_<seed>/
│   ├── scores.npz
│   ├── metrics.json
│   └── predictions.tsv
└── checksums.json
```

`summary.json` giữ Accuracy, Balanced Accuracy, recall, confusion matrix, thời gian scoring và kết quả từng control seed. `artifacts/.../zero_evaluation/summary.tsv` là bảng so sánh chung; `run.log` và `status.json` ghi tiến trình/lỗi của lượt chạy. Không tự chọn phương pháp thắng hoặc mở test.

## Few-shot sau zero-shot

Đã chuẩn bị `kernel_both` để chạy zero-shot rồi few-shot trên cùng query/feature trong một job. Chỉ dùng sau khi đã rà soát phương án zero-shot và chủ động muốn chạy cả hai:

```sh
.venv/bin/python tools/run_kaggle.py --kernel-folder artifacts/fakeddit_v3/zeroshot_setup_v1/kaggle_slugfix/kernel_both
```

Few-shot: 64 support/lớp, 384/seed; năm seed; 200 epoch; grid sáu cấu hình/phương án, bảy phương án, tổng 210 fit head. Output ở `results/few_shot/<method>/dev_n1500_shot64/<run_id>/`, có support/config và năm thư mục seed. Không chọn seed đẹp nhất. Job này chạy lại zero-shot trong cùng lượt để giữ đối chiếu; không tự mở test/calibration hoặc triển khai demo đã chọn phương pháp.

## Lệnh prepare-only offline

```sh
.venv/bin/fakeddit study --zero-config configs/fakeddit_v3/zeroshot.json --few-config configs/fakeddit_v3/pilot.json --prepare-only --output /path/to/new/plan
```

Không đọc dataset, nạp weights hoặc gửi job. Code chuẩn bị ở `tools/prepare_kaggle.py`; entry point trên Kaggle ở `tools/kaggle_kernel.py`. Gói đã upload được đóng băng theo hash wheel; thay code/bank/config cần chuẩn bị artifact phiên bản mới trước lượt chạy sau.

## Sửa slug của lượt gửi đầu

Kaggle tạo URL thực `nguyenhung3105/fakeddit-v3-zero-shot-dev/1` từ title. Launcher nay lấy URL/version từ phản hồi push và kiểm owner; bộ metadata sửa nằm ở `kaggle_slugfix/`, giữ bộ chuẩn bị cũ để truy vết. Receipt `artifacts/fakeddit_v3/kaggle_launches/20261129T192420_835042Z/launch.json` đã sửa theo URL thật, xác minh read-only QUEUED, không gửi lại job. Theo dõi tiếp bằng `tools/run_kaggle.py --resume` với receipt đó.

Launcher nhận cả URL `/code/owner/slug` và `/owner/slug` từ phản hồi push, khóa đúng version. Receipt version 2 tại `artifacts/fakeddit_v3/kaggle_launches/20261129T193017_556066Z/launch.json` đã khôi phục, xác minh RUNNING; không tạo version mới.

### Khôi phục lỗi403 sau upload dataset cuối

Nếu create trả upload thành công nhưng GetDatasetStatus403, chạy lại `.venv/bin/python tools/run_final_kaggle.py` sau cập nhật launcher.403 không được coi là dataset vắng để create/upload lại. Launcher thử files API và yêu cầu thấy chính xác `final9000_payload.zip` trước khi tiếp tục; nếu cả files API bị từ chối hoặc thiếu payload thì dừng, không gửi job. Chỉ tự create khi API trả404. Sáu test launcher đạt, gồm403+file xác nhận,403+thiếu payload,403cả hai API, processing, quota/auth và receipt guards. Kiểm tra online trong lượt sửa chưa hoàn tất vì yêu cầu quyền mạng còn chờ duyệt; không tuyên bố đã xác minh dataset từ API thật.
