# Tải ảnh Fakeddit ≥5 từ và kiểm tra tiến độ

## Đang dùng: cohort giới hạn 500 mẫu/lớp/split

Ngân sách mới đã chốt: **train/dev/test mỗi split 3.000 mẫu**, tổng 9.000; support few-shot vẫn 64/lớp/seed lấy từ pool train. Chỉ bổ sung ảnh theo danh sách và quota; không tiếp tục tải toàn nguồn.

**Đã hoàn tất:** cohort `balanced500_ctx77_v32` có đủ quota và qua [audit độc lập](../artifacts/fakeddit_v3/balanced500_final_audit/report.json). Ảnh khoảng 658 MB. Support và vai validate được lưu trong cùng thư mục audit; chưa train/encode dataset hoặc đánh giá test.

Code `balanced.py` lập thứ tự mẫu trước network, kiểm full-source text groups, ưu tiên reuse train từ pool URL-verified mới tải, xếp hạng toàn metadata dev/test. Pixel conflict giữa split hoặc khác nhãn cách ly cả hai mẫu và lấy tiếp theo cùng bucket; không dựa vào dự đoán model. Quota thiếu được báo rõ. Labels là sidecar, output từ chối overwrite.

Plan gốc: `artifacts/fakeddit_v3/balanced500_plan/plan.json`. Tokenizer-only audit ở `artifacts/fakeddit_v3/balanced500_context_candidates/audit.json`: 14.400 ứng viên, một train vượt context, không tải weights hoặc chạy backbone. Plan đã kiểm context: `artifacts/fakeddit_v3/balanced500_ctx77_plan/plan.json`; output đang dùng: `data/sources/fakeddit_v3/balanced500_ctx77_v32/`.

```sh
# Lập danh sách mới; không network, output mới
.venv/bin/fakeddit plan-balanced --pool data/sources/fakeddit_v3/min5_download --quota 500 --max-candidates 800 --output artifacts/fakeddit_v3/balanced_plan_NEW
# Tải đúng quota bằng plan đã kiểm context; không chạy nếu output hiện tại đã có
.venv/bin/fakeddit acquire-balanced --plan artifacts/fakeddit_v3/balanced500_ctx77_plan/plan.json --output data/sources/fakeddit_v3/balanced500_ctx77_NEW
.venv/bin/fakeddit download-status --output data/sources/fakeddit_v3/balanced500_ctx77_v32
```

Theo dõi `progress.json`; dừng có kiểm soát bằng file STOP trong output. Không sửa output/manifest đang chạy. Nếu dừng giữa chừng, giữ receipts; tạo plan revision với `revise-balanced --plan ... --previous ... --context-audit ... --output ...`, rồi chạy output mới, không tự bỏ kiểm checksum. Audit context phải khớp fingerprint của plan được revision. Lượt v31 dừng để áp dụng context audit được giữ làm provenance, không coi là cohort ready.

Output hoàn tất có `manifest.json`, `audit.json`, `plan.json`, `receipts.jsonl`, images và sidecar samples/labels từng split. `ready=true` ở đây là đủ quota ảnh/metadata đã kiểm, **không phải đã kiểm hiệu quả phương pháp**; `study_ready=false` cho tới khi khóa mô tả lớp/support/method/protocol. Test chỉ tải/audit, không inference hoặc metric. Cohort cân bằng không mang prior tự nhiên của Fakeddit.

Lệnh audit độc lập đã thực thi (output mới nếu chạy lại):

```sh
.venv/bin/python tools/audit_balanced.py --dataset data/sources/fakeddit_v3/balanced500_ctx77_v32 --context-audit artifacts/fakeddit_v3/balanced500_context_candidates/audit.json --output artifacts/fakeddit_v3/balanced500_final_audit_NEW
```

## Công cụ toàn nguồn đã dừng — ghi chú lịch sử

**Phạm vi mới nhất:** chỉ tải những mẫu cần dùng cho zero-shot trước và few-shot sau. Lượt tải toàn bộ đã dừng bằng file STOP, không tự resume. Các lệnh toàn cohort bên dưới giữ để mô tả công cụ đã có; không phải kế hoạch chạy tiếp. Cần chốt danh sách ID/budget rồi dùng bộ tải có giới hạn. Giữ các ảnh đã tải, không tự xóa.

Người dùng đã cho phép tải ảnh từ URL nguồn cho cả ba split. Tải ảnh test/audit nguồn không cấp quyền đánh giá test. Bộ tải URL không cần archive nén 113,62 GB; URL đã mất vẫn có thể không lấy lại được.

## Cấu hình và chạy

Mẫu portable: `configs/fakeddit_v3/download.example.json`. Config đang dùng: `configs/fakeddit_v3/download_min5.local.json`, ngoài Git. Chỉ nhận đúng ba tên TSV chính thức, `clean_title`, điều kiện ≥5 từ. Chuẩn hóa HTML, Unicode NFC, khoảng trắng trước khi đếm bằng `[A-Za-z]+(?:['’][A-Za-z]+)*`: apostrophe trong từ được giữ, từ có dấu nối tách thành các từ thành phần; số và token chỉ dấu câu không tính. Quy tắc cohort tiếng Anh này không buộc dịch đầu vào đa ngôn ngữ khi inference.

```sh
.venv/bin/fakeddit download-cohort --config configs/fakeddit_v3/download_min5.local.json --output data/sources/fakeddit_v3/min5_download
.venv/bin/fakeddit download-status --output data/sources/fakeddit_v3/min5_download
```

`--stop-after 256` giới hạn số tác vụ mới trong lượt gọi, không đổi quota dataset. Gọi lại cùng lệnh không có giới hạn để tiếp tục. Khóa độc quyền ngăn hai tiến trình ghi cùng output. Đổi config/source/implementation sẽ đổi fingerprint và bị từ chối resume; cần output phiên bản mới và kế hoạch chuyển dữ liệu rõ ràng, không sửa `job.json` để bỏ kiểm tra.

Tạm dừng bằng Ctrl-C hoặc tạo file `data/sources/fakeddit_v3/min5_download/STOP`. Chờ các request đang chạy kết thúc; xóa STOP trước khi resume. Bộ tải tự dừng khi trống dưới reserve 10 GiB. Không tự xóa dataset để nhường chỗ.

## Artifact và trạng thái

| File | Nội dung |
|---|---|
| `job.json` | Config, hash TSV, hash code và fingerprint |
| `downloads.sqlite` | ID, split, nhãn, tiêu đề, số từ, URL, hàng nguồn, trạng thái, số lần thử, receipt |
| `images/{prefix}/{id}.jpg` | Bytes từ đúng URL; đuôi `.jpg` là layout, format thực do Pillow kiểm |
| `progress.json` | Snapshot nguyên tử khoảng 10 giây/lần, phân bố split/lớp và cờ readiness |
| `receipts.jsonl`, `failures.jsonl` | Export khi lượt chạy kết thúc hoặc tạm dừng có kiểm soát |
| `download.lock` | Khóa/PID; file tồn tại không có nghĩa process còn sống |

Kiểm decode ảnh, giới hạn tài nguyên, byte hash và pixel hash sau tải. Resume xác minh lại hash; ảnh bị sửa được giữ đuôi `.unverified`, tải lại đúng URL. Tối đa 16 worker, 4 request/host; lỗi tạm thời retry/backoff tối đa 3 lần. URL 404, placeholder bị gỡ và ảnh không hợp lệ được ghi lỗi. **Không gắn ảnh khác vào ID/tiêu đề/nhãn lỗi.** Lỗi cuối giữ nguyên để kiểm kê; không tự đổi quota.

`completed_with_failures` nghĩa là đã thử hết URL nhưng còn ảnh lỗi. `all_images_available=true` chỉ khi mọi ứng viên có ảnh hợp lệ. `pilot_ready` luôn false ở bước tải: còn cần builder dedup, kiểm context và khóa protocol. Snapshot không chứa inference/metric test.

## Điều kiện chuyển sang pilot

1. Hoàn tất hoặc chốt rõ danh sách URL thành công/thất bại, số loại theo split/lớp và provenance.
2. Dựng cohort phiên bản mới bằng builder, `image_pattern="{prefix}/{id}.jpg"`; quarantine connected components trùng ID/text/pixel giữa split và nhãn xung đột.
3. Kiểm context tokenizer đúng checkpoint; công bố mẫu không encode được và phiên bản cohort nếu cần thay đổi tập hợp.
4. Kiểm đủ 64 support/lớp cho cả 5 seed và đủ group sáu lớp trong bốn vai validate; lưu ID cố định, không giảm quota ngầm.
5. Chuẩn bị cache cho mẫu cần dùng, chạy đối chứng theo config đã khóa; test vẫn đóng. Encode toàn bộ 446.123 ứng viên không phải bước mặc định.

Chưa thực thi bước 2–5 trên pool đầy đủ. Tập kiểm tích hợp 12 train + 12 validate đã chạy riêng, không thay cohort/pilot nghiên cứu. Xem [trạng thái hiện tại](REAL_DATA_STATUS.md).
