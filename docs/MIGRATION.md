# Chuyển sang cấu trúc v3

**Dọn tài nguyên không còn dùng theo yêu cầu mới:** đã xóa cache `archive/legacy_v2_20261129/results/_system/`, raw MMIMDb/CrisisMMD, toàn bộ `data/processed/` cũ, môi trường `venv/` không còn được `.venv` tham chiếu, build distribution/cache tạm và hai TSV raw cũ trùng checksum với nguồn chính thức mới. Giữ source/report/results-final lịch sử, backup mới nhất, dữ liệu/ảnh Fakeddit, model/tokenizer và `.venv`. Receipt từng đường dẫn ở `artifacts/fakeddit_v3/maintenance/`; các mô tả giữ nguyên những tài nguyên đã xóa bên dưới chỉ phản ánh lịch sử, không phải danh mục hiện tại.

**Cập nhật sau lần dọn:** người dùng đã yêu cầu triển khai cả tám bước. Package mới ở `src/fakeddit_v3/`, config/test/schema/demo đã có; xem [bàn giao triển khai](IMPLEMENTATION.md). Nội dung dưới đây là lịch sử thời điểm dọn, không phải trạng thái code hiện tại.

**Dọn backup theo yêu cầu tiếp theo:** chỉ giữ `backups/before_fakeddit_v3_20261129T160154/`, đã đối chiếu SHA256 archive và manifest trước khi xóa các bản cũ. Đã xóa 66 thư mục backup cũ (gồm `legacy_backup_20261129/`) và file `.DS_Store`, giảm khoảng 416 MiB. Các đường dẫn backup cũ trong lịch sử bên dưới không còn dùng để khôi phục; `archive/` và bản snapshot mới nhất vẫn được giữ. Receipt chi tiết ở `artifacts/fakeddit_v3/maintenance/`.

Cập nhật 29/11/2026 sau yêu cầu dọn trực tiếp, chỉ giữ file cần dùng và bố trí gọn. Yêu cầu này cho phép thực hiện phần dọn đã hoãn ở bước đặc tả; chưa bao gồm triển khai hoặc chạy pipeline mới.

## Phần đã thực hiện

Đã chuyển cả bộ dự án cũ sang `archive/legacy_v2_20261129/` bằng rename trên cùng filesystem. Không xóa nội dung, không khôi phục file người dùng đã xóa từ trước. Archive chứa code, scripts, tests, configs, docs cũ, results, report, outputs, notebooks, docker/compose, bundles, third_party, graph cũ, bản build và các bản PDF/ZIP bàn giao ở root. Việc chuyển nguyên thư mục không đọc nội dung cache, weights, dữ liệu đóng gói hoặc private state nằm bên trong chúng.

Giữ bộ cũ như một đơn vị để bảo toàn caller/dependency; không giữ các runner benchmark, StatA, cascade, pipeline min5, demo cũ hoặc lock cũ trong code đang phát triển. Chưa sao chép helper cũ sang v3 vì chưa có caller mới và chưa kiểm đủ yêu cầu runtime.

Thư mục `backup/` cũ đã gom về `backups/legacy_backup_20261129/`; các snapshot khác trong `backups/` và các archive lịch sử trước đó giữ nguyên. Data, venv, AGENTS.md và Git history không thay đổi. Thay đổi có sẵn ở README, DEMO_HANDOFF, report/main.tex và các file mới đã được giữ tại đường dẫn tương ứng trong archive. README root hiện mô tả đúng trạng thái v3; không còn lệnh chạy nhầm pipeline cũ.

Phần tài liệu hoạt động chỉ giữ ba file: đặc tả, điều hướng và tài liệu này. Bản thảo/biên bản đánh giá bước 1 đã lưu cùng docs cũ. Không tạo package, folder rỗng, requirements, config, CLI hoặc demo chưa sử dụng.

## Bản lưu và kiểm tra

| Bản lưu | Mục đích |
|---|---|
| `backups/before_fakeddit_v3_20261129T160154/` | Snapshot trước đặc tả: 955 file, archive 3.633.675.861 bytes, SHA256 từng file và toàn archive |
| `archive/legacy_v2_20261129/manifest.json` | Journal 29 lần di chuyển, đường dẫn gốc/đích, hash 303 file và 2 file đã bị xóa sẵn |
| `archive/legacy_v2_20261129/git-status-before.txt` | Trạng thái Git ngay trước dọn |
| `archive/legacy_v2_20261129/git-diff-before.patch` | Binary diff trước dọn, không tự apply lên repo hiện tại |

Backup 955 file đã được xác minh từng member SHA256 ở bước trước. Lần dọn này đối chiếu SHA256/size 303 file tracked/public và tài liệu mới trước/sau rename; tất cả khớp. Hai ảnh đã xóa sẵn tiếp tục vắng mặt. Kết quả/cache lớn được chuyển nguyên thư mục, không tính lại checksum toàn bộ hay phân tích dữ liệu; snapshot kết quả ngoài `_system` đã có ở bản backup trước. Không nhận đây là backup toàn máy hoặc bảo đảm replay code cũ khi thiếu môi trường/dữ liệu.

Các bản lưu đều local và được gitignore. Thay đổi Git sẽ thể hiện nhiều file cũ bị xóa khỏi vùng tracked; nội dung tương ứng vẫn tồn tại trong archive local. Một checkout mới từ Git chỉ có phần v3 sau khi người dùng chủ động commit, không tự mang theo archive/backup.

## Khôi phục

Trước hết đọc journal `archive/legacy_v2_20261129/manifest.json` và chọn file/cụm cần lấy. Khôi phục vào thư mục mới, trống ngoài working tree; giữ cấu trúc tương đối `src/`, `configs/`, `scripts/`, `tests/` khi muốn kiểm tra pipeline cũ. Không chạy trực tiếp các launcher trong archive và không chép đè project v3.

Nếu dùng snapshot nén, kiểm tra trước:

```sh
cd backups/before_fakeddit_v3_20261129T160154
shasum -a 256 -c SHA256SUMS
```

Chỉ sau khi kiểm tra, giải nén snapshot vào thư mục khôi phục trống. Journal và git-head ghi lại bối cảnh, không chứa toàn bộ Git history. Những file đã vắng trước phiên không được khôi phục tự động.

## Kiểm tra và phần chưa thực hiện

Kiểm tra cấu trúc, liên kết local, checksum file được di chuyển, tính nguyên vẹn AGENTS.md và diff whitespace. Không chạy suite cũ sau lưu trữ vì không còn package cũ trong cây hoạt động; chưa có code mới để chạy unit test. Không đọc dữ liệu thật, tải model, train/inference, mở test, gửi job, commit hoặc push.

Bước kế tiếp là builder với TSV/ảnh tổng hợp theo [đặc tả](FAKEDDIT_V3_SPEC.md). Sau đó mới lần lượt tạo encoder/cache, head/gate, evaluation, evidence, calibration và demo. Việc dọn này không tạo số liệu hoặc khẳng định mô hình đã triển khai.

Tự đánh giá theo agent-self-evaluation: chính xác 4/5 (hash và journal xác minh chuyển file, chưa replay pipeline cũ); đầy đủ 4/5 (dọn xong phạm vi code/tài liệu/kết quả, data và môi trường giữ theo giới hạn); rõ ràng 4/5 (ba tài liệu chính, lịch sử local có journal); khả năng hành động 4/5 (có vị trí khôi phục và bước triển khai tiếp, CLI mới chưa tồn tại); súc tích 4/5 (không tạo module placeholder, vẫn cần giữ mô tả khôi phục). Trung bình 4,0/5. Đây là tự đánh giá việc dọn repo, không phải chất lượng classifier. Cần kiểm chứng runtime khi thực sự chuyển thể helper, và kiểm lại manifest khi khôi phục từng cụm; người dùng có thể đánh giá mức đầy đủ khác nếu muốn triển khai pipeline ngay trong bước này.
