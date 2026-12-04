# Zero-shot multimodal content classification

Phân loại nội dung Fakeddit từ ảnh và tiêu đề bằng MetaCLIP2 Worldwide đóng băng.
Dự án gồm hai task độc lập: Real/Fake (2-way) và phân loại sáu lớp (6-way).
Zero-shot là phần nghiên cứu chính; few-shot đo mức cải thiện khi có support gán nhãn.

![Kiến trúc mô hình](docs/architecture/architecture-system.svg)

## Kết quả cuối

Macro-F1 trung bình ± độ lệch chuẩn (%), theo năm seed. Cohort gồm 3.000 mẫu train,
3.000 dev và 3.000 test. Bảng lấy từ [summary.json](results/final/summary.json),
không chạy lại mô hình khi chuẩn bị repo.

| Phương pháp | Dev 2-way | Dev 6-way | Test 2-way | Test 6-way |
|---|---:|---:|---:|---:|
| Contextual zero-shot | 64,00 ± 0,36 | 54,81 ± 0,07 | 63,23 ± 0,68 | 54,88 ± 0,06 |
| Few-shot | 79,50 ± 0,99 | 76,58 ± 0,67 | 77,82 ± 0,62 | 76,51 ± 0,73 |

Seed của contextual zero-shot thay đổi cách nhóm batch query; seed của few-shot
thay đổi cách lấy support. Hai loại độ lệch chuẩn không có cùng ý nghĩa.
Contextual dùng query không nhãn và phụ thuộc batch. Đây không phải kết quả của
một bộ phân loại zero-shot xử lý từng mẫu độc lập. Lựa chọn phương pháp đã tiếp xúc
dev lịch sử; final runner khóa cấu hình trước lượt dev/test cuối.

## Phương pháp

Ảnh và tiêu đề đi qua hai encoder đóng băng. Nhánh contextual kết hợp prior với
thống kê query không nhãn. Few-shot dùng prior và shared covariance từ support,
sau đó gộp thành affine head. Mỗi task có scorer riêng.

- [Contextual](docs/architecture/architecture-contextual.svg)
- [Few-shot](docs/architecture/architecture-few.svg)
- [Cấu hình support, seed và vai trò train](results/final/plan.json)
- [Dữ liệu và tài nguyên tái lập](docs/REPRODUCIBILITY.md)

Không dùng điểm few-shot để thay cho đóng góp zero-shot. Chưa có bằng chứng cho
khả năng hiểu quan hệ ngữ nghĩa như người. Lượt đánh giá cuối không chạy giải thích
hàng loạt; điểm dự đoán và bằng chứng giải thích là hai thông tin riêng.

## Cài đặt và kiểm tra

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests
fakeddit --help
```

Các test được giữ dùng fixture hoặc mock, không tải dataset hay chạy GPU lớn.
Phần encoder thật cần cài thêm `.[encoder,research]` và tài nguyên trong hướng dẫn tái lập.

## Chạy web

[web-app/](web-app/README.md) chứa frontend và backend FastAPI để triển khai trên Vercel.
Luồng popup kết nối, khởi chạy worker Kaggle và ngắt khi đóng phiên đã có mã và test local.
Chưa cấu hình hoặc nghiệm thu dịch vụ thật. Xem [hướng dẫn deploy](web-app/DEPLOY.md).

Worker web hỗ trợ zero-shot trực tiếp, contextual và few-shot cho cả 2-way/6-way
khi nạp bundle `final_serving_v1`. Few-shot dùng head cuối seed 11 riêng cho từng
task. Contextual online dùng nhóm feature train cố định cùng query, khác cách nhóm
batch của bảng benchmark. Điểm online chưa được hiệu chuẩn; giải thích đo can thiệp
trên đúng phương pháp được chọn. Xem [cấu hình worker](web-app/README.md).

## Cấu trúc repo

```text
src/fakeddit_v3/     Mã nghiên cứu và dependency của luồng đang giữ
configs/fakeddit_v3/ Cấu hình cần thiết, gồm các dependency của phương án cuối
tools/              Runner cuối, calibration, chuẩn bị Kaggle và worker
tests/              Test của các luồng được giữ
results/final/      Summary, plan và nguồn gốc kết quả cuối
docs/               Hướng dẫn tái lập và sơ đồ mô hình
web-app/            Bộ web triển khai riêng trên Vercel
landing/            Trang giới thiệu dùng cùng gateway Docker local
```

Dataset, checkpoint, feature cache và toàn bộ log thực nghiệm nằm ngoài Git.
Các module có tên legacy/version cũ chỉ được giữ khi scorer hoặc CLI hiện tại còn
import chúng; tên file không có nghĩa repo đang công bố nhiều phương án cuối.

## Báo cáo đồ án

- [Báo cáo](reports/baocao.pdf)
- [Kế hoạch có chữ ký](reports/kehoach.pdf)
- [Báo cáo Turnitin](reports/baocao-turnitin.pdf)

## Nguồn tham khảo

- [Fakeddit](https://github.com/entitize/Fakeddit)
- [MetaCLIP](https://github.com/facebookresearch/MetaCLIP)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)

Ảnh và tiêu đề mẫu thuộc nguồn Fakeddit/Reddit, dùng cho minh họa học thuật.
Giấy phép của thư viện, model và dữ liệu nguồn áp dụng riêng; repo này chưa tự gán giấy phép mới.
