# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Hai nhóm dùng chung một giao diện demo (`src/fakeddit_v3/web/`):
- Hội đồng và giảng viên chấm đồ án DACNTT: xem demo trực tiếp khi bảo vệ, cần thấy nhanh phương pháp chạy ra sao và kết quả đáng tin tới đâu.
- Nhóm nghiên cứu (hai thành viên): kiểm tra mẫu, so sánh zero-shot / contextual / few-shot khi phát triển.

## Product Purpose
Demo phân loại nội dung đa phương thức Fakeddit (ảnh bài đăng + tiêu đề gốc) bằng MetaCLIP2 ViT-H/14 đóng băng, cho hai task độc lập: 2-way (Real/Fake) và 6-way. Giao diện cho xem nhãn dự đoán, điểm theo từng phương pháp (zero-shot cố định, contextual StatA, few-shot head), bằng chứng đi kèm, mô phỏng các bước phương pháp và kết quả thực nghiệm đã lưu. Thành công là người xem hiểu đúng phương pháp và đúng mức độ tin cậy của kết quả.

## Positioning
Zero-shot là đóng góp chính (không fit head/gate bằng nhãn Fakeddit); few-shot là phần mở rộng, báo cáo riêng. Giao diện phân biệt rõ regime, task, softmax thô và bằng chứng, thay vì gộp thành một con số.

## Operating Context
- Giao diện, mô phỏng và kết quả đã lưu xem được qua Docker local (`compose.yaml`, gateway), không cần Kaggle.
- Suy luận thật trên ảnh và tiêu đề mới vẫn chạy qua worker Kaggle hiện tại.
- Dùng khi bảo vệ (chiếu máy chiếu) và khi làm việc nhóm.

## Capabilities and Constraints
- Giữ nguyên luồng thao tác, logic phân loại, API, mô hình, dữ liệu và số liệu thực nghiệm. Việc thiết kế lại chỉ áp dụng cho giao diện web.
- Không đọc quá mức kết quả: luôn ghi rõ regime (zero-shot / few-shot / contextual), task, và dev hay test. Hình mô phỏng/minh họa không được trình bày như số liệu thật.
- Contextual (StatA) là thích nghi bằng query không nhãn, phụ thuộc batch/context; không gộp với baseline không thích nghi.
- Tiếng Việt là ngôn ngữ chính; thuật ngữ kỹ thuật giữ tiếng Anh.

## Brand Commitments
Chưa có nhận diện thương hiệu riêng. Bộ hình SVG của báo cáo (bảng màu panel xám/xanh/lục/cam/tím, chữ Times New Roman) là tham chiếu tùy chọn, chưa được ràng buộc cho giao diện web.

## Evidence on Hand
- Kết quả đã lưu: `src/fakeddit_v3/web/experiment-final-v3-{dev,test}-{2way,6way}.json`, `experiment-results.json`, `experiments.json`, `demo-cases.json`.
- Tài liệu phương pháp: `docs/`, `README.md`.
- Không có người dùng thật, phản hồi hay số liệu sử dụng; không được bịa.

## Product Principles
1. Trung thực về bằng chứng: mọi con số gắn với regime, task, split.
2. Minh họa phải được gắn nhãn là minh họa.
3. Ưu tiên đọc nhanh trên máy chiếu: ít chữ mỗi khối, một hướng đọc.
4. Chạy được offline qua Docker local; chỉ suy luận mới cần Kaggle.

## Accessibility & Inclusion
Chữ đọc được khi chiếu lên màn hình lớn; thông tin không chỉ dựa vào màu.
