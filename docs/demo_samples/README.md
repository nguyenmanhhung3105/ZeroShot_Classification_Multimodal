# Mẫu chạy thử hai task

6-way: sáu mẫu, mỗi lớp một mẫu. 2-way: hai mẫu Real/Fake với logits binary độc lập, không gộp kết quả 6-way. Nguồn là kết quả zero-shot final runner trên dev, seed grouping 11. Mẫu được chọn có chủ đích, không đại diện accuracy toàn bộ.

Mỗi mẫu có JPG, tiêu đề TXT và kết quả JSON để mở qua Lịch sử. Chế độ `--demo-cases` chỉ replay đúng cặp ảnh/tiêu đề/task đã lưu; ảnh hoặc chữ thay đổi sẽ không có dự đoán mới.

1. **58wpoj · True** — `01_58wpoj.jpg`

   more than inmates escape haitian prison

2. **cx86rq · Satire/Parody** — `02_cx86rq.jpg`

   the hail marys nostalgia is a drug

3. **9c0myn · False Connection** — `03_9c0myn.jpg`

   a bird in the sky

4. **82le63 · Imposter Content** — `04_82le63.jpg`

   their plumage has a habit of staring and striking at the bottom of the eastern atlantic and started to die as a pet and the southern cone of south america and entered north america have split into three genetically distinct groups

5. **cq1fpso · Manipulated Content** — `05_cq1fpso.jpg`

   that should balance the scales

6. **7q3kgi · Misleading Content** — `06_7q3kgi.jpg`

   advertising poster for italian war loans
