HƯỚNG DẪN SOURCE CODE

Đề tài: Zero-Shot Multi-Modal Content Classification Using Pre-Trained Vision-Language Models

1. Cài Python >= 3.11. Mở terminal tại thư mục chứa pyproject.toml:
   python3 -m venv .venv
   .venv/bin/python -m pip install -e ".[dev]"
   Trên Windows, dùng .venv/Scripts/python.exe thay cho .venv/bin/python.

2. Kiểm tra mã bằng fixture và mock, không chạy dataset hoặc GPU lớn:
   .venv/bin/python -m unittest discover -s tests
   .venv/bin/python -m fakeddit_v3 --help

3. Hướng dẫn nghiên cứu, dữ liệu và tài nguyên cần bổ sung:
   README.md
   docs/REPRODUCIBILITY.md

4. Web và Kaggle worker:
   web-app/README.md
   web-app/DEPLOY.md
   Cần cấu hình tài khoản ở backend. Không đặt API key trong source nộp hoặc GitHub.

5. Source không kèm dataset, checkpoint, cache, môi trường ảo hoặc backup.
   Kết quả tổng hợp cuối nằm trong results/final/.
   Web và notebook tự động đã có test local; chưa nghiệm thu dịch vụ thật.

Khi nộp theo cấu trúc khoa: source code nằm trong source_code/Source/ và hướng dẫn
này nằm ở source_code/readme.txt. Mở terminal trong Source/ trước khi chạy các lệnh.
Báo cáo PDF, kế hoạch có chữ ký và Turnitin được đặt riêng theo yêu cầu nộp.
