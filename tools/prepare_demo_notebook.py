"""Build the original outbound-worker notebook locally. Never upload or run GPU jobs."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path


def prepare(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in (root / "src/fakeddit_v3").glob("*.py"):
            archive.write(file, "src/fakeddit_v3/" + file.name)
        for folder in ["schemas", "templates"]:
            for file in (root / "src/fakeddit_v3" / folder).glob("*.json"):
                archive.write(file, "src/fakeddit_v3/" + folder + "/" + file.name)
        archive.write(root / "pyproject.toml", "pyproject.toml")
        archive.write(root / "configs/fakeddit_v3/zeroshot_bank.json", "bank.json")
        archive.write(root / "tools/kaggle_kernel.py", "asset_download.py")
        # Public model manifest only; no credential files, data, cache or model binaries.
        archive.write(
            root / "artifacts/fakeddit_v3/full_comparison_v3/kaggle/code/assets.json", "assets.json"
        )
    encoded = base64.b64encode(buffer.getvalue()).decode()
    code = f"""import base64, io, zipfile, pathlib, os, sys, subprocess
root = pathlib.Path('/kaggle/working/fakeddit_demo_v3')
root.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(root)
os.chdir(root)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '.[encoder]'])
sys.path.insert(0, str(root/'src'))
from asset_download import download
from fakeddit_v3.common import read_json
from fakeddit_v3.encoding import capture_runtime
from fakeddit_v3.demo_worker import Client, run, secret
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU and Internet in Kaggle before running')
# Fail before large downloads if either Secret is missing or inaccessible.
Client(secret('DEMO_BROKER_URL'), secret('DEMO_WORKER_TOKEN'))
print('Đã kiểm tra cấu hình Secrets; đang chuẩn bị model. Chưa xác nhận kết nối gateway.', flush=True)
spec = read_json('assets.json')
assets = root/'model_assets'
assets.mkdir(exist_ok=True)
checkpoint = assets/'metaclip2_worldwide.pt'
download(spec['checkpoint_origin'], checkpoint, spec['checkpoint_sha256'])
tokenizer = assets/'tokenizer'
tokenizer.mkdir(exist_ok=True)
for name, expected in spec['tokenizer_files'].items():
    download('https://huggingface.co/facebook/xlm-v-base/resolve/'+spec['revision'].split('tokenizer:')[-1]+'/'+name, tokenizer/name, expected)
lock = assets/'runtime-lock.json'
if not lock.exists():
    capture_runtime(checkpoint, tokenizer, spec['revision'], lock)
run(str(lock), str(root/'bank.json'), max_seconds=14400)
"""
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Fakeddit · Kaggle demo worker\n",
                    "Bật GPU + Internet. Trong Add-ons → Secrets, đặt DEMO_BROKER_URL và DEMO_WORKER_TOKEN, cấp quyền cho notebook. Lấy token từ hộp Thiết lập kết nối trên web local; không ghi token vào cell. Worker chạy suy luận native mới, không replay. Không train hoặc truy cập dataset. Số liệu final runner không được xem là điểm của demo native này.\n",
                    "Tải checkpoint có thể mất vài phút. Dừng cell để ngắt worker.",
                    "\nNếu báo thiếu Secret: tạo đúng hai tên trên và bật quyền dùng cho notebook hiện tại, rồi chạy lại cell. Không in giá trị Secrets ra output.\n",
                    "\nWorker này hỗ trợ đo vùng ảnh và cụm chữ: chọn các cụm trên web, bật phân tích và chạy. Tối đa 49 lượt model/30 giây mỗi phương pháp; trạng thái bằng chứng được báo riêng với nhãn dự đoán.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
    }
    (output / "worker.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    (output / "README.md").write_text(
        "Import worker.ipynb vào Kaggle. Bật GPU/Internet, khai báo hai Secrets DEMO_BROKER_URL và DEMO_WORKER_TOKEN từ web/gateway; chạy cell. Notebook chưa được upload hoặc chạy tự động.\n"
    )
    print("Prepared", output / "worker.ipynb", "(no upload, no GPU job)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="bundles/demo_kaggle_v3")
    prepare(parser.parse_args().output)
