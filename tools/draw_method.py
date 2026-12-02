"""One PNG research overview; no model execution or synthetic result numbers."""

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCALE = 1.4
W, H = 2400, 2900
INK, GREEN, MUTED = "#173b34", "#17694f", "#566c64"
canvas = Image.new("RGB", (round(W * SCALE), round(H * SCALE)), "#f7f8f4")
pen = ImageDraw.Draw(canvas)


@lru_cache(maxsize=64)
def font(size, bold=False):
    for name in [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
    ]:
        try:
            return ImageFont.truetype(name, round(size * SCALE))
        except OSError:
            continue
    raise RuntimeError("Arial or DejaVu Sans required")


def coords(points):
    return [(round(x * SCALE), round(y * SCALE)) for x, y in points]


def text(x, y, value, size=28, bold=False, color=MUTED, max_width=None):
    f = font(size, bold)
    if max_width is not None:
        assert pen.textlength(value, font=f) <= max_width * SCALE, value
    pen.text(coords([(x, y)])[0], value, font=f, fill=color, anchor="lt")


def box(x, y, w, h, title, lines=(), *, fill="#ffffff", outline="#becfc4", title_size=31, body_size=27):
    pen.rounded_rectangle(
        coords([(x, y), (x + w, y + h)]),
        radius=round(22 * SCALE),
        fill=fill,
        outline=outline,
        width=round(2 * SCALE),
    )
    text(x + 26, y + 24, title, title_size, True, INK, max_width=w - 52)
    for i, line in enumerate(lines):
        text(x + 26, y + 78 + 40 * i, line, body_size, max_width=w - 52)
    if lines:
        assert 78 + 40 * (len(lines) - 1) + body_size < h - 10, (title, h)


def arrow(points, color=GREEN, dashed=False):
    for a, b in zip(points[:-1], points[1:], strict=True):
        if dashed:
            length = math.dist(a, b)
            for start in range(0, math.ceil(length), 22):
                segment = [
                    (a[0] + (b[0] - a[0]) * min(t / length, 1), a[1] + (b[1] - a[1]) * min(t / length, 1))
                    for t in [start, start + 12]
                ]
                pen.line(coords(segment), fill=color, width=round(3 * SCALE))
        else:
            pen.line(coords([a, b]), fill=color, width=round(3 * SCALE))
    a, b = points[-2:]
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    ends = [(b[0] - 18 * math.cos(angle + d), b[1] - 18 * math.sin(angle + d)) for d in [-0.4, 0.4]]
    pen.line(coords([ends[0], b, ends[1]]), fill=color, width=round(3 * SCALE))


def main():
    for x in range(15, W, 30):
        for y in range(15, H, 30):
            pen.ellipse(coords([(x - 1, y - 1), (x + 1, y + 1)]), fill="#dce5dc")
    text(70, 45, "FAKEDDIT / METACLIP2 WORLDWIDE", 22, True, GREEN)
    text(70, 96, "Zero-shot là giải pháp chính. Few-shot là bước mở rộng.", 49, True, INK, max_width=2260)
    text(
        70,
        166,
        "Thiết kế nghiên cứu đề xuất · Chưa có kết quả hiệu quả trên Fakeddit · Một backbone đóng băng",
        29,
        max_width=2260,
    )

    box(
        70,
        235,
        720,
        180,
        "TRAIN · 3.000 MẪU",
        ["500/lớp · pool cấp support few-shot", "Zero-shot không học từ nhãn train"],
        fill="#fff5e9",
    )
    box(
        840,
        235,
        720,
        180,
        "DEV · 3.000 MẪU",
        ["500/lớp · tách chọn model / calibration", "Mọi sử dụng nhãn dev phải khai báo"],
    )
    box(
        1610,
        235,
        720,
        180,
        "TEST · 3.000 MẪU",
        ["500/lớp · giữ kín đến sau khi khóa", "Cùng query cho zero-shot và few-shot"],
        fill="#edf2f8",
    )
    text(
        80,
        445,
        "Ngân sách dữ liệu mới: 9.000 mẫu · Tiêu đề ≥5 từ · Giữ split nguồn · Kiểm ảnh, nhãn, trùng và context",
        27,
        max_width=2240,
    )

    box(
        70,
        520,
        2260,
        1080,
        "01 · SOLUTION ZERO-SHOT RIÊNG — TRỌNG TÂM",
        fill="#f0f6f1",
        outline=GREEN,
        title_size=36,
    )
    text(
        100,
        582,
        "Không huấn luyện trên nhãn Fakeddit. Các khối quan hệ và fusion dưới đây là giả thuyết của dự án.",
        27,
        max_width=2200,
    )

    box(
        110,
        655,
        650,
        235,
        "ẢNH + TIÊU ĐỀ GỐC",
        [
            "Hai đầu vào đều bắt buộc",
            "Nhận trực tiếp văn bản đa ngôn ngữ",
            "Cảm xúc không tự đồng nghĩa không khớp",
        ],
    )
    box(
        875,
        655,
        650,
        235,
        "METACLIP2 ĐÓNG BĂNG",
        [
            "ViT-H/14 Worldwide · tokenizer đúng",
            "eval / unit norm / cache có hash",
            "Quá context: từ chối, không cắt ngầm",
        ],
    )
    box(
        1640,
        655,
        650,
        235,
        "MÔ TẢ SÁU LỚP",
        [
            "Cặp mô tả ảnh / tiêu đề theo lớp",
            "Viết, rà soát và khóa trước đánh giá",
            "Không sinh lý do bằng LLM",
        ],
    )
    arrow([(760, 773), (875, 773)])
    arrow([(1640, 773), (1525, 773)])
    arrow([(1200, 890), (1200, 955)])
    box(
        875,
        955,
        650,
        125,
        "FEATURE & PROTOTYPE",
        ["v, t của mẫu; a, b từ mô tả lớp"],
        fill="#e3eee4",
        title_size=29,
        body_size=25,
    )
    # Query features and text prototypes feed all three score channels.
    arrow([(1000, 1080), (1000, 1110), (435, 1110), (435, 1140)])
    arrow([(1200, 1080), (1200, 1140)])
    arrow([(1400, 1080), (1400, 1110), (1965, 1110), (1965, 1140)])
    box(
        110,
        1140,
        650,
        210,
        "NHÁNH ẢNH",
        ["So ảnh với mô tả ảnh của từng lớp", "sI(c) = mean cosine(v, a_cj)", "Tư tưởng mô tả lớp: DCLIP"],
        title_size=30,
        body_size=26,
    )
    box(
        875,
        1140,
        650,
        210,
        "NHÁNH TIÊU ĐỀ",
        ["So tiêu đề với mô tả theo lớp", "sT(c) = mean cosine(t, b_cj)", "Text–text là chuyển thể cần kiểm"],
        title_size=30,
        body_size=26,
    )
    box(
        1640,
        1140,
        650,
        210,
        "NHÁNH QUAN HỆ · THỬ NGHIỆM",
        [
            "r = [abs(v-t), v*t, cosine(v,t)]",
            "Prototype text–text: cần kiểm modality gap",
            "Không khớp chưa đủ kết luận Fake",
        ],
        title_size=28,
        body_size=26,
    )
    arrow([(435, 1350), (435, 1390), (660, 1390), (660, 1430)])
    arrow([(1200, 1350), (1200, 1430)])
    arrow([(1965, 1350), (1965, 1390), (1740, 1390), (1740, 1430)])
    box(
        300,
        1430,
        1800,
        135,
        "FUSION KHÔNG HỌC → SÁU ĐIỂM LỚP",
        [
            "Hệ số theo entropy của score từng nhánh; so với fusion cố định 1/3. Đây là heuristic chưa được xác nhận."
        ],
        fill="#dcecdf",
        title_size=30,
        body_size=25,
    )

    arrow([(660, 1565), (660, 1680)])
    arrow([(1740, 1565), (1740, 1680)])
    box(
        70,
        1680,
        1100,
        240,
        "02 · NHÃN VÀ ĐIỂM",
        [
            "True · Satire · False Connection",
            "Imposter · Manipulated · Misleading",
            "Real = lớp 0; Fake = lớp 1–5",
            "Điểm zero-shot mặc định chưa calibration",
        ],
        fill="#edf2f8",
        body_size=27,
    )
    box(
        1230,
        1680,
        1100,
        240,
        "03 · BẰNG CHỨNG & TEMPLATE",
        [
            "Đóng góp nhánh + xóa cụm / che vùng",
            "Giữ lớp mục tiêu; chạy lại cả fusion/gate",
            "Có random control; lưới che gọi là occlusion",
            "Confidence và evidence_status độc lập",
        ],
        body_size=27,
    )

    box(
        70,
        2010,
        2260,
        330,
        "04 · FEW-SHOT BỔ SUNG — CÓ HỌC TỪ SUPPORT",
        fill="#fff5e9",
        outline="#b87e39",
        title_size=35,
    )
    box(
        110,
        2100,
        670,
        195,
        "CHỌN SUPPORT TỪ TRAIN",
        [
            "64/lớp × 6 = 384 mẫu mỗi seed",
            "5 seed: 11, 23, 37, 53, 71",
            "3.000 train là pool, không phải shot",
        ],
        body_size=26,
        title_size=29,
    )
    box(
        865,
        2100,
        670,
        195,
        "HỌC HEAD / GATE NHỎ",
        [
            "Dùng cùng v, t, r và feature cache",
            "Chỉ support train cập nhật trọng số",
            "Backbone vẫn đóng băng",
        ],
        body_size=26,
        title_size=29,
    )
    box(
        1620,
        2100,
        670,
        195,
        "ĐO PHẦN CẢI THIỆN",
        [
            "Cùng query, cohort và backbone",
            "Macro-F1 chính; recall từng lớp / chi phí",
            "Few-shot báo mean/std qua 5 seed",
        ],
        body_size=26,
        title_size=29,
    )
    arrow([(780, 2197), (865, 2197)], color="#a46e2f")
    arrow([(1535, 2197), (1620, 2197)], color="#a46e2f")

    box(
        70,
        2425,
        2260,
        170,
        "ĐỐI CHỨNG VÀ GIỚI HẠN BẮT BUỘC",
        [
            "Zero-shot: ảnh / tiêu đề / fusion đơn giản / bỏ quan hệ / fusion cố định; DCLIP–WaffleCLIP ghi rõ điều kiện.",
            "MetaCLIP2 không tự xác minh sự kiện. Prototype quan hệ và entropy routing cần ablation; test vẫn giữ kín.",
        ],
        fill="#f5f1e8",
        title_size=29,
        body_size=27,
    )
    text(80, 2640, "CƠ SỞ ĐÃ ĐỌC", 23, True, GREEN)
    text(
        80,
        2680,
        "CLIP · ICML 2021   |   DCLIP · ICLR 2023   |   WaffleCLIP · ICCV 2023   |   MetaCLIP2 · NeurIPS 2025",
        25,
        max_width=2240,
    )
    text(
        80,
        2720,
        "CAFE · WWW 2022: fusion có học   |   RISE · BMVC 2018: mask ngẫu nhiên   |   Guo · ICML 2017: calibration",
        25,
        max_width=2240,
    )
    text(
        80,
        2760,
        "NewsCLIPpings + CLIPScore · EMNLP 2021: cần phân biệt khớp nội dung với đúng ngữ cảnh / sự kiện.",
        25,
        max_width=2240,
    )
    text(
        80,
        2820,
        "Các paper là cơ sở tham chiếu; ba nhánh zero-shot + prototype quan hệ + entropy routing là chuyển thể chưa kiểm chứng.",
        24,
        max_width=2240,
    )
    out = ROOT / "docs/assets/zero_to_fewshot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(168, 168))
    print(out)


if __name__ == "__main__":
    main()
