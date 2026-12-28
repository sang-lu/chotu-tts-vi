"""Write Vietnamese sentences that contain dates, for a fine-tune and its holdout.

Sentences are written with digits; data/generate_vi_dataset.py spells them with
data/vi_dates.py before synthesis. The frames below were written for this
project and are dedicated to CC0-1.0. Output is deterministic for a seed, and
holdout sentences use their own frames.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

TRAIN_FRAMES = (
    "Tôi sinh vào {d}.", "{D} là một ngày đáng nhớ.", "Cuộc họp được dời sang {d}.",
    "Hạn nộp hồ sơ là {d}.", "Bạn nhớ ghé nhà mình vào {d} nhé.", "Chuyến bay khởi hành {d}.",
    "Cửa hàng khai trương từ {d}.", "Đám cưới của họ tổ chức vào {d}.", "Hôm đó là {d}, trời mưa rất to.",
    "Hợp đồng có hiệu lực kể từ {d}.", "Anh có rảnh vào {d} không?", "Lớp học mới sẽ bắt đầu {d}.",
    "Ông nội tôi mất {d}.", "Công ty được thành lập {d}.", "Vé này chỉ dùng được đến {d}.",
    "{D}, chúng tôi chuyển về đây.", "Mẹ dặn tôi phải về trước {d}.", "Em bé chào đời {d}.",
    "Đơn hàng của bạn sẽ được giao {d}.", "Từ {d} đến nay đã khá lâu rồi.",
    "Lịch khám bệnh của chị là {d}, lúc chín giờ.", "Kỳ thi diễn ra vào {d}.",
    "Tấm ảnh này chụp {d}.", "Đến {d} thì mọi việc phải xong.",
)
HOLDOUT_FRAMES = (
    "Chị ấy gọi điện cho tôi {d}.", "{D}, cả xóm mất điện.", "Bảo hành của máy hết hạn {d}.",
    "Chúng ta gặp lại nhau {d} nha.", "Thư viện đóng cửa để sửa chữa từ {d}.",
)
# Sentences used in earlier listening samples; always held out.
FIXED_HOLDOUT = (
    "Tôi gửi thư vào ngày 5 tháng 4 năm 2025.",
    "Sinh nhật mẹ là ngày 10/4/1990.",
    "Hẹn gặp bạn vào ngày 1/1/2027.",
)


def random_date(rng: random.Random) -> str:
    day, month = rng.randint(1, 31), rng.randint(1, 12)
    day = min(day, 29 if month == 2 else 30 if month in (4, 6, 9, 11) else 31)
    if month == 2:
        day = min(day, 28)
    year = rng.randint(2000, 2035) if rng.random() < 0.7 else rng.randint(1945, 1999)
    form = rng.random()
    if form < 0.40:
        return f"ngày {day} tháng {month} năm {year}"
    if form < 0.60:
        return f"ngày {day}/{month}/{year}"
    if form < 0.80:
        return f"ngày {day} tháng {month}"
    if form < 0.90:
        return f"tháng {month} năm {year}"
    return f"năm {year}"


def make(frames: tuple[str, ...], count: int, rng: random.Random, seen: set[str]) -> list[str]:
    out: list[str] = []
    while len(out) < count:
        date = random_date(rng)
        text = rng.choice(frames).format(d=date, D=date[0].upper() + date[1:])
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--holdout-count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    seen = set(FIXED_HOLDOUT)
    holdout = list(FIXED_HOLDOUT)[: args.holdout_count]
    holdout += make(HOLDOUT_FRAMES, args.holdout_count - len(holdout), rng, seen)
    train = make(TRAIN_FRAMES, args.count, rng, seen)
    for path, rows in ((args.out, train), (args.holdout_out, holdout)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sentence\n" + "".join(f'"{s}"\n' for s in rows), encoding="utf-8")
    print(f"train={len(train)} holdout={len(holdout)}")


if __name__ == "__main__":
    main()
