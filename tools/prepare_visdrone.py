"""Convert the VisDrone2019-DET annotations to a YOLO-format dataset (ready for `train.py`).

Class order written to the labels (the standard VisDrone-DET order, ids 0-9):
  0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck, 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor
VisDrone raw categories: 0 ignored regions, 1..10 as above, 11 others  -> 0 and 11 are dropped, as are boxes with score 0 (ignored).

  python tools/prepare_visdrone.py --src <folder with VisDrone2019-DET-train, -val, -test-dev> --out datasets/VisDrone
(6471 train / 548 val / 1610 test-dev images)
"""
import argparse
import shutil
from pathlib import Path

from PIL import Image

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def convert_boxes(rows, w, h):
    """rows: list of ints: x, y, bw, bh, score, category, truncation, occlusion."""
    out = []
    for r in rows:
        x, y, bw, bh, score, cat = r[:6]
        if cat < 1 or cat > 10 or bw <= 1 or bh <= 1:
            continue  # ignored region / others / degenerate
        if score == 0:
            continue  # score 0 marks an ignored box
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue
        out.append(f"{cat - 1} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


def put(src: Path, dst: Path, link: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if link:
        try:
            dst.symlink_to(src.resolve())
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def do_det(a):
    src, out = Path(a.src), Path(a.out)
    for sub, split in [("VisDrone2019-DET-train", "train"), ("VisDrone2019-DET-val", "val"), ("VisDrone2019-DET-test-dev", "test")]:
        d = src / sub
        if not d.exists():
            print(f"[skip] {d} not found")
            continue
        n = 0
        for im in sorted((d / "images").iterdir()):
            if im.suffix.lower() not in IMG_EXT:
                continue
            w, h = Image.open(im).size
            ann = d / "annotations" / (im.stem + ".txt")
            rows = []
            if ann.exists():
                for line in ann.read_text().strip().splitlines():
                    p = [int(float(v)) for v in line.strip().strip(",").split(",")]
                    if len(p) >= 6:
                        rows.append(p)
            put(im, out / "images" / split / im.name, a.link)
            lab = out / "labels" / split / (im.stem + ".txt")
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(convert_boxes(rows, w, h)))
            n += 1
        print(f"{split}: {n} images")
    write_yaml(out)


def write_yaml(out: Path):
    has_test = (out / "images" / "test").exists()
    txt = f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
    txt += "test: images/test\n" if has_test else ""
    txt += "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    (out / "data.yaml").write_text(txt)
    print("wrote", out / "data.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    do_det(ap.parse_args())
