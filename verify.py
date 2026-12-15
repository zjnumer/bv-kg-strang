from pathlib import Path
import csv
import sys
import fitz
import numpy as np

root = Path(__file__).resolve().parent


def pixels(file):
    with fitz.open(file) as doc:
        assert len(doc) == 1
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(3, 3))
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )


if sys.argv[1:] not in ([], ["1"], ["2"], ["3"]):
    raise SystemExit("Choose 1, 2, 3 or omit the number to check all files.")
number = sys.argv[1] if len(sys.argv) > 1 else ""
for f in sorted((root / "reference").iterdir()):
    if number and not f.name.startswith(("fig" + number, "table" + number + ".")):
        continue
    new = root / "build" / f.name
    if f.suffix == ".csv":
        with f.open() as a, new.open() as b:
            assert list(csv.reader(a)) == list(csv.reader(b)), f
    else:
        diff = np.abs(pixels(f).astype(float) - pixels(new))
        assert diff.mean() < 0.15 and (diff > 40).mean() < 0.001, f
    print(f.name, "OK")
