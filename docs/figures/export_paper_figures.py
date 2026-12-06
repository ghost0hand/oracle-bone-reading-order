"""Export the camera-ready paper figures to web-sized images for the README.

The paper ships vector PDFs; GitHub does not render PDF inside Markdown, so the
figures used by the README are exported here, trimmed to their content box and
downscaled for repository size.

    python docs/figures/export_paper_figures.py \
        --source ../Reading_Order_Recovery_AAAI_Camera_Ready/figures

Only the exported images are tracked; the PDF sources and the LaTeX tree stay
outside the repository. Figures that are mostly photographs are written as JPEG,
line-art diagrams as PNG.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageChops

OUT = Path(__file__).resolve().parent

# source pdf -> (output name, dpi, max width px, format)
FIGURES = {
    "framework.drawio.pdf": ("fig_framework", 220, 2000, "png"),
    "frontend.pdf": ("fig_annotation_ui", 200, 1800, "png"),
}


def export(pdf: Path, stem: str, dpi: int, max_width: int, fmt: str) -> tuple[str, int, int]:
    doc = fitz.open(pdf)
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    tmp = OUT / f".{stem}.raw.png"
    pix.save(tmp)
    doc.close()

    img = Image.open(tmp).convert("RGB")
    white = Image.new("RGB", img.size, (255, 255, 255))
    bbox = ImageChops.difference(img, white).getbbox()
    if bbox:
        pad = 10
        img = img.crop((
            max(bbox[0] - pad, 0),
            max(bbox[1] - pad, 0),
            min(bbox[2] + pad, img.width),
            min(bbox[3] + pad, img.height),
        ))
    if img.width > max_width:
        h = round(img.height * max_width / img.width)
        img = img.resize((max_width, h), Image.LANCZOS)

    out = OUT / f"{stem}.{'jpg' if fmt == 'jpg' else 'png'}"
    if fmt == "jpg":
        img.save(out, quality=92, optimize=True, progressive=True)
    else:
        img.save(out, optimize=True)
    tmp.unlink()
    return out.name, img.width, img.height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default=str(OUT.parents[1] / "Reading_Order_Recovery_AAAI_Camera_Ready" / "figures"),
        help="directory holding the camera-ready figure PDFs",
    )
    args = ap.parse_args()
    src = Path(args.source)
    if not src.is_dir():
        raise SystemExit(f"figure source not found: {src}")

    for pdf_name, (stem, dpi, width, fmt) in FIGURES.items():
        pdf = src / pdf_name
        if not pdf.exists():
            print(f"skip (missing): {pdf_name}")
            continue
        name, w, h = export(pdf, stem, dpi, width, fmt)
        size = (OUT / name).stat().st_size / 1024
        print(f"{pdf_name:28s} -> {name:26s} {w}x{h}  {size:6.0f} KB")


if __name__ == "__main__":
    main()
