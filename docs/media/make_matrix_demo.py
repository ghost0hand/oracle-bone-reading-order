"""Render an animated explainer of GRMT's prediction matrices and forest decoding.

Usage (from the repository root, with the OBIMD json in place):
    python docs/media/make_matrix_demo.py --page 73 \
        --image-root path/to/obimd/rubbing

The animation walks through one test page: the rubbing with its character boxes,
the forward link matrix (successors + EOS), the reverse link matrix
(predecessors + BOS), and the reading forest recovered by constrained decoding.

``--image-root`` is optional: when it contains the page image (e.g.
``h33299.jpg``), the boxes are drawn on the rubbing itself; otherwise the
animation falls back to boxes on a blank canvas. The OBIMD images are not part
of this repository.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grmt"))

from src.eval.evaluate import load_checkpoint  # noqa: E402
from src.train.train import build_loaders, build_model  # noqa: E402
from src.utils.decode import reconstruct_chains_from_logits  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def load_everything(device: str = "cpu"):
    cfg = load_yaml(str(ROOT / "grmt" / "configs" / "obimd" / "grmt.yaml"))
    cfg["data"]["num_workers"] = 0
    _, test_loader, encoder = build_loaders(cfg, seed=42)
    model = build_model(cfg, num_classes=len(encoder.class_to_idx)).to(device)
    load_checkpoint(model, str(ROOT / "grmt" / "checkpoints" / "model_180.pth"), device)
    model.eval()
    return cfg, test_loader, encoder, model


@torch.no_grad()
def run_page(model, batch, cfg, device="cpu"):
    batch = batch.to(device)
    batch_idx = getattr(batch, "batch", None)
    if batch_idx is None:
        batch_idx = torch.zeros(batch.img_bboxs.shape[0], dtype=torch.long, device=device)
    top_k = int(cfg["eval"].get("top_k", 10))
    head_logits, link_logits, mask = model(
        batch.img_bboxs, batch.class_label_seq, batch_idx, topk=top_k
    )
    aux = getattr(model, "last_aux", None) or {}
    prev = aux.get("prev_link_logits")
    if prev is not None and prev.dim() == 3:
        prev = prev[0]
    px = getattr(batch, "img_bboxs_noaug_px", None)
    return {
        "head_logits": head_logits[0].detach().cpu(),
        "link_logits": link_logits[0].detach().cpu(),
        "prev_logits": None if prev is None else prev.detach().cpu(),
        "mask": mask[0].detach().cpu().bool(),
        "bbox": batch.img_bboxs.detach().cpu(),
        "bbox_px": (px if px is not None else batch.img_bboxs).detach().cpu(),
    }


def decode(cfg, pred):
    ev = dict(cfg["eval"])
    ev.update(ev.get("final", {}))
    chains, edges = reconstruct_chains_from_logits(
        pred["head_logits"], pred["link_logits"], pred["bbox"], pred["mask"],
        ev.get("top_k", 10), prev_link_logits=pred["prev_logits"],
        decode_mode="beam", beam_width=int(ev.get("beam_width", 8)),
        beam_max_candidates=int(ev.get("beam_max_candidates", 8)),
    )
    return [list(c) for c in chains]


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
INK = "#1F2937"
MUTED = "#4B5563"
CHAIN_COLORS = ["#1F6FB2", "#D1651B", "#2F8F5B", "#7A4FA3"]
FWD_COLOR = "#1F6FB2"
REV_COLOR = "#B07A1E"


def _softmax_rows(mat: np.ndarray, n: int) -> np.ndarray:
    m = mat[:n, : n + 1].astype(np.float64)
    m = m - m.max(axis=1, keepdims=True)
    e = np.exp(m)
    return e / e.sum(axis=1, keepdims=True)


def page_image_name(batch) -> str:
    """Basename of the rubbing image for this graph (handles str or list)."""
    fn = getattr(batch, "filename", None)
    if isinstance(fn, (list, tuple)):
        fn = fn[0]
    return Path(str(fn)).name


def render(page_idx: int, out_gif: Path, image_root: Path | None = None,
           dump_frames: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from PIL import Image

    cfg, loader, encoder, model = load_everything()
    batch = loader.dataset[page_idx].to("cpu")
    from torch_geometric.data import Batch

    if not hasattr(batch, "batch"):
        batch = Batch.from_data_list([batch])
    pred = run_page(model, batch, cfg)
    chains = decode(cfg, pred)

    n = int(pred["mask"].sum())
    fwd = _softmax_rows(pred["link_logits"].numpy(), n)
    rev = _softmax_rows(pred["prev_logits"].numpy(), n) if pred["prev_logits"] is not None else None
    head_p = torch.sigmoid(pred["head_logits"].flatten()[:n]).numpy()
    boxes = pred["bbox_px"].numpy()[:n]

    # optional rubbing image behind the boxes
    image = None
    if image_root is not None:
        name = page_image_name(batch)
        path = Path(image_root) / name
        if path.exists():
            image = Image.open(path).convert("L")
            print(f"image: {path} ({image.size[0]}x{image.size[1]})")
    bright = image is not None
    fwd_color = "#38BDF8" if bright else FWD_COLOR
    rev_color = "#F59E0B" if bright else REV_COLOR
    palette = ["#38BDF8", "#FB923C", "#4ADE80", "#C084FC"] if bright else CHAIN_COLORS

    if image is not None:
        img_w, img_h = image.size
        # frame the inscribed area: keeps the fragment, drops the plate caption
        bx0 = (boxes[:, 0] - boxes[:, 2] / 2).min()
        bx1 = (boxes[:, 0] + boxes[:, 2] / 2).max()
        by0 = (boxes[:, 1] - boxes[:, 3] / 2).min()
        by1 = (boxes[:, 1] + boxes[:, 3] / 2).max()
        mx, my = 0.05 * (bx1 - bx0), 0.05 * (by1 - by0)
        xmin, xmax = max(0.0, bx0 - mx), min(float(img_w), bx1 + mx)
        ymin, ymax = max(0.0, by0 - my), min(float(img_h), by1 + my)
    else:
        img_w = img_h = 0
        xmin = (boxes[:, 0] - boxes[:, 2] / 2).min()
        xmax = (boxes[:, 0] + boxes[:, 2] / 2).max()
        ymin = (boxes[:, 1] - boxes[:, 3] / 2).min()
        ymax = (boxes[:, 1] + boxes[:, 3] / 2).max()
    span = max(xmax - xmin, ymax - ymin, 1.0)

    succ = fwd[:, :n].argmax(axis=1)
    succ_is_eos = fwd[:, n] > fwd[:, :n].max(axis=1)
    pred_col = rev[:, :n].argmax(axis=1) if rev is not None else None
    is_head = rev[:, n] >= rev[:, :n].max(axis=1) if rev is not None else head_p > 0.5

    row_labels = [f"n{i}" for i in range(n)]
    fwd_cols = [f"n{i}" for i in range(n)] + ["EOS"]
    rev_cols = [f"n{i}" for i in range(n)] + ["BOS"]

    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

    fig = plt.figure(figsize=(7.6, 6.6), facecolor="white")
    ax_l = fig.add_axes([0.0, 0.015, 0.30, 0.90])
    ax_f = fig.add_axes([0.325, 0.54, 0.305, 0.40])
    ax_r = fig.add_axes([0.325, 0.07, 0.305, 0.40])
    ax_txt = fig.add_axes([0.645, 0.05, 0.345, 0.92])
    for a in (ax_l, ax_txt):
        a.axis("off")
    ax_txt.set_xlim(0, 1)
    ax_txt.set_ylim(0, 1)

    chain_of = {}
    for k, ch in enumerate(chains):
        for pos, node in enumerate(ch):
            chain_of[node] = (k, pos)

    def draw_layout(edges_to_show, color_mode=False, show_badges=False, alpha=0.35,
                    title="Reading forest", heads=None, tails=None):
        ax_l.clear()
        ax_l.axis("off")
        if image is not None:
            ax_l.imshow(image, cmap="gray", extent=(0, img_w, img_h, 0), zorder=1)
            ax_l.set_xlim(xmin, xmax)
            ax_l.set_ylim(ymax, ymin)
        else:
            ax_l.set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
            ax_l.set_ylim(ymax + 0.12 * span, ymin - 0.12 * span)
        ax_l.set_title(title, fontsize=11.5, color=INK, pad=6)

        for i in range(n):
            if color_mode and i in chain_of:
                edge = palette[chain_of[i][0] % len(palette)]
                lw = 3.0
            else:
                edge, lw = ("#FDE047" if bright else "#9AA8B8"), 1.6
            ax_l.add_patch(mpatches.Rectangle(
                (cx[i] - w[i] / 2, cy[i] - h[i] / 2), w[i], h[i],
                facecolor="none", edgecolor=edge, lw=lw, alpha=0.95, zorder=3))
            ax_l.annotate(
                f"n{i}", xy=(cx[i] - w[i] / 2, cy[i] - h[i] / 2), xytext=(3, -3),
                textcoords="offset points", fontsize=6.8, fontweight="bold",
                color="white" if bright else MUTED, ha="left", va="top", zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", fc="black" if bright else "white",
                          ec="none", alpha=0.55 if bright else 0.8),
            )
        for (src, dst) in edges_to_show:
            color = (palette[chain_of.get(src, (0, 0))[0] % len(palette)]
                     if color_mode else fwd_color)
            patch = FancyArrowPatch(
                (cx[src], cy[src]), (cx[dst], cy[dst]),
                arrowstyle="-|>", mutation_scale=15, lw=2.4 if color_mode else 1.9,
                color=color, connectionstyle="arc3,rad=0.12", zorder=5, alpha=alpha)
            if bright:
                patch.set_path_effects([pe.withStroke(linewidth=4.0, foreground="white", alpha=0.55)])
            ax_l.add_patch(patch)
        if show_badges:
            heads = is_head if heads is None else heads
            tails = succ_is_eos if tails is None else tails
            pad_y = 0.06 * (ymax - ymin)
            for i in range(n):
                x0, y0 = cx[i] - w[i] / 2, cy[i] - h[i] / 2
                x1, y1 = cx[i] + w[i] / 2, cy[i] + h[i] / 2
                if heads[i]:
                    inside = y0 - pad_y < ymin
                    ax_l.annotate("BOS", xy=(x0, y0),
                                  xytext=(3, -3) if inside else (-4, 9),
                                  textcoords="offset points", fontsize=7.4,
                                  color=rev_color, fontweight="bold",
                                  ha="left" if inside else "right",
                                  va="top" if inside else "bottom", zorder=8,
                                  bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                            ec="none", alpha=0.9))
                if tails[i]:
                    inside = y1 + pad_y > ymax
                    ax_l.annotate("EOS", xy=(x1, y1),
                                  xytext=(-3, 3) if inside else (4, -9),
                                  textcoords="offset points", fontsize=7.4,
                                  color=fwd_color, fontweight="bold",
                                  ha="right" if inside else "left",
                                  va="bottom" if inside else "top", zorder=8,
                                  bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                            ec="none", alpha=0.9))

    def draw_matrices(fwd_rows=None, show_rev=False, rev_rows=None,
                      succ_map=None, prev_map=None, argmax_map=None):
        ax_f.clear()
        ax_r.clear()
        if fwd_rows is None and not show_rev:
            ax_f.axis("off")
            ax_r.axis("off")
            return
        # normalise each row by its own maximum: the colour shows *relative*
        # probability inside a row, which is what argmax consumes
        ax_f.imshow(fwd / fwd.max(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        fs = 9 if n <= 12 else 7.4
        ax_f.set_xticks(range(n + 1)); ax_f.set_xticklabels(fwd_cols, fontsize=fs,
                                                     rotation=45 if n > 12 else 0,
                                                     ha="right" if n > 12 else "center")
        ax_f.set_yticks(range(n)); ax_f.set_yticklabels(row_labels, fontsize=fs)
        ax_f.tick_params(length=0)
        for s in ax_f.spines.values():
            s.set_visible(False)
        ax_f.set_title("Predict successor  $P(\\cdot\\,|\\,n_i)$", fontsize=11, color=INK, pad=6)
        if fwd_rows is not None:
            for i in fwd_rows:
                if succ_map is not None:
                    col = succ_map[i]
                else:
                    col = n if succ_is_eos[i] else int(succ[i])
                if argmax_map is not None and argmax_map[i] != col:
                    ax_f.add_patch(mpatches.Rectangle(
                        (argmax_map[i] - 0.5, i - 0.5), 1, 1, fill=False,
                        edgecolor="#8A8F98", lw=1.4, ls=(0, (3, 2)), zorder=6))
                ax_f.add_patch(mpatches.Rectangle((col - 0.5, i - 0.5), 1, 1,
                                                  fill=False, edgecolor="#C0392B", lw=2.2, zorder=7))
        if show_rev and rev is not None:
            ax_r.imshow(rev / rev.max(axis=1, keepdims=True), cmap="Oranges", vmin=0, vmax=1)
            ax_r.set_xticks(range(n + 1)); ax_r.set_xticklabels(rev_cols, fontsize=fs,
                                                         rotation=45 if n > 12 else 0,
                                                         ha="right" if n > 12 else "center")
            ax_r.set_yticks(range(n)); ax_r.set_yticklabels(row_labels, fontsize=fs)
            ax_r.tick_params(length=0)
            for s in ax_r.spines.values():
                s.set_visible(False)
            ax_r.set_title("Predict predecessor  $P(\\cdot\\,|\\,n_j)$", fontsize=11, color=INK, pad=6)
            if rev_rows is not None:
                for j in rev_rows:
                    if prev_map is not None:
                        col = prev_map[j]
                    else:
                        col = n if is_head[j] else int(pred_col[j])
                    ax_r.add_patch(mpatches.Rectangle((col - 0.5, j - 0.5), 1, 1,
                                                      fill=False, edgecolor="#C0392B", lw=2.2, zorder=6))
        else:
            ax_r.axis("off")

    def draw_text(title, body=()):
        ax_txt.clear(); ax_txt.axis("off")
        ax_txt.set_xlim(0, 1); ax_txt.set_ylim(0, 1)
        ax_txt.text(0.0, 0.94, title, fontsize=12.5, color=INK, fontweight="bold",
                    va="top", ha="left", wrap=True)
        y = 0.80
        for line in body:
            ax_txt.text(0.0, y, line, fontsize=9.0, color=MUTED, va="top", ha="left")
            y -= 0.075

    frames, durations = [], []

    def snap(ms):
        fig.canvas.draw()
        path = out_gif.parent / f".frame_{len(frames):03d}.png"
        fig.savefig(path, dpi=150, facecolor="white")
        frames.append(path)
        durations.append(ms)

    # 1 — unordered nodes
    draw_layout([], title="Character instances")
    draw_matrices()
    draw_text("1 · Character instances", [
        f"N = {n} boxes + category labels",
        "no sentence grouping,",
        "no reading order",
    ])
    snap(1400)

    # 2 — matrices appear
    draw_layout([], title="Character instances")
    draw_matrices(fwd_rows=[])
    draw_text("2 · Predict relations", [
        "forward branch: successor of each node",
        "reverse branch: predecessor of each node",
        "extra columns: EOS / BOS tokens",
        "colour = probability within the row",
    ])
    snap(1500)

    # 3 — rows resolved progressively (two rows per frame keeps the GIF light)
    steps = list(range(2, n + 1, 2))
    if not steps or steps[-1] != n:
        steps.append(n)
    for upto in steps:
        edges = [(i, int(succ[i])) for i in range(upto) if not succ_is_eos[i]]
        draw_layout(edges, title="Forward links")
        draw_matrices(fwd_rows=list(range(upto)))
        last = upto - 1
        target = "EOS" if succ_is_eos[last] else f"n{int(succ[last])}"
        draw_text("3 · Forward links", [
            f"row n{last}: argmax = {target}",
            f"({upto}/{n} rows resolved)",
        ])
        snap(520 if n > 14 else 700)

    # how many predecessors would the raw argmax assign twice?
    dup = {}
    for (a, b) in edges:
        dup[b] = dup.get(b, 0) + 1
    dup = {k: v for k, v in dup.items() if v > 1}
    dup_txt = (f"raw argmax: {len(dup)} duplicate predecessor(s)"
               if dup else "raw argmax is already a valid forest")

    # 4 — reverse branch
    if rev is not None:
        draw_layout(edges, show_badges=True, title="Forward + reverse links")
        draw_matrices(fwd_rows=list(range(n)), show_rev=True, rev_rows=list(range(n)))
        draw_text("4 · Reverse links", [
            "predecessor of each node",
            "BOS = chain head (no predecessor)",
            "EOS = chain tail",
            "",
            dup_txt,
        ])
        snap(1600)

    # 5 — constrained decoding → forest
    final_edges = [(c[k], c[k + 1]) for c in chains for k in range(len(c) - 1)]
    succ_map = {}
    prev_map = {}
    for ch in chains:
        for k, node in enumerate(ch):
            succ_map[node] = ch[k + 1] if k + 1 < len(ch) else n
            prev_map[node] = ch[k - 1] if k > 0 else n
    heads_final = [prev_map[i] == n for i in range(n)]
    tails_final = [succ_map[i] == n for i in range(n)]
    raw_succ = {i: (n if succ_is_eos[i] else int(succ[i])) for i in range(n)}
    overridden = [i for i in range(n) if raw_succ[i] != succ_map[i]]
    draw_layout(final_edges, color_mode=True, show_badges=True, alpha=0.95,
                title="Reading forest", heads=heads_final, tails=tails_final)
    draw_matrices(fwd_rows=list(range(n)), show_rev=True, rev_rows=list(range(n)),
                  succ_map=succ_map, prev_map=prev_map, argmax_map=raw_succ)
    body = ["constrained beam search:",
            "one successor per node, at most",
            "one predecessor, no cycles,",
            "no crossing links", ""]
    if overridden:
        body += [f"red = decoded link",
                 f"dashed = row argmax it replaced",
                 f"({len(overridden)} row(s) revised)", ""]
    ax_txt.clear(); ax_txt.axis("off")
    ax_txt.set_xlim(0, 1); ax_txt.set_ylim(0, 1)
    ax_txt.text(0.0, 0.95, "5 · Reading forest", fontsize=11.5,
                color=INK, fontweight="bold", va="top", ha="left")
    y = 0.84
    for line in body:
        ax_txt.text(0.0, y, line, fontsize=9.4, color=MUTED, va="top", ha="left")
        y -= 0.062
    y -= 0.03
    for k, ch in enumerate(chains):
        names = [f"n{i}" for i in ch]
        colour = CHAIN_COLORS[k % len(CHAIN_COLORS)]
        for start in range(0, len(names), 4):
            part = names[start:start + 4]
            txt = ("→ " if start else "") + " → ".join(part)
            ax_txt.text(0.0, y, txt, fontsize=8.6, color=colour,
                        fontweight="bold", va="top", ha="left")
            y -= 0.058
        y -= 0.012
        if y < 0.05:
            break
    snap(2800)


    plt.close(fig)

    imgs = [Image.open(p).convert("RGB") for p in frames]
    base_w = 1050
    imgs = [im.resize((base_w, round(im.height * base_w / im.width)), Image.LANCZOS) for im in imgs]
    imgs = [im.convert("P", palette=Image.ADAPTIVE, colors=64, dither=Image.NONE) for im in imgs]
    imgs[0].save(out_gif, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=True, disposal=2)
    if not dump_frames:
        for p in frames:
            p.unlink(missing_ok=True)
    print(f"wrote {out_gif} ({out_gif.stat().st_size / 1024:.0f} KB, {len(imgs)} frames)")


def find_conflicts(max_pages: int = 400, want: int = 8) -> None:
    """List pages where the raw argmax breaks forest constraints."""
    cfg, test_loader, encoder, model = load_everything()
    shown = 0
    for i, batch in enumerate(test_loader):
        if i >= max_pages or shown >= want:
            break
        n = int(batch.img_bboxs.shape[0])
        if not (6 <= n <= 10):
            continue
        pred = run_page(model, batch, cfg)
        fwd = _softmax_rows(pred["link_logits"].numpy(), n)
        succ = fwd[:, :n].argmax(axis=1)
        is_eos = fwd[:, n] > fwd[:, :n].max(axis=1)
        dup = {}
        for a in range(n):
            if not is_eos[a]:
                dup[int(succ[a])] = dup.get(int(succ[a]), 0) + 1
        dup = {k: v for k, v in dup.items() if v > 1}
        if dup:
            shown += 1
            print(f"idx={i:4d} n={n} duplicate-predecessor targets={dup} chains={decode(cfg, pred)}")


def find_page(min_n: int = 14, max_n: int = 22, want: int = 10,
              image_root: Path | None = None) -> None:
    """List test pages with many characters (and an available rubbing image)."""
    cfg, test_loader, encoder, model = load_everything()
    shown = 0
    for i, batch in enumerate(test_loader):
        n = int(batch.img_bboxs.shape[0])
        if not (min_n <= n <= max_n):
            continue
        name = page_image_name(batch)
        if image_root is not None and not (image_root / name).exists():
            continue
        shown += 1
        print(f"idx={i:4d} n={n:2d} image={name}")
        if shown >= want:
            break


def probe(max_pages: int = 400) -> None:
    cfg, test_loader, encoder, model = load_everything()
    print(f"test pages: {len(test_loader.dataset)}")
    shown = 0
    for i, batch in enumerate(test_loader):
        if i >= max_pages or shown >= 8:
            break
        n = int(batch.img_bboxs.shape[0])
        n_chains = len(batch.head_ids)
        if 6 <= n <= 10 and 2 <= n_chains <= 3:
            print(f"idx={i:4d} nodes={n:2d} chains={n_chains}")
            shown += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", type=int, default=14)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--find-conflicts", action="store_true")
    ap.add_argument("--find-page", action="store_true")
    ap.add_argument("--image-root", default=None)
    ap.add_argument("--dump-frames", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "grmt_matrix_demo.gif"))
    args = ap.parse_args()
    if args.find_page:
        find_page(image_root=Path(args.image_root) if args.image_root else None)
    elif args.find_conflicts:
        find_conflicts()
    elif args.probe:
        probe()
    else:
        render(args.page, Path(args.out), image_root=Path(args.image_root) if args.image_root else None,
               dump_frames=args.dump_frames)
