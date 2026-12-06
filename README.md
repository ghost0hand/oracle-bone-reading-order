<div align="center">

# Recovering Textual Structures of Oracle Bone Inscriptions<br/>via Geometry-Aware Relation Modeling

**AAAI 2027** &nbsp;·&nbsp; Official code release

<!-- badges -->
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1F3A5F?style=flat-square)](https://aaai.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-2F5AA0?style=flat-square&logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.3%2B-3C2179?style=flat-square)](https://pytorch-geometric.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-2E7D32?style=flat-square)](LICENSE)

Zengmao Ding<sup>1</sup> &nbsp;·&nbsp; Jing Yang<sup>1</sup> &nbsp;·&nbsp; Qiang Li<sup>1</sup> &nbsp;·&nbsp; Yuhang Xing<sup>1</sup> &nbsp;·&nbsp;
Bang Li<sup>1,2</sup> &nbsp;·&nbsp; Feng Gao<sup>1</sup> &nbsp;·&nbsp; Yongge Liu<sup>1</sup> &nbsp;·&nbsp;
Xin Yan<sup>4</sup> &nbsp;·&nbsp; Xia Zhang<sup>4</sup> &nbsp;·&nbsp; Taisong Jin<sup>3</sup>

<sup>1</sup> Anyang Normal University &nbsp;·&nbsp; <sup>2</sup> East China Normal University
&nbsp;·&nbsp; <sup>3</sup> Xiamen University &nbsp;·&nbsp; <sup>4</sup> Beijing University of Posts and Telecommunications

[**Code + checkpoint**](grmt) &nbsp;·&nbsp;
[**Annotation toolkit**](#annotation-toolkit) &nbsp;·&nbsp;
[**Citation**](#citation) &nbsp;·&nbsp;
[**中文**](README.zh.md)

<!-- TODO: add the paper link (arXiv / proceedings PDF) once it is available. -->

</div>

---

This is the official code release for our AAAI 2027 paper on recovering sentence
groups and reading order from oracle bone rubbings. The paper proposes **GRMT**,
which predicts a reading forest over unordered character instances; this
repository ships the reference implementation, the released checkpoint, the
frozen split, and the annotation / inspection interface used in the paper.

<div align="center">
<img src="docs/figures/fig_framework.png" alt="GRMT framework"/>
<br/>
<sub><i>Method overview — see the paper for the full formulation.</i></sub>
</div>

---

## Demo

<div align="center">
<img src="docs/media/grmt_matrix_demo.gif" alt="GRMT prediction matrices and forest decoding"/>
<br/>
<sub><i>One OBIMD test page (19 characters): the rubbing with its character boxes, the forward
link matrix (successors + <b>EOS</b>), the reverse link matrix (predecessors + <b>BOS</b>), and the
reading forest recovered by constrained beam search.</i></sub>
</div>

The full pipeline recording (character detection → reading order) is here:
[`docs/media/grmt_demo_1080p.mp4`](docs/media/grmt_demo_1080p.mp4).

---

## What's inside

| Component | Path |
|:--|:--|
| GRMT reference implementation | [`grmt/`](grmt) |
| Released checkpoint (seed 42, 30 MB) | [`grmt/checkpoints/model_180.pth`](grmt/checkpoints/model_180.pth) |
| Frozen split | [`grmt/datas/splits/seed42.json`](grmt/datas/splits/seed42.json) |
| Annotation backend | [`backend/`](backend) |
| Annotation frontend | [`frontend/`](frontend) |
| Character detector | [`rubbingdet/`](rubbingdet) — YOLO weights not included |
| Baselines | [`seqgnn/`](seqgnn) |

---

## Quick start

### GRMT (code + checkpoint)

```bash
cd grmt
pip install -r requirements.txt

bash scripts/eval_pretrained.sh                                 # evaluate the released checkpoint
bash scripts/train_obimd_grmt.sh configs/obimd/grmt.yaml 42     # train from scratch
python -m pytest tests -q                                       # unit + smoke tests
```

Python ≥ 3.9; evaluation and tests run on CPU, training wants a CUDA GPU. All
hyperparameters live in [`grmt/configs/obimd/grmt.yaml`](grmt/configs/obimd/grmt.yaml),
and every run writes its config snapshot, log, metrics, checkpoint and
predictions under `grmt/runs/`.

### Data

OBIMD is available at [🤗 KLOBIP/OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD)
and is not included here. Put `data.json` at `grmt/datas/raw/data.json` (schema
in [`grmt/datas/README.md`](grmt/datas/README.md)); the split file is already
committed.

---

## Annotation toolkit

<div align="center">
<img src="docs/figures/fig_annotation_ui.png" alt="Annotation interface"/>
<br/>
<sub><i>Reading-order annotation and inspection interface.</i></sub>
</div>

The interface from the paper's supplementary material: correct boxes and labels,
create or modify directed chains, compare predictions with annotations, validate
structural constraints, and export the corrected forest in the same schema as
`data.json`.

> **Detector weights are not included.** Pre-annotation runs the YOLO detector in
> [`rubbingdet/`](rubbingdet); `ultralytics` is required
> (`pip install ultralytics`). Download the pre-trained weights from
> [Google Drive](https://drive.google.com/file/d/1_7p19cY2NT4a0jmKgf_ND1YHN1iUZnRu/view?usp=sharing)
> and unpack them into `rubbingdet/weights/` — the `gdown` command and a sha256
> check are in [`rubbingdet/README.md`](rubbingdet/README.md) — or train the
> detector yourself with the object-detection task of
> [libang1991/OBIMD](https://github.com/libang1991/OBIMD/tree/main/tasks/object_detection).
> Without the weights the tool still starts and manual annotation works; only
> *pre-annotate* is unavailable.

- **Projects** — create from an image batch, browse thumbnails, delete.
- **Pre-annotation** — one click runs detection + reading-order prediction as a draft.
- **Editing** — add / move / resize / delete boxes, edit chain order, undo / redo.
- **Characters** — searchable dropdown driven by `字头.json` and `render_rules/`.

```bash
pip install -r backend/requirements.txt

start.bat                                   # Windows: PM2 starts both services
python backend/main.py                      # API + docs: http://localhost:8800/docs
cd frontend && npm install && npm run dev    # UI: http://localhost:5173
```

<details>
<summary><b>API surface</b></summary>

| Endpoint | Purpose |
|:--|:--|
| `GET/POST/DELETE /api/projects` | list, create and delete projects |
| `GET /api/projects/{id}/images` | image list with annotation status |
| `GET/PUT /api/images/{id}/{file}/annotations` | read and save one annotation |
| `POST /api/projects/{id}/preannotate` | start a pre-annotation task |
| `GET /api/tasks/{task_id}` | poll task progress and errors |

</details>

---

## Repository layout

```
.
├── grmt/                  # GRMT: model, training, evaluation, decoding, checkpoint
│   ├── configs/obimd/     # configuration
│   ├── datas/             # data schema + frozen split (raw json not committed)
│   ├── scripts/           # train / eval / pretrained-eval / split generator
│   ├── src/               # models, utils (dataset, decode, metrics), train, eval
│   ├── checkpoints/       # released seed-42 checkpoint + sha256
│   └── tests/             # metric unit tests + smoke test
├── backend/               # annotation API (FastAPI)
├── frontend/              # annotation UI (React + TS + Vite)
├── rubbingdet/            # character detector for pre-annotation
├── seqgnn/                # baseline sequence models + AR-Pointer
├── utils/                 # dataset / graph-structure helpers for seqgnn
├── render_rules/          # glyph rendering rules (fonts not included)
├── docs/figures/          # README figures (+ exporter)
├── eval.py, experiment_pipeline.py, visual_pipeline.py, model_eval_visual.py
├── start.bat, stop.bat, ecosystem.config.js
└── 字头.json               # character-id → display-form table
```

---

## Citation

```bibtex
@inproceedings{ding2027grmt,
  title     = {Recovering Textual Structures of Oracle Bone Inscriptions via
               Geometry-Aware Relation Modeling},
  author    = {Ding, Zengmao and Yang, Jing and Li, Qiang and Xing, Yuhang and
               Li, Bang and Gao, Feng and Liu, Yongge and Yan, Xin and
               Zhang, Xia and Jin, Taisong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## License

MIT — see [LICENSE](LICENSE). The glyph fonts used by `render_rules/rules.json`
are not redistributed here; see [`render_rules/README.md`](render_rules/README.md)
for where to get them. The OBIMD data remains under its own licence.
