<div align="center">

# 基于几何感知关系建模的甲骨文文本结构恢复

**AAAI 2027** &nbsp;·&nbsp; 官方代码发布

<!-- badges -->
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1F3A5F?style=flat-square)](https://aaai.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-2F5AA0?style=flat-square&logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.3%2B-3C2179?style=flat-square)](https://pytorch-geometric.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-2E7D32?style=flat-square)](LICENSE)

Zengmao Ding<sup>1</sup> &nbsp;·&nbsp; Jing Yang<sup>1</sup> &nbsp;·&nbsp; Qiang Li<sup>1</sup> &nbsp;·&nbsp; Yuhang Xing<sup>1</sup> &nbsp;·&nbsp;
Bang Li<sup>1,2</sup> &nbsp;·&nbsp; Feng Gao<sup>1</sup> &nbsp;·&nbsp; Yongge Liu<sup>1</sup> &nbsp;·&nbsp;
Xin Yan<sup>4</sup> &nbsp;·&nbsp; Xia Zhang<sup>4</sup> &nbsp;·&nbsp; Taisong Jin<sup>3</sup>

<sup>1</sup> 安阳师范学院 &nbsp;·&nbsp; <sup>2</sup> 华东师范大学
&nbsp;·&nbsp; <sup>3</sup> 厦门大学 &nbsp;·&nbsp; <sup>4</sup> 北京邮电大学

[**代码与权重**](grmt) &nbsp;·&nbsp;
[**标注工具**](#标注工具) &nbsp;·&nbsp;
[**引用**](#引用) &nbsp;·&nbsp;
[**English**](README.md)

<!-- TODO：arXiv / 论文集 PDF 上线后补论文链接。 -->

</div>

---

本仓库是 AAAI 2027 论文的官方代码发布页，任务是从甲骨拓片上无序的字形实例恢复卜辞
分组与阅读顺序。论文提出 **GRMT**，在字形节点上预测一整片阅读森林；这里开源它的参考
实现、权重、固定数据划分，以及论文中使用的标注/检查界面。

<div align="center">
<img src="docs/figures/fig_framework.png" alt="GRMT 框架"/>
<br/>
<sub><i>方法总览，具体细节见论文。</i></sub>
</div>

---

## 演示

<div align="center">
<img src="docs/media/grmt_matrix_demo.gif" alt="GRMT 预测矩阵与森林解码"/>
<br/>
<sub><i>一张 OBIMD 测试拓片（19 个字形）：甲骨片与字形框、正向链接矩阵（后继 + <b>EOS</b>）、
反向链接矩阵（前置 + <b>BOS</b>），以及受约束 beam search 恢复出的阅读森林。</i></sub>
</div>

完整流水线录屏（字形检测 → 阅读顺序）：
[`docs/media/grmt_demo_1080p.mp4`](docs/media/grmt_demo_1080p.mp4)。

---

## 仓库内容

| 内容 | 路径 |
|:--|:--|
| GRMT 参考实现 | [`grmt/`](grmt) |
| 开源权重（seed 42，30 MB） | [`grmt/checkpoints/model_180.pth`](grmt/checkpoints/model_180.pth) |
| 固定数据划分 | [`grmt/datas/splits/seed42.json`](grmt/datas/splits/seed42.json) |
| 标注后端 | [`backend/`](backend) |
| 标注前端 | [`frontend/`](frontend) |
| 字形检测器 | [`rubbingdet/`](rubbingdet)（YOLO 权重未包含） |
| 基线模型 | [`seqgnn/`](seqgnn) |

---

## 快速开始

### GRMT（代码 + 权重）

```bash
cd grmt
pip install -r requirements.txt

bash scripts/eval_pretrained.sh                                 # 评测开源权重
bash scripts/train_obimd_grmt.sh configs/obimd/grmt.yaml 42     # 从头训练
python -m pytest tests -q                                       # 单元测试 + 冒烟测试
```

需要 Python ≥ 3.9；评测与测试可在 CPU 上运行，训练建议使用 CUDA GPU。全部超参在
[`grmt/configs/obimd/grmt.yaml`](grmt/configs/obimd/grmt.yaml)，每次训练会在
`grmt/runs/` 下写出配置快照、日志、指标、权重与预测结果。

### 数据

OBIMD 数据集发布在 [🤗 KLOBIP/OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD)，
不在本仓库中。把 `data.json` 放到 `grmt/datas/raw/data.json`（字段说明见
[`grmt/datas/README.md`](grmt/datas/README.md)），划分文件已随仓库提交。

---

## 标注工具

<div align="center">
<img src="docs/figures/fig_annotation_ui.png" alt="标注界面"/>
<br/>
<sub><i>阅读顺序标注与检查界面。</i></sub>
</div>

论文补充材料中记录的标注与检查界面：修正字形框与标签、新建或修改有向字链、对照预测与
人工标注、校验结构约束，并按与 `data.json` 相同的 schema 导出修正后的森林。

> **检测器权重不在仓库里。** 预标注调用 [`rubbingdet/`](rubbingdet) 中的 YOLO
> 检测器，需要 `pip install ultralytics`。预训练权重可从
> [Google Drive](https://drive.google.com/file/d/1_7p19cY2NT4a0jmKgf_ND1YHN1iUZnRu/view?usp=sharing)
> 下载并解压到 `rubbingdet/weights/`（`gdown` 命令与 sha256 校验见
> [`rubbingdet/README.md`](rubbingdet/README.md)）；也可以自己用
> [libang1991/OBIMD](https://github.com/libang1991/OBIMD/tree/main/tasks/object_detection)
> 的目标检测任务训练。没有权重时工具仍可正常启动、手动标注可用，只有「预标注」按钮不可用。

- **项目** — 用图片批次新建项目、浏览缩略图、删除。
- **预标注** — 一键执行检测 + 阅读顺序预测，结果存为草稿。
- **编辑** — 新增 / 移动 / 缩放 / 删除字形框，编辑字链顺序，支持撤销 / 重做。
- **字类** — 由 `字头.json` 与 `render_rules/` 驱动的可检索下拉框。

```bash
pip install -r backend/requirements.txt

start.bat                                   # Windows：PM2 同时拉起两个服务
python backend/main.py                      # 接口与文档：http://localhost:8800/docs
cd frontend && npm install && npm run dev    # 界面：http://localhost:5173
```

<details>
<summary><b>接口一览</b></summary>

| 接口 | 用途 |
|:--|:--|
| `GET/POST/DELETE /api/projects` | 列出、新建、删除项目 |
| `GET /api/projects/{id}/images` | 图片列表与标注状态 |
| `GET/PUT /api/images/{id}/{file}/annotations` | 读取与保存单张标注 |
| `POST /api/projects/{id}/preannotate` | 发起预标注任务 |
| `GET /api/tasks/{task_id}` | 轮询任务进度与错误 |

</details>

---

## 仓库结构

```
.
├── grmt/                  # GRMT：模型、训练、评测、解码、权重
│   ├── configs/obimd/     # 配置
│   ├── datas/             # 数据格式说明 + 固定划分（原始 json 不入库）
│   ├── scripts/           # 训练 / 评测 / 预训练权重评测 / 划分生成
│   ├── src/               # models、utils（数据集、解码、指标）、train、eval
│   ├── checkpoints/       # 开源 seed-42 权重与 sha256
│   └── tests/             # 指标单元测试 + 冒烟测试
├── backend/               # 标注后端（FastAPI）
├── frontend/              # 标注前端（React + TS + Vite）
├── rubbingdet/            # 预标注使用的字形检测器
├── seqgnn/                # 基线序列模型 + AR-Pointer
├── utils/                 # seqgnn 使用的数据集 / 图结构工具
├── render_rules/          # 字头渲染规则（字体未包含）
├── docs/figures/          # README 插图（含导出脚本）
├── eval.py、experiment_pipeline.py、visual_pipeline.py、model_eval_visual.py
├── start.bat、stop.bat、ecosystem.config.js
└── 字头.json               # 字类 id → 显示字形对照表
```

---

## 引用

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

## 许可

MIT，见 [LICENSE](LICENSE)。`render_rules/rules.json` 用到的字形字体不随仓库分发，
获取方式见 [`render_rules/README.md`](render_rules/README.md)；OBIMD 数据仍遵循其
自身协议。
