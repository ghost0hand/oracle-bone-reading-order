[English](README.md) | **中文**

# Oracle Bone Reading Order Prediction

甲骨文阅读顺序预测 —— 结合 YOLO 目标检测与图神经网络（GNN）的甲骨文拓片字符检测与阅读顺序预测系统。

## 功能

- **拓片字符检测**：基于 YOLO 的 RubbingDet 检测器，自动检测甲骨文拓片上的字符边界框与句子分组
- **阅读顺序预测**：多种 GNN 模型架构（V1-V5、GCN、GAT、SAGE、GIN、GPS 等）预测字符阅读顺序链
- **自回归指针解码**：基于 Transformer 的自回归指针解码器，逐链预测阅读顺序
- **标注后端**：FastAPI 后端，支持项目管理、图片上传、标注 CRUD、批量预标注任务
- **前端标注工具**：React + TypeScript 交互式标注界面，支持可视化编辑阅读顺序
- **训练与评估管线**：完整的实验管线，支持配置化训练、多指标评估与可视化对比
- **端到端可视化**：4 宫格对比图（原图 / YOLO 检测 / 预测顺序 / 真实顺序）

## 系统架构

```
用户浏览器 (React + Vite)
    ↓ HTTP API
FastAPI 后端
    ├── 项目管理 / 图片上传 / 标注 CRUD
    ├── 预标注服务 (YOLO → GNN)
    └── 异步任务管理
         ├── rubbingdet/   (YOLO 检测器)
         └── seqgnn/       (GNN 模型)
               ├── models/     (13 种模型架构)
               ├── ar_pointer/ (自回归指针解码器)
               └── training/   (损失函数)
```

### 管线流程

1. **上传拓片** → 前端上传图片，后端存储
2. **触发预标注** → 后端异步执行 YOLO 检测字符框 + GNN 预测阅读顺序
3. **人工校验** → 标注员在界面上查看、修改、保存预测结果
4. **导出/训练** → 标注数据导出后用于实验管线的训练与评估

## 技术栈

| 层 | 技术 |
|---|---|
| 前端 | React 19, TypeScript 6, Vite 8, Tailwind CSS 4, React Router |
| 后端 | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| 检测 | YOLO (RubbingDet) |
| 序列模型 | PyTorch, PyTorch Geometric, GNN (GCN/GAT/SAGE/GIN/GPS/V5等) |
| 工具 | CUDA 自动检测, 线程安全模型缓存, 异步任务调度 |

## 快速开始

### 一键启动（推荐）

```bat
start.bat
```

使用 [PM2](https://pm2.keymetrics.io/) 同时启动前后端，自动安装 PM2 和 npm 依赖。

停止服务：
```bat
stop.bat
```

### 手动启动

**后端：**
```bash
cd backend
pip install -r requirements.txt
python main.py
```

服务默认运行在 `http://localhost:8000`。

**前端：**
```bash
cd frontend
npm install
npm run dev
```

前端默认运行在 `http://localhost:5173`。

## 项目结构

```
├── backend/               # FastAPI 后端
│   ├── main.py            # 入口，路由注册与 CORS
│   ├── config.py          # 配置（路径、模型参数、服务器设置）
│   ├── routers/           # API 路由（projects/images/annotations/tasks/characters）
│   ├── services/          # 业务逻辑（preannotation_service 连接 YOLO + GNN）
│   ├── schemas/           # Pydantic 数据模型
│   └── requirements.txt
├── frontend/              # React 前端
│   ├── src/
│   │   ├── App.tsx        # 路由入口
│   │   ├── pages/         # ProjectListPage / ImageBrowserPage / AnnotationWorkspace
│   │   ├── components/    # UI 组件（AnnotationCanvas, CanvasToolbar 等）
│   │   ├── api/           # API 客户端
│   │   ├── stores/        # 状态管理（annotationStore）
│   │   └── hooks/         # 自定义 hooks（自动保存、撤销重做）
│   └── package.json
├── seqgnn/                # GNN 序列预测模型包
│   ├── models/            # 13 种模型架构实现（V1-V5, GCN, GAT, SAGE, GIN, GPS 等）
│   ├── ar_pointer/        # 自回归指针解码器（ARPointerForestModel）
│   ├── training/          # 训练损失函数
│   └── cli_args.py        # 共享 CLI 参数
├── rubbingdet/            # YOLO 拓片字符检测器
├── utils/                 # 工具函数
│   ├── dataset.py         # PyTorch Geometric 数据集加载器
│   ├── graph_struct.py    # 图结构与链编码工具
│   └── data_aug.py        # 数据增强
├── experiment_pipeline.py # 训练/评估实验管线
├── eval.py                # 综合评估套件
├── visual_pipeline.py     # 端到端可视化管线
└── model_eval_visual.py   # 模型评估可视化脚本
```

## 模型架构

支持以下 13 种模型架构（通过 `build_model_by_name` 工厂方法选择）：

- **V1-V4**：早期原型模型
- **V5 (GRME-Fomer)**：最先进模型，Graph-Regularized Multi-Expert Former，支持根槽注意力、几何感知、MoE 路由
- **GCN / GAT / GATv2 / SAGE / GIN / MLP / DeepSet**：经典 GNN 基线
- **EdgeTransformer / GPSLite**：图 Transformer 变体
- **ARPointerForestModel**：自回归指针解码器（独立解码范式）

## 数据集格式

标注数据以 JSON 格式存储，包含：
- 字符边界框坐标与类别
- 阅读顺序链（有序字符序列）
- 字符间关系（前驱/后继边）

参考 `data.json`（根目录）和 `字头.json`。
