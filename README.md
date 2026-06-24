[中文](README.zh.md) | **English**

# Oracle Bone Reading Order Prediction

A system combining YOLO object detection with Graph Neural Networks (GNNs) to detect characters and predict reading order from oracle bone rubbing images.

## Features

- **Rubbing Character Detection**: YOLO-based RubbingDet detector for automatically locating character bounding boxes and sentence groups on oracle bone rubbings
- **Reading Order Prediction**: Multiple GNN architectures (V1-V5, GCN, GAT, SAGE, GIN, GPS, etc.) for predicting character reading order chains
- **Autoregressive Pointer Decoding**: Transformer-based autoregressive pointer decoder for chain-by-chain reading order prediction
- **Annotation Backend**: FastAPI backend supporting project management, image upload, annotation CRUD, and batch pre-annotation tasks
- **Annotation UI**: React + TypeScript interactive annotation workspace with visual reading order editing
- **Training & Evaluation Pipeline**: Configurable experiment pipeline with multi-metric evaluation and visual comparison
- **End-to-End Visualization**: 4-panel comparison (original / YOLO detections / predicted order / ground truth)

## System Architecture

```
Browser (React + Vite)
    ↓ HTTP API
FastAPI Backend
    ├── Project / Image / Annotation CRUD
    ├── Pre-annotation Service (YOLO → GNN)
    └── Async Task Management
         ├── rubbingdet/   (YOLO detector)
         └── seqgnn/       (GNN models)
               ├── models/     (13 architectures)
               ├── ar_pointer/ (autoregressive pointer decoder)
               └── training/   (loss functions)
```

### Pipeline

1. **Upload rubbings** → Images uploaded via frontend, stored on backend
2. **Trigger pre-annotation** → Backend asynchronously runs YOLO detection + GNN reading order prediction
3. **Human verification** → Annotators review, modify, and save predictions via the annotation UI
4. **Export / Train** → Annotated data exported for training and evaluation pipelines

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript 6, Vite 8, Tailwind CSS 4, React Router |
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| Detection | YOLO (RubbingDet) |
| Sequence Model | PyTorch, PyTorch Geometric, GNN (GCN/GAT/SAGE/GIN/GPS/V5, etc.) |
| Tools | CUDA auto-detection, thread-safe model caching, async task scheduling |

## Quick Start

### One-Click Start (Windows)

```bat
start.bat
```

This uses [PM2](https://pm2.keymetrics.io/) to run both services concurrently. It automatically installs PM2 and npm dependencies if missing.

### Manual Start

**Backend:**
```bash
cd backend
pip install -r requirements.txt
python main.py
```

Server runs at `http://localhost:8000` by default.

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173` by default.

## Project Structure

```
├── backend/               # FastAPI backend
│   ├── main.py            # Entry point, route registration, CORS
│   ├── config.py          # Configuration (paths, model params, server settings)
│   ├── routers/           # API routes (projects/images/annotations/tasks/characters)
│   ├── services/          # Business logic (preannotation_service bridges YOLO + GNN)
│   ├── schemas/           # Pydantic data models
│   └── requirements.txt
├── frontend/              # React frontend
│   ├── src/
│   │   ├── App.tsx        # Router entry
│   │   ├── pages/         # ProjectListPage / ImageBrowserPage / AnnotationWorkspace
│   │   ├── components/    # UI components (AnnotationCanvas, CanvasToolbar, etc.)
│   │   ├── api/           # API client
│   │   ├── stores/        # State management (annotationStore)
│   │   └── hooks/         # Custom hooks (auto-save, undo/redo)
│   └── package.json
├── seqgnn/                # GNN sequence prediction model package
│   ├── models/            # 13 model architecture implementations (V1-V5, GCN, GAT, SAGE, GIN, GPS, etc.)
│   ├── ar_pointer/        # Autoregressive pointer decoder (ARPointerForestModel)
│   ├── training/          # Training loss functions
│   └── cli_args.py        # Shared CLI arguments
├── rubbingdet/            # YOLO rubbing character detector
├── utils/                 # Utility functions
│   ├── dataset.py         # PyTorch Geometric dataset loader
│   ├── graph_struct.py    # Graph structure and chain encoding utilities
│   └── data_aug.py        # Data augmentation
├── experiment_pipeline.py # Training/evaluation experiment pipeline
├── eval.py                # Comprehensive evaluation suite
├── visual_pipeline.py     # End-to-end visualization pipeline
└── model_eval_visual.py   # Model evaluation visualization script
```

## Model Architectures

13 model architectures available via the `build_model_by_name` factory:

- **V1-V4**: Early prototype models
- **V5 (GRME-Fomer)**: State-of-the-art Graph-Regularized Multi-Expert Former with root slot attention, geometric awareness, and MoE routing
- **GCN / GAT / GATv2 / SAGE / GIN / MLP / DeepSet**: Classic GNN baselines
- **EdgeTransformer / GPSLite**: Graph Transformer variants
- **ARPointerForestModel**: Autoregressive pointer decoder (alternative decoding paradigm)

## Data Format

Annotation data is stored as JSON, containing:
- Character bounding box coordinates and categories
- Reading order chains (ordered character sequences)
- Inter-character relationships (predecessor/successor edges)

See `data.json` (root) and `字头.json`.
