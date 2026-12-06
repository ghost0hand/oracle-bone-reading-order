# rubbingdet

字形检测模块，输入 `PIL.Image`，输出：

- 每个字的 bbox
- 每个字属于哪个 sentence（`sentence_id`）

## 目录结构

- `detector.py`：推理代码
- `weights/stage1_best.pt`、`weights/stage2_tapian.pt`：检测权重

## 权重（不在仓库中）

两个权重各约 130 MB，体积过大，因此**不随仓库分发**，`weights/` 目录下默认是空的。
请用 OBIMD 的目标检测任务训练：

```
https://github.com/libang1991/OBIMD/tree/main/tasks/object_detection
```

训练完成后把权重放到：

```
rubbingdet/weights/stage1_best.pt
rubbingdet/weights/stage2_tapian.pt
```

也可以在构造 `RubbingDet` 时用 `stage1_weights=` / `stage2_weights=` 指向其他位置。
运行前还需要安装 `ultralytics`（`pip install ultralytics`）。没有权重时，标注工具仍可
启动并手动标注，只有预标注（检测）功能不可用。

## 快速使用

```python
from PIL import Image
from rubbingdet import RubbingDet

model = RubbingDet(device="cuda:0")
img = Image.open("test.jpg")
res = model.predict(img)

print(res["characters"][0])
# {
#   "bbox": [x1, y1, x2, y2],
#   "confidence": 0.97,
#   "class": 12,
#   "class_name": "某字",
#   "sentence_id": 0
# }
```

## 输出字段

`predict` 返回：

- `sentences`: sentence 检测结果（包含 sentence_id）
- `characters`: 字符检测结果（包含 sentence_id）
- `groups`: 句子分组结果，每组包含 sentence 和其字符列表
