# rubbingdet

二阶段检测模块，输入 PIL.Image，输出：

- 每个字符的 bbox
- 每个字符属于哪个 sentence（sentence_id）

## 目录结构

- `detector.py`：核心推理代码
- `weights/stage1_best.pt`：第一阶段权重（句子 + 字符）
- `weights/stage2_tapian.pt`：第二阶段权重（句子局部字符细化）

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
