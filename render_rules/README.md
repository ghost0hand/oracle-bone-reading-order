# render_rules

渲染 `字头.json` 用的规则表：

- `rules.json`：id → 显示文本 + 字体文件名
- `mixed_conflicts.json`：不在同一字体里的多字条目
- 没有隶定 → `[UNK, 未释]`；不可显示 → `[□]`

## 字体不在本仓库

`rules.json` 引用的字体（`fonts/*.ttf`）**不随仓库分发**：体积大，且各自有独立的授权协议，
不适合由本仓库再分发。需要渲染字形时，请自行获取后放到 `render_rules/fonts/`：

| rules.json 中的文件名 | 字体 | 获取方式 |
|---|---|---|
| `FSung-1.ttf` `FSung-2.ttf` `FSung-3.ttf` `FSung-F.ttf` `FSung-m.ttf` | CNS11643 全字庫正宋體（FSung） | 教育部全字庫 <https://www.cns11643.gov.tw/>，下载「全字庫字型」后重命名 |
| `seal-HanaMin.ttf` | 花園明朝（HanaMin） | GlyphWiki <https://glyphwiki.org/hanazono/> |

放好之后按文件名对应即可（`FSung-p.ttf`、`FSung-X.ttf` 若也需要可一并放入）。
字体本身的使用请遵守各自协议（全字庫字型、花園明朝均为开放字体，但仍请阅读其授权条款）。

不渲染字形时（例如只跑 GRMT 训练/评测）不需要任何字体文件。
