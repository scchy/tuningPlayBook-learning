# 贡献指南

感谢你愿意为这份笔记做贡献！以下是参与方式。

## 🐛 报告问题

发现错译、错别字、排版问题或链接失效，请直接[提 Issue](https://github.com/scchy/tuningPlayBook-learning/issues)，最好能带上：

- 所在章节与小节
- 原文（中文）与建议修改
- 如涉及翻译准确性，附上[原版 Playbook](https://github.com/google-research/tuning_playbook) 对应段落更好

## ✍️ 内容约定

为保证全文一致性，提交内容请遵循：

1. **术语译法**以 [术语中英对照表](docs/zh-cn/0.术语对照表.md) 为准；新术语请先补进对照表
2. **个人批注**统一用 🤖 开头标记，与原文内容区分
3. **重点强调**沿用 `<font color=darkred>…</font>` 标红
4. **插图**放入 `docs/pic/`，命名沿用 `opt_Figure_N.png`（与原版编号一致）
5. 行内代码用反引号，公式用 `$…$` / `$$…$$`（站点已配置 MathJax + docsify-latex）

## 🛠 本地预览

```bash
git clone https://github.com/scchy/tuningPlayBook-learning.git
cd tuningPlayBook-learning
npx docsify-cli serve ./docs   # 或 python3 -m http.server -d ./docs 8080
```

打开 <http://localhost:8080> 预览（docsify 是纯静态渲染，无需安装依赖）。

## 📬 提交 PR

1. Fork 本仓库并创建分支：`git checkout -b fix/typo-ch2`
2. 修改 `docs/zh-cn/` 下对应章节
3. 本地预览确认无误后提交，PR 描述里说明改动点
4. 等待 review，合并即发布到 [在线站点](https://scchy.github.io/tuningPlayBook-learning/)

## 📄 许可

提交即表示你同意将内容以 [CC BY 4.0](LICENSE) 授权发布。
