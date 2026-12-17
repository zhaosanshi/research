# ACL 2027 冲刺目录（`ACL2027_Sprint`）

- **方法名称**：**AC-Steer**（*Abstention-Conditioned Two-Axis Steering*）
- **论文标题**：*When Should a Language Model Answer After Hesitating? Two-Axis Steering for Misleading Questions*
- **目标会议**：ACL 2027 Main Conference（Long Paper，通过 2027 年 1 月 4 日 AoE 截止的 ACL Rolling Review 提交）
- **模板基准**：官方 `acl-org/acl-style-files`（提交 `d5adc823ff0f80f98c80405ca0ab66c68e684409`，A4 双栏，`\usepackage[review]{acl}` + `acl_natbib.bst`）
- **篇幅规格**：正文主体不超过 8 页；结论之后、参考文献之前设独立 `Limitations` 专节（及 `Ethical Considerations`，均不计入 8 页正文）；参考文献与附录不限页数。

## 目录结构

1. [`code/`](code/README.md)：**AC-Steer** 独立推理、基线适配、三裁判评测、通用能力评测、统计导出与回归测试代码（所有 `.py` 文件保持零注释与正式命名）。
2. [`results/`](results/README.md)：正式评测匿名汇总与自动化 LaTeX 表格片段（不含题干、答文与逐票文本）。
3. [`paper/acl2027/`](paper/acl2027/)：ACL 2027 官方 LaTeX 工程（支持 `tectonic` 或 `pdflatex + bibtex` 编译双盲评审版 `build/main.pdf` 与预印本 `build/preprint.pdf`）。
4. [`qa_checks/`](qa_checks/)：合规与零注释自动预检脚本（[`check_acl2027_preflight.py`](qa_checks/check_acl2027_preflight.py)）。

## 交付纪律

1. **单一真源**：论文正文、摘要与图表中的全部实验数值均由 `results/` 下的正式汇总 JSON 导出，不手工抄表，不混用开发期与正式期数字。
2. **正向与克制叙事**：直接陈述研究问题、两轴干预机制、控制操作与实测结果，主张严格对齐统计证据；不提前写入未实测的能力结论，不将不同层方向概括为同层正交，不将可观测补答表述为证明潜藏知识。
3. **零内部术语与隐私泄露**：严禁在论文与公开仓库中出现内部规则编号、个人路径、作者身份、原始题干/答文、API 密钥或中转服务名称；外部裁判仅按模型名（`gpt-6.2-sol`、`claude-opus-5`、`gemini-3.1-pro`）报告。
4. **双盲与零注释预检**：每次更新代码或 LaTeX 后执行 `make -C paper/acl2027 check`，验证匿名宏包开关、`Limitations` 位置、PDF 元数据、全目录零注释与禁词扫描。
