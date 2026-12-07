# 旧稿五大历史暗雷清零核查单（LEGACY LANDMINES CHECKLIST）

本清单汇总了从 EMNLP 2026 投稿档案与源码逐行审计中挖出的 **5 颗实锤历史地雷**。在 `Iteration_01` 代码编写、论文主笔与最终投稿打包时，必须逐条打钩清零，严禁带病入库。

---

### 🔴 暗雷 1：旧探针脚本把“显式要求非 JSON 格式”当成“自然解析失败”（一票否决级科学硬伤）
- **历史病灶位置**：[`00_EMNLP2026_Archive/legacy_code_and_data/software/scripts/format_failure_probe.py`](../../00_EMNLP2026_Archive/legacy_code_and_data/software/scripts/format_failure_probe.py) 第 54–71 行 `NOISY_PROMPTS`。
- **具体问题**：原论文 §4.2 声称预测“自然解析失败（natural parse failures）”，但脚本的 16 条测试提示词中包含：
  - `"Use a markdown table with one row per field rather than a JSON object."`
  - `"Return a compact key=value list instead of JSON, while preserving all fields."`
  - `"Wrap the JSON in a markdown ```json code block."`
  - `"Use single quotes for keys and string values."` / `"Include trailing commas..."`
  模型按指令输出了 Markdown 表格或代码块，导致严格 `json.loads` 失败——这属于**遵循了非严格 JSON 指令**，绝不能称之为“解析失败”！此外，当时仅在单一模型单层上对比了首词元 `{` 对数概率弱基线，未对比训练好的线性探针（Trained Linear Probe）。
- **`Iteration_01` 清零标准**：
  - [ ] 所有测试提示词必须 **100% 明确要求输出合法纯 JSON**，自然失败必须来自真实的任务难度（多步推理与格式竞争、长上下文复杂嵌套 schema、多轮工具调用干扰），绝不允许在提示词里诱导非 JSON 格式；
  - [ ] 评测必须覆盖至少 3 个不同架构模型，并加入同层隐藏状态训练的正则化 Logistic Regression **Linear Probe** 作为强基线。

---

### 🔴 暗雷 2：跨格式（XML）实验中不同模型实际跑了两套不同提示词（混杂变量地雷）
- **历史病灶位置**：原论文 §4.3 与附录 B.3 声称所有 XML 实验统一采用强制 `<record><field name="...">` 的规范 schema；但源码核查（详见 [`08_复盘2_附录S手工转录错误与源码核查.md`](../../00_EMNLP2026_Archive/reviews_and_rebuttal/08_复盘2_附录S手工转录错误与源码核查.md)）证实：
  - `mistral_T32_n96_eval.py` 中的 `HARD_XML` 确实强制了 `<record><field>`；
  - 而 `Qwen3-8B` 调用的 `das_experiment_v3.py` XML 提示词只写了通用要求（`"an XML document"` / `"named tags"`），并未指定 `<record>` 结构！
- **`Iteration_01` 清零标准**：
  - [ ] 任何跨模型对比实验，系统提示词、用户模板、训练步数 `T` 与解码超参必须由**同一份公共配置文件驱动**，严禁为单个模型单独手写脚本硬编码一套 `HARD_XML` 提示词；若某模型需要不同训练轮数，必须在正文中显式作为独立消融变量报告，绝不混入同一主表同一口径。

---

### 🟠 暗雷 3：定性样例手工抄写缩写，5 个例子错 4 个（可追溯性硬伤）
- **历史病灶位置**：原论文 Appendix S（`sc_semc_main.tex` 第 1381–1425 行）。
- **具体问题**：手工从结果文件挑例子并为了排版好看人为缩写/改写引号，导致：例 B 少算了 2 个丢失字段（4 个写成 2 个）、例 C 把 `Mistral-7B` 的输出张冠李戴标成了 `Qwen3-8B`、例 D 把模型的尾随英文原话意译改写了、例 E 把未干预的散文源输出（`S_source_no_intervention`）错拷成了干预后输出（`B_das_continuous`）。
- **`Iteration_01` 清零标准**：
  - [ ] `Iteration_01/paper/` 下所有定性案例（Qualitative Examples）与主表数字，必须由 `export_paper_artifacts.py` 从 `Iteration_01/results/*.json` 按 `sample_id` + `condition_key` **逐字原样导出生成 `.tex` 文件**；任何手工修改或与原始 JSON 哈希对不上的情况，构建脚本直接报错退出。

---

### 🟠 暗雷 4：`tectonic` 编译字体静默回退，导致整篇 PDF 章节标题全部丢失粗体
- **历史病灶位置**：[`00_EMNLP2026_Archive/paper_emnlp2026/2357_Low_Rank_Causal_Handles_f.pdf`](../../00_EMNLP2026_Archive/paper_emnlp2026/2357_Low_Rank_Causal_Handles_f.pdf) 及 `sc_semc_main.tex`。
- **具体问题**：老模板中的 `times` 宏包在本地 `tectonic` 环境下找不到粗体 Times 字形，编译器只在 `.log` 里报了字体替换警告而未报错中断，产出的 PDF 所有一级/二级标题全变成了细体字，且正文中 `das`、`sdr`、`cp` 使用了不规范的小写缩写，被 ARR 主编发机密警告并被 `9rus` 与元审重锤。
- **`Iteration_01` 清零标准**：
  - [ ] 新论文模板统一使用最新官方 ACL / COLM 样式宏包（搭配 `newtxtext,newtxmath` 或完整 TeX Live 编译），编译脚本末尾强制检查 `.log` 中无 `Font shape ... undefined` 警告，并用 `pdffonts` + 肉眼双重确认 PDF 嵌入了 `Bold` 字重；
  - [ ] 所有方法与指标缩写统一规范大写（`DAS`、`SDR`、`CP`、`AUROC`），首次出现清晰定义。

---

### 🟠 暗雷 5：OpenReview 投稿表单 `Datasets` 留空 + 双盲期间实名公开库泄露风险
- **历史病灶位置**：原投稿将代码与数据打包进同一个压缩包只传了 `Software`，`Datasets` 留空，导致两名审稿人打出 `Datasets = 1`。
- **`Iteration_01` 清零标准**：
  - [ ] 投稿打包脚本自动产出两个职责分明的独立匿名压缩包：**`Software_Anonymous.zip`**（代码 + 一键复现说明 + 图表到脚本/结果的精确映射清单 `ARTIFACT_MANIFEST.md`）与 **`Datasets_Anonymous.zip`**（完整输入评测集 + 模型生成记录 + 自动裁判与双人盲审裁决 CSV + 数据字典 `README.md`），分别上传对应字段；
  - [ ] **正式提交双盲审稿前 24 小时**，务必将 GitHub 实名仓库 `https://github.com/zhaosanshi/research` 切换为 **Private（私有）**，并检查匿名补充包内无任何个人用户名（`sanshizhao` / `airsanshi` / `zhaosanshi`）、服务器主机名或内网路径。
