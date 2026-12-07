# Iteration_01 / paper

新论文写作与图表总控区（**雨潇主笔演练与定稿主战场**）。

## 交付前五道硬门禁（详见 [`../charter/LEGACY_LANDMINES_CHECKLIST.md`](../charter/LEGACY_LANDMINES_CHECKLIST.md)）
1. **字体与粗体校验**：使用最新 ACL / COLM 官方宏包（配 `newtxtext,newtxmath`），编译后确保无字体回退警告，并用 `pdffonts` 及肉眼确认章节标题 `Bold` 字重正常嵌入；
2. **缩写规范**：全文统一规范大写 `DAS`、`SDR`、`CP`、`AUROC`，首次出现给出清晰定义；
3. **零手抄数字与样例**：所有实验表格与定性输出案例必须由 `../code/paper_export/` 脚本自动导出引入（`\input{generated/...}`），严禁手工抄写或缩写改写模型原话；
4. **摘要精炼**：以核心概念贡献与机制发现开篇，只保留最硬的主实验指标，不堆砌次要百分比；
5. **双包独立归档与匿名隐身**：投稿前生成独立的 `Software_Anonymous.zip` 与 `Datasets_Anonymous.zip`（含完整 `ARTIFACT_MANIFEST.md`），并在提交双盲审稿前将本 GitHub 仓库切换为 `Private`。
