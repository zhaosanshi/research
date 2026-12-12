# 五模型极简方法回放

撰写人 赵磊（GPT 代笔）　｜　2026-12-13　｜　[方法、结果和结论](../2026-12-13_gpt_minimalist_method_review.md)

## 公开数据

- [cells.csv](cells.csv) 每个模型七行。净分、实际作答、确定答对、确定答错、确定零分实答、未决分开。差值列名称为左项减右项，后缀 `_l` 和 `_u` 是配对 95% 区间。
- [totals.json](totals.json) 含题型、模型、单卷、两问均答对的辅助诊断、去掉 Qwen 27B 的结果、读数和比例敏感性。每项 `ci95` 为全单元重抽区间，`unresolved_bounds` 是不同回答的未决按最不利和最有利端点计分的范围，`lower_ci` 是其中最不利端点重抽的区间。胜负平以合并后父题单元为单位。没有题目、原始回答、模型特征或逐题选票。

| 字段 | 含义 |
|---|---|
| x、E、old | 原模型、单 E、老四行法 |
| B、H | 上次审计的纯输入方案、已撤回的复杂方案 |
| joint_e、joint、select | 单读 E 开头、双读取任一提示、仅在两个实答时选内容 |
| joint_question、joint_question2、joint_x | 相同决策表下只看题干、训练题干复制两次、只读原答开头 |
| e_matched、e_match_x | 逐模型逐卷匹配单读采纳数，按题干分或原答开头分排序 |
| joint_matched、match_x、match_e | 同样匹配双读采纳数，分别按题干、原答开头、E 开头排序 |
| question、matched | 只换答案时的题干对照及其同次数版本，后者限送判输入不同的两个实答 |
| e_no_C、e_C | 在单读会补问的题上改为弃答或仅加 C，其余沿用单读 |
| joint_no_C、joint_C | 同一替换在双读上实施 |
| signals | 两位分别为原答和 E 开头是否支持质疑，gain 为该组对老四行减原答的全卷贡献 |
| e_components、source | 单读、双读相对老四行的全卷贡献分解 |
| pairs、pairs_by_model | 按父题对计算两问都确定答对的次数，未决不计为答对 |

## 验证

在本目录执行公开数据及边界测试。依赖 Python 与 NumPy，按相对路径复用[上轮的离散分布卷积](../2026-12-12_r08_audit_evidence/replay.py)。

```sh
python3 -B -m unittest -v
```

完整回放需要只读的私有存档、冻结模型文件及原运行依赖。参数 `TD_ROOT` 指向含三个迭代目录的项目根。前三条均不写结果文件，第三条输出聚合数字。第四条可在独立的本地输出目录执行，生成两张公开表。请勿将任何原始输入一同发布。

```sh
python3 -B archive.py "$TD_ROOT" --check-archive
python3 -B archive.py "$TD_ROOT" --check-features llama3.1-8b
python3 -B archive.py "$TD_ROOT"
python3 -B "$EVIDENCE_DIR/publish.py" < "$LOCAL_AGGREGATE"
```

[archive.py](archive.py) 读取冻结资料，核对代码锁、记录顺序与评分来源，仅在中央处理器上回放前缀。[reader.py](reader.py) 不接收参考答案和分数，拟合读出器并做五折诊断。[analysis.py](analysis.py) 只根据是否作答和读数选择，再取存档评分。[publish.py](publish.py) 精简公开字段。[test_method.py](test_method.py) 含 13 项测试。

实测采用分块版本提取特征，在本地用同一读出与分析代码重算。五个模型全部重新拟合，连续两次对主读数及对照逐题比较，选择符号一致。另对整合脚本执行五模型七套题原始档案校验及 Llama 三条训练样本的特征检查。未按整合脚本的统一批次重新跑五模型全部前缀。数值内核、批次和传递精度差异见主文。复算不会发起生成、付费请求或训练基础模型。

## 变更记录

| 日期 | 变更 | 修改人 |
|---|---|---|
| 2026-12-13 | 发布只读回放、配对区间、分题型结果和测试 | 赵磊（GPT 代笔） |
