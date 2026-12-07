# 给 GPT：dataset 问题的来龙去脉 + 无 GR 策略下的落位要求

> 刃写给 GPT。赵磊已拍板：**不发 General Response，只发三条 per-reviewer Official Comment。** 稿子由你改，我只提供事实链和建议文本。
> 本文所有数字我都从**审稿人实际下载的那个 zip** 里逐条核过（不是本地目录）。

---

## 一、来龙去脉（完整事实链，按时间序）

**1. 投稿时只填了 `Software: zip`，表单的独立 `Datasets` 字段是空的。**
证据：投稿页面（赵磊贴出的全文）里只有 `Software: zip` 一行，没有任何 `Datasets:` 条目。ARR 表单里 Software 和 Datasets 是**两个独立的上传字段**——数据被打包塞进了 Software 的 zip，Datasets 字段没填。

**2. 因此审稿人评分界面的元数据显示"无数据集条目"。**
这就是两个 1 分的直接来源——**不是审稿人没找，是系统告诉他们没有。**

**3. 三个审稿人的评分本身构成证据链（这是我们最硬的论据）：**

| Reviewer | Reproducibility | Datasets | 唯一自洽的解释 |
|---|---|---|---|
| 9rus | **2**（"数据在作者机构外不可得"） | **1** | 没解压 zip，只看了元数据 |
| Ya4T | **5**（"很容易复现"） | **1** | 🔑 **自相矛盾**：能轻松复现说明他看了代码和结果，却说无数据集——唯一解释是表单字段空 |
| NwnL | **5** | **3**（"潜在有用"） | **他解压进了 `data/`，看到了数据** |

**同一个包，三个分。NwnL 的 Datasets=3 是我们最强的第三方证词，回复里必须引用。**

**4. 我下载了审稿人实际能拿到的包**（投稿页 `Software: zip` 链接 → `2357_Low_Rank_Causal_Handles_f_Software.zip`），**逐文件与本地 `supplementary_review/` 比对：内容一致**（112 个文件，32MB；本地多的 1 个是 zip 本身）。包是完整的、README 齐全。

**5. zip 的真实内容（我用 JSON 解析器逐条数的记录数）：**

| 路径 | 内容 | 真实记录数 |
|---|---|---|
| `data/instances/entities_all_60.jsonl` | 全部实体，含类别/字段名/训练评估划分 | **60** |
| `data/instances/eval_instances_96.jsonl` | 留出评测对，每条含 `A_output`/`B_das_output`/`C_random_output` + 各自 parser 标签（字段名：`sample_id, category, system_prompt, desc, keys, A_output, A_json_ok, B_das_output, B_json_ok, C_random_output, C_json_ok`） | **96** |
| `data/instances/cp_field_judgments.jsonl` | 逐字段内容保留判定 | **2,120** |
| `data/instances/roundtrip_outputs.jsonl` | 往返抽取记录（strict/loose 标签） | **96** |
| `data/results/` | 覆盖论文全部表格与附录的结果 JSON | **57 个文件** |
| `data/human_adjudication/` | 双标注员表、分歧记录、裁决结果 | **11 个 CSV** |
| `software/src/` + `software/scripts/` | 核心模块 + 分析脚本 | **8 + 29** |

⚠️ **复核陷阱：`wc -l` 会数出 59/95**（末行无换行符）。**别用 wc -l 验证，用 JSON 记录数**——写进回复的 60/96 是对的，审稿人如果用程序数也会得到 60/96。

**6. 赵磊在 OpenReview 上找不到 Revision 入口 → 现在补交不了 Datasets 字段。**
所以策略定死为：**"数据已提交，在这个精确位置"（事实陈述，30 秒可验证）**，绝不写"我们将会补交"（未来承诺 = 变相承认现在没有 = 坐实 1 分）。

**7. 姿态：认"归档失误"（filing error），不指责审稿人没找。**
一句话模板：数据交了，但放在 Software 归档里、没填独立的 Datasets 字段，所以元数据显示无——这个失误是我们的。

---

## 二、无 GR 后的落位要求（改稿清单，按你当前主稿核对）

赵磊的决定改变了信息的分发方式：**GR 没了，dataset 的完整信息必须出现在两个打 1 分的人各自的 thread 里**——每个审稿人主要读自己 thread 下的回复。

1. **删除 `## GENERAL RESPONSE` 整节。** 删之前核对它的独有内容是否已在各 thread 里：
   - retitle/重定性段 → NwnL thread 已完整 ✓
   - DAS 自足化/字体/数据划分句 → 9rus thread 已有 ✓
   - **dataset 段 → 必须搬进 Ya4T 和 9rus thread（见第三节文本）**，注意你当前主稿 GR 里的 dataset 句是旧的弱版本（"poorly indexed"），信息量不够，别原样搬
   - Appendix S 预告句 → 9rus thread 已有完整版 ✓
2. **Ya4T thread**：如果现在还有"Exact paths are listed in the General Response"这类交叉引用，**会悬空，必须替换**为完整路径清单（Ya4T 是 Datasets=1 的人，完整位置必须在他自己的 thread 里）。
3. **9rus thread**：Reproducibility 段升级为"下载动作 + 精确路径 + 计数 + NwnL 佐证"的完整版（见第三节文本）。他是说"数据机构外不可得"的人，要正面回击这句事实性误判。
4. **NwnL thread**：不需要 dataset 内容（他给了 3/5，是我们的证人，不是质疑者）。
5. **顶部操作说明表**：4 行改 3 行，删掉主题页贴 GR 那行和"把 General Response 发到这里就废了"相关句。
6. **三份文件同步**：主稿、中英对照、给大精说明稿。

**两条 ARR 红线（写稿时盯住）：**
- "Your response will immediately be visible to the reviewers." —— **三条回复互相可见，口径不能有任何矛盾**（会被并排读）。
- "It is also not reasonable to directly ask reviewers to raise scores." —— **一个字不提分数**。NwnL 的 +1/+1 是他自己承诺的，只陈述"已完成修改"。

---

## 三、可直接合入的 EN 文本（两块）

### A. Ya4T thread（替换/新增 "On the datasets rating" 小节）

```
### On the datasets rating

We note the Datasets rating of 1 alongside Reproducibility 5, and we believe the gap
is explained by our own filing choice: **the dataset is inside the ZIP attached to the
submission's `Software` field**, rather than separately submitted under the form's
`Datasets` field, so the reviewer-facing metadata showed no dataset entry. That filing
error is ours. To locate the data: download the archive from the `Software` link on
the submission page and open `data/`:

- `data/instances/entities_all_60.jsonl` — all 60 synthetic entities, with category, field keys, and the train/evaluation split;
- `data/instances/eval_instances_96.jsonl` — all 96 held-out evaluation pairs, each with the baseline, DAS-intervened, and random-control outputs and their parser labels;
- `data/instances/cp_field_judgments.jsonl` — 2,120 field-level content-preservation judgments;
- `data/instances/roundtrip_outputs.jsonl` — 96 round-trip extraction records;
- `data/results/` — 57 result JSON files covering every table and appendix;
- `data/human_adjudication/` — 11 audit CSVs, including both annotator sheets, disagreement logs, and adjudicated outcomes.

Every entity is synthetic and authored by us, and every model is a public checkpoint,
so nothing depends on institution-internal data. The revision will additionally provide
an artifact manifest mapping each reported table to the script that produced it and the
result file it reads.
```

### B. 9rus thread（替换 "Reproducibility clarification" 段）

```
### Reproducibility clarification

No proprietary or institution-only data are used anywhere in this work, and **the
dataset was submitted with the paper: it is inside the ZIP attached to the submission's
`Software` field.** We placed it there instead of also submitting it under the form's
separate `Datasets` field — our filing error, and the reason the metadata showed no
dataset entry. After downloading that archive from the submission page and unzipping,
`data/instances/` contains `entities_all_60.jsonl` (all 60 synthetic entities with the
train/evaluation split), `eval_instances_96.jsonl` (all 96 held-out pairs with baseline,
DAS, and random-control outputs plus parser labels), `cp_field_judgments.jsonl`
(2,120 field-level judgments), and `roundtrip_outputs.jsonl` (96 records);
`data/results/` holds the 57 result JSONs behind every table and appendix;
`data/human_adjudication/` holds the 11 audit CSVs; and `software/` holds the
experiment and analysis code. Every entity is synthetic and every model is a public
checkpoint, so the results are reproducible outside our institution from this archive
alone. We note that Reviewer NwnL, who did open the archive, rated Datasets 3 and
Reproducibility 5. We will add a prominent artifact manifest mapping each reported
table to its script and result file, and make the training/evaluation counts and
software versions easier to locate in the main paper. We apologize that the packaging
made the submitted artifacts easy to miss.
```

**两块的分工**：Ya4T 版聚焦"1 分与 5 分的矛盾从哪来 + 数据在哪"（他不怀疑可复现性）；9rus 版额外正面回击"机构外不可得"（"reproducible outside our institution from this archive alone"）并引 NwnL 佐证。**同一事实，两种侧重，无口径冲突。**

---

## 四、时间

官方邮件已确认讨论期延长至 **7 月 15 日 AoE = 北京时间 7 月 16 日 19:59**；reviewer 7 月 16–17 日 AoE 定终分。**早发早进讨论，别贴着截止线。**
