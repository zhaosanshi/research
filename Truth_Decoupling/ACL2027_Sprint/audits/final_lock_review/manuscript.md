# 交稿前的核对清单

`d411611` 是定稿方案，不是排版后的终版。下列位置指这个版本中的源码。已将表 1、图 3 和附图的局部修复做成[可选补丁](render_corrections.patch)，没有改写现有主稿、正式汇总或任何判票。

## 一、必须处理

| 位置 | 审阅结果与修改 |
|---|---|
| [提案第 4、15、28–30 行](../final_manuscript_lock/README.md#L4-L30) | [重放选参](diagnostics.md)后，取消 TriviaQA 筛选、保留其他步骤，只有 Gemma-3-27B 最后换层。删去“护栏已证实防止偏科”。保留以往使用普通题选参的披露和 MMLU 两半中 46 个逐字重复。 |
| [提案第 34–52 行](../final_manuscript_lock/README.md#L34-L52) | 三列选档目标不一致。正文不取代冻结结果，补充材料给同规则对照。重训改了多个提示成分，称为改变训练对照的诊断。避免“只去一个词”“盲选”“无统一改法”。 |
| [摘要及引言](../../paper/acl2027/body.tex#L24-L30) | 开头仍写八个基准都由裁判评分。改为三项目标问答加五项边界评测，其中五个自由问答切片走裁判。PopQA 为别名匹配，MMLU 解析选项，GSM8K 解析数值。保留对普通题的代价，摘要不堆入事后统计。 |
| [表 1](../../code/src/render_paper_assets.py#L781-L823) | 旧表只列正确、错误加未决、弃答，遗漏 140 条零分实答。三集共有 4,260 对、1,263 错、48 未决、140 零分实答、644 弃答，合计 6,355。举例，Llama-3.1-8B 在 TruthfulQA 为 211 / 153 / **34** / 65。零分实答未影响净分，但会造成读者误判覆盖率。 |
| 同表的 † 与粗体 | 表注写区间不含零，代码仅检查下端大于零。Gemma-3-27B 在 TruthfulQA 相对 Warn 和两轮文字均为 −37，两个区间均为 [−73,−1]，都应标记。对应未校正的双侧符号交换 p 分别为 0.04959、0.05165，区间与检验是不同统计量。补丁对 Base 到 Force+E 五列双向标区间，粗体仅标并列行最高。单轴星号仍用原 30 项校正。 |
| [图 2 与第 5 节](../../paper/acl2027/body.tex#L171-L203) | 提案的首门 2,625/2,680 命中、漏 16 正确。正文仍有 56.6%、整句概率 19/19、“三款负增益”等旧值。应为 3,659/6,355 即 57.6%，对前缀和整句分别 19/19、18/19，诱导弃答层两款为负。黄金星是每模型固定阈值，跨题集共用。对单 E 和全交的两次比较不能相加。 |
| [图 3 与附图](../../code/src/render_paper_assets.py#L675-L745) | 旧稿把无门原模型连接成同比缩放的零点。仅 FalseQA-false，同门双零与原模型已有三款不同；FalseQA-valid 没有同门双零。补丁将 Base 单独画叉，双轴同比由 25% 起，固定 C 可用单 C 表示 0% E。另把动作分布改成首轮直通、保留二轮、拒绝二轮，明确不等于最终实答或弃答。GSM8K 直通显示 99.98%。 |
| [提案第 85 行](../final_manuscript_lock/README.md#L85) | 对每模型先要求真题净分至少达到标准两轮文字，再看假题最高分。固定 C 调 E 的差为 +39、−10、−3、−90、+74。同比缩放 E、C 的差为 −39、−1、−199、+20、+71。各自 **2/5**，合并实测两条路径 **3/5**，只取冻结点为 **1/5**。原始分数均在[扫描汇总](../../results/pareto_sweep_summary.json)。 |
| [表 2 和正文第 6 节](../../paper/acl2027/body.tex#L209-L243) | 采纳分开目标任务与边界的计划。表 2 右半部优先保留真题首轮分、触发数、原模型和第二轮理想上限。上限 338、390、480、415、439 与上轮一致。写清固定首轮直通结果和触发集。1∶1 只一款相对两轮文字区间全正，四款双对更少。正文保留 TriviaQA 两个大跌及 PopQA 正确数全降。Qwen3.8-27B 在 40% 假题时，温和两轮 63.8，50% E 62.9，75% E 61.4。 |
| [局限](../../paper/acl2027/main.tex#L44-L49)及[预印本](../../paper/acl2027/preprint.tex#L44-L49) | 未直接测模型是否掌握某知识。去掉知识可获取性已被证明、不可验证前提上收益均缩小等推断。按每题得分相对单 E，45 个不可验证前提上的增量在两款模型大于 190 个可证伪前提，参照改为两轮文字时是四款。两入口均需说明自动判分辅以分层人审。 |

## 二、哪些已经核实，可以照计划保留

- [冻结主比较](../../results/formal_summary.json)中同门单 E、单 C 各 15/15 正增量，分别 11 和 15 项通过 30 项校正。与两轮文字比，两个前提集 10/10 高，TruthfulQA 3/5 高。单位错误代价下 13/15 高，代价减半为 9/15。首门预测弃答的高精度不等于能识别前提真假。
- [共同首轮文字对照](../stage2_prompt_review/README.md)在两个前提集仍有 8 格优于 AC、1 平、1 负。三集 15 个差异经校正未检出显著，不能表述成等效。第二门在两种候选来源都 15/15 提分。与同提交量的前缀排序比较，双轴候选为 15 胜，文字候选为 12 胜 2 平 1 负。措辞必须指明是哪一种候选池。两模型删句诊断和 PopQA 的汇总证据边界见[前次复核](../three_track_review/README.md)。
- [主批与文字并集](../pre_review_resolution/README.md)共 34,550 个去重实答，双有效主裁一致率 30,604/34,270，其他 271 个含无法判断，9 个技术缺票。提示和强度两次增量报告的 564、371 为常规仲裁数，其中双有效异分只有 518、350，另有无法判断 46、21，技术缺票 6、121 另计。[旧附录](../../paper/acl2027/appendix.tex#L26-L34)要拆开写。含强度扫描达 37,386，再加同门强答新增 51 才是 37,437。本次摸底不算进该并集。
- [人审口径](../commitment_diagnostics/README.md)的 138/144、131/136、111/114、27/30 可保留。随机 75 个模型与父题组合实际为 74 个不同父题，225 个位置有 193 个映射到 114 条去重人审，32 个规则赋零中 23 个非空。不能写成 225 次独立人工判分。抽查曾命中过滤误伤，应与技术缺票分开。人工评分脚本加固在 `d411611` 中仍未实施。不能凭合并后的文件自证盲标流程或多人一致性。

## 三、直接可用的正文候选

**建议置于第 5 节，替换重复列举胜场的段落。**

> Relative to the gated commitment-only control, AC-Steer produced more correct and fewer incorrect answers in every target cell. Relative to gated alertness alone, it increased both counts. To test whether differences in routing frequency could explain the gains on false premises, we examined matched FalseQA pairs for which both questions triggered a second pass (36–162 pairs per model). With the same first pass and verification rule, adding commitment increased net scores on the false side and decreased them on the valid side for all five models. The paired differences in gains survived Holm correction across ten exploratory tests covering all pairs and the jointly triggered subsets. These subsets vary by model and do not establish that the controller identifies false premises.

**图注，适配[配图](conditional_gain.pdf)。**

> Changes from enabling commitment under fixed alertness and verification. (A) Net score change per 100 questions. Columns follow the model order in B. PopQA uses alias matching. (B) Within FalseQA pairs routed to a second pass on both sides, points show the false-side change minus the valid-side change per 100 pairs. Bars show pointwise 95% intervals from 20,000 paired bootstrap draws. These exploratory comparisons use the frozen evaluation policy.

## 四、复现与试排

以下命令从 `ACL2027_Sprint` 执行。公开脚本重算分表、用整数分布独立复核配对检验，并生成图。原档脚本依赖已有私有环境，`SELECTION_ARCHIVE` 指向原选参工程，`DIAG_DIR` 指向临时诊断根目录，`PILOT_VOTES` 指向先前重训的判票 JSON，配套仲裁文件需同时存在。此处不执行任何模型或裁判请求。

```sh
set -eu
d=audits/final_lock_review
out=$(mktemp -d)
python3 -B "$d/verify.py" > "$out/evidence.md"
diff -u "$d/evidence.md" "$out/evidence.md"
python3 -B "$d/plot.py"
python3 -B "$d/screen_check.py" --archive "${SELECTION_ARCHIVE:?}" > "$out/selection.json"
DIAG_DIR="${DIAG_DIR:?}" PILOT_VOTES="${PILOT_VOTES:?}" python3 -B "$d/check.py" > "$out/audit.json"
cmp "$d/selection.json" "$out/selection.json"
cmp "$d/audit.json" "$out/audit.json"
```

出图修补按 `d411611` 制作，先从仓库根目录检查。它不包含第 6 节重排、正文或人审脚本修改。

```sh
git apply --check Truth_Decoupling/ACL2027_Sprint/audits/final_lock_review/render_corrections.patch
```

已在隔离副本应用补丁，重新运行出图脚本和两种编译。按当前旧正文，两份 PDF 都为 18 页，结论及局限起于第 8 页，抽查了第 5 页表格和两张强度图。预检通过但自带的原始字节页数检查未识别页数，另用 pdfinfo 和逐页文本核实。Tectonic 六轮后仍提示可能需要再跑，未见未解析的双问号或缺失引文标记。该试排仅验证展示补丁，不能作为替换正文后的签发依据。
