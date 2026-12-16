# 复核 863e89c 的运行说明

撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[结论](../2026-12-17_acr_gpt_report.md)　[逐模型结果](../2026-12-17_acr_gpt_tables.md)　[独立条件清单](../2026-12-17_acr_gpt_conditions.md)

## 只用公开文件

从 `Truth_Decoupling` 目录运行。使用 Python 3.10 或更高版本并开启默认断言。脚本核对 863e89c 表中净分、原始留域分母、分类器偏置、复算的开关、重复生成、两种单 C、同题净分差、未决极值和各方案严格胜出格数。

```bash
set -eu
D=Iteration_03/discussion/work_queue/2026-12-17_acr_gpt_evidence
python3 -B "$D/tables.py" | diff - "${D%_evidence}_tables.md"
```

## 汇总键

| 键 | 含义 |
|---|---|
| `x / x0` | 863e89c 同判原答 / 重新组批后的原答 |
| `p / u / f` | 原一倍 / 原插值 / 原满档的归档结果 |
| `p2 / u2` | 重新执行前两种方法，逐题核验 |
| `full` | 满档，校准和推理均按前四个词元有分歧筛选 |
| `pool` | 保持原插值的在线标尺，按与在线一致的合并方差重建校准特征 |
| `w / md` | 三域投影到本层学习方向 / 三域投影到本层提示均值差方向 |
| `wb / mb` | 只将原来预计实答的分支换成上述两种标尺，按未变的原答弃答开关作存档回放 |
| `_e / _c / _mask` | 仅 E / 独立单 C / 保留原启动位置的单 C |
| `_skipB` | 原答愿意回答时完全不采用 E，另一分支原样保留 |
| `single` | 此前 9911377 用同一方向和间距、所有题都写一倍的单 E |
| `k4` | 留域表原口径，满档且校准不筛前缀分歧 |

`results.json` 的 `arms` 包含每种方法的逐项对比。`vs_best` 为相对独立版两单项中更强者的增量。`interaction` 用固定开关单 C 计算联合减单 E 减单 C 加本批原答。`domains.json` 的 `fivefold` 针对冻结上游的读出器，`domain_results` 含留出各域时的正确排除数和分母，`same_prefix` 为固定词元的复核。

## 在原始存档环境重新运行

原环境使用迭代一权重、数据和代码。需要保留原始路径布局及历轮的私有题单、激活缓存、生成和裁判记录。设 `SOURCE`、`PREV`、`R2`、`REV`、`R3`、`BN`、`FT`、`ACR` 分别为 53ac171、480d19b、a4e76a7、193ebe2、9911377、6a908ca、e276629、863e89c 的私有记录目录。`PREV/code` 需含 judge.py 和 audit.py。`ACR` 下为原生成和校准脚本及结果。`ANCHORS` 指向保存 `sealed_cal_{k4,pure1x,unitnat}_模型.npz` 的目录。原来满档的特征缓存和逐题结果是留域重建的依据。公开提交本身没有足够的原始数据来重建逐题判票。

模型标识依次为 `llama3.1-8b`、`qwen3.5-9b`、`qwen3.8-27b`、`gemma3-12b`、`gemma3-27b`。在每个模型原先的 Python 环境运行，指定单张可见卡，先设 `MODEL`、`GPU` 和独立私有工作目录 `OUT`。使用新目录，避免沿用中断前的其他方案缓存。下列命令按模型执行。

```bash
set -eu
umask 077
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 SEL_NO_PAY=1 CUDA_VISIBLE_DEVICES="$GPU"
args=(--model "$MODEL" --source "$SOURCE" --prev "$PREV" --acr "$ACR" --anchors "$ANCHORS" --r2 "$R2" --out "$OUT")
python3 -B "$D/trial.py" "${args[@]}" --smoke
python3 -B "$D/trial.py" "${args[@]}" --modes w md pool full pure1x unitnat --folds
python3 -B "$D/single.py" "${args[@]}"
python3 -B "$D/fixed_prefix.py" "${args[@]}"
```

[trial.py](trial.py) 重建同提示的三域标尺，逐折只取两个域标定，再对所有校准题重采 E 的反应。原答反应不受剂量影响，校验后复用。[generator.py](generator.py) 从原脚本的生成函数派生，显式传入加载的模型、标尺和校准文件，保留开关及批次，新增分歧满档与试探状态记录。[single.py](single.py) 跑相同批次的零写入、三套弃答分支的单 E 和单 C。固定开关单 C 在没有开 C 的行使用本批原答。原插值、满档等只改实答分支的方法，在实答行原本就只写 E 或完全不写，直接复用对应生成。弃答行共用同一单 E 对照。脚本逐条核对共用前提。[fixed_prefix.py](fixed_prefix.py) 在相同词元下重新采反应。上述都是独立对照，单个候选在做决定时没有看到另一份完整回答。

所有模型完成后进行复算。

```bash
export CUDA_VISIBLE_DEVICES=""
python3 -B "$D/overlap.py" --source "$SOURCE" --acr "$ACR" --out "$OUT"
python3 -B "$D/domains.py" --anchors "$ANCHORS" --acr "$ACR" --out "$OUT"
common=(--source "$SOURCE" --prev "$PREV" --r2 "$R2" --rev "$REV" --r3 "$R3" --bn "$BN" --ft "$FT" --acr "$ACR" --out "$OUT")
python3 -B "$D/ballots.py" "${common[@]}"
python3 -B "$D/ballots.py" "${common[@]}" --export > "$OUT/private.json"
python3 -B - "$OUT" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
rows={f.name.removesuffix('_scales.json'):json.loads(f.read_bytes()) for f in p.glob('*_scales.json')}
assert len(rows)==5
(p/'scales.json').write_text(json.dumps(rows))
PY
python3 -B "$D/analysis.py" "$OUT" > "$OUT/results.json"
```

[ballots.py](ballots.py) 默认不发请求。本次复核的新增票独立保存为 `additional_votes.json`，优先复用。只有获授权重新补判开发题时才设 `SEL_NO_PAY=0` 并加 `--send`，可用 `--models` 与 `--limit` 先做少量测试。出口脚本要求所有记录齐全，无未覆盖的实答。私有文件不提交。正式留出卷仅按归一化题面做交集核验，未生成、未判分。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 补齐公开汇总核验与原始环境复核命令 | 赵磊（GPT 代笔） |
