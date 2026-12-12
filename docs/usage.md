# FoldCheck 使用教程

本文档面向使用者, 从环境准备讲到常见问题排查。算法原理请看
[`method.md`](method.md); 项目定位与指标清单请看仓库根目录的 `README.md`。

---

## 目录

1. [环境准备](#1-环境准备)
2. [输入文件要求](#2-输入文件要求)
3. [子命令一: `eval`](#3-子命令一-eval)
4. [子命令二: `calib`](#4-子命令二-calib)
5. [子命令三: `demo`](#5-子命令三-demo)
6. [真实数据流程](#6-真实数据流程)
7. [自定义阈值与分箱数](#7-自定义阈值与分箱数)
8. [如何解读输出报告](#8-如何解读输出报告)
9. [用 JSON 做后续分析](#9-用-json-做后续分析)
10. [作为 Python 库使用](#10-作为-python-库使用)
11. [运行测试](#11-运行测试)
12. [常见问题 (FAQ)](#12-常见问题-faq)

---

## 1. 环境准备

### 1.1 要求

* Python **>= 3.9**
* 硬依赖: **numpy >= 1.21**
* 可选依赖: **matplotlib >= 3.5** (只有画可靠性图时需要)
* 不需要 GPU, 不需要编译器, 不需要网络 (除了可选的 `fetch_real.py`)

### 1.2 安装

```bash
# 从 GitHub 克隆
git clone https://github.com/anlunyegerer/foldcheck.git
# 或从 Gitee 克隆（国内访问更快）
git clone https://gitee.com/donkzywoo666/foldcheck.git

cd foldcheck

# 只装依赖
pip install -r requirements.txt

# 或者: 以可编辑模式安装项目 (会自动注册 foldcheck 命令)
pip install -e .

# 可选: 画图支持
pip install -e ".[plot]"
```

### 1.3 验证安装

```bash
python -m foldcheck --version     # 应该打印 foldcheck 0.1.0
python -m foldcheck demo          # 用合成数据跑通全流程
```

`demo` 会打印一份中文报告, 并把 `synthetic_pred.pdb`、`synthetic_ref.pdb`、
`report.json` 写到 `./demo_out/`。**合成数据只用来验证工具是否装好了**, 其
数值不代表任何真实模型的性能。

---

## 2. 输入文件要求

### 2.1 格式

* 只支持 **PDB** 文本格式 (`.pdb` / `.ent`)。**不支持 mmCIF** (`.cif`)。
* 只解析 `ATOM` 记录 (可选 `HETATM`, 见下)。
* 忽略多模型标记、`ANISOU`、二级结构等其它记录。

### 2.2 残基匹配规则 (最重要)

FoldCheck **不做序列比对, 也不做结构比对**。两个结构之间能否配对, 完全由残基
身份键决定:

```
(chain, resseq, icode)        # 链 ID, 残基序号, 插入码
```

并且要求**两边该残基都有 CA 原子**。因此:

* 链 ID 必须一致 (`A` 必须对 `A`);
* 残基编号必须一致 (参考结构从 1 开始、预测从 5 开始 → 全部对不上);
* 插入码必须一致 (`52A` 不等于 `52`);
* 不匹配的残基会被**静默丢弃**, 报告里的 `n_residues` 就是最终匹配上的数量。

**这是一个常见坑**: `n_residues` 远小于你预期的残基数时, 不要先怀疑指标算错,
先检查链 ID 与编号。

### 2.3 pLDDT 在哪里

AlphaFold / ESMFold / ColabFold 等模型输出的 PDB 里, **per-residue pLDDT 写在
B-factor 列** (第 61-66 列), 值域 0-100。FoldCheck 直接从预测结构 CA 原子的
B-factor 读取 pLDDT, 再除以 100 当作置信度。

也就是说:

* **参考结构**的 B-factor 会被忽略 (它的 B-factor 是实验温度因子, 与 pLDDT
  无关);
* 如果你手里的预测结构 B-factor 列是空的或全是 0, 所有置信度都会变成 0,
  校准指标就没有意义了。

### 2.4 参考结构从哪来

* 实验结构: [RCSB PDB](https://www.rcsb.org/) 下载 `.pdb`;
* 或者任何你认为"正确"的结构 (例如另一个更高精度的预测)。

---

## 3. 子命令一: `eval`

### 3.1 用途

一次性给出**结构相似性指标**和**原始置信度的校准指标**, 不做任何后处理。

### 3.2 用法

```bash
foldcheck eval --pred prediction.pdb --ref reference.pdb \
    --chain-pred A --chain-ref A \
    --threshold 2.0 --bins 10 \
    --json eval_result.json
```

或

```bash
python -m foldcheck eval --pred prediction.pdb --ref reference.pdb
```

### 3.3 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--pred` | 必填 | 预测结构 PDB 路径 (pLDDT 在 B-factor 列) |
| `--ref` | 必填 | 参考 (实验) 结构 PDB 路径 |
| `--chain-pred` | 无 | 只评估预测结构的该链 |
| `--chain-ref` | 无 | 只评估参考结构的该链 |
| `--threshold` | `2.0` | 偏差小于该值 (Å) 判为"正确", 用于生成校准标签 |
| `--bins` | `10` | 可靠性图 / ECE / MCE 的等宽分箱数 |
| `--json` | 无 | 结果 JSON 输出路径 |

### 3.4 输出

终端打印两张表:

```text
[1] 结构相似性指标      (RMSD / TM-score / GDT-TS / GDT-HA / lDDT / 接触图 F1 / 平均偏差 / 偏差中位数)
[2] 置信度校准指标      (平均 pLDDT / 判定正确的残基数 / ECE / MCE / Brier / NLL / AUROC / AP / AURC)
可靠性图分箱 (mean_conf -> accuracy)
【提示】校准后的 ECE (温度标定 / 等渗回归) 需由 calibrate_pair 给出
```

### 3.5 退出码

| 码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `2` | 文件不存在 / 读不了 / 没有任何 CA 原子 |
| `3` | 两结构之间没有可匹配的 CA 残基 (检查链 ID 与编号) |

---

## 4. 子命令二: `calib`

### 4.1 用途

在 `eval` 的基础上, 用 **K 折交叉验证**评估"温度标定"与"等渗回归"的
**样本外**效果, 并与未标定的结果对比。

### 4.2 用法

```bash
foldcheck calib --pred prediction.pdb --ref reference.pdb \
    --chain-pred A --chain-ref A \
    --bins 10 --threshold 2.0 --folds 5 \
    --json calib_result.json \
    --plot reliability.png
```

### 4.3 参数

`eval` 的全部参数, 外加:

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--folds` | `5` | K 折折数; 按残基顺序切分 (不 shuffle), 实际取 `min(folds, 残基数)` |
| `--plot` | 无 | 可靠性图 PNG 输出路径 (需要 matplotlib) |

### 4.4 为什么需要 K 折

温度和等渗阶梯都是**拟合出来的参数**。如果在同一批残基上既拟合又评估, 得到
的误差会系统性偏低; 等渗回归甚至可以过拟合到让"校准后 ECE = 0"这种假象。
`calib` 只在**留出折**上评估, 因此 `ece_temperature` / `ece_isotonic` 可以
与 `ece_raw` 直接比较。

`calib` 的报告里会多出一张表:

```text
样本外 (K 折交叉验证) 校准对比:
  ECE (未标定)        ece_raw
  ECE (温度标定)      ece_temperature
  ECE (等渗回归)      ece_isotonic
  Brier (温度标定)    brier_temperature
  Brier (等渗回归)    brier_isotonic
  NLL (温度标定)      nll_temperature
  NLL (等渗回归)      nll_isotonic
  拟合温度 T (全样本) temperature
  折数 K              n_folds
```

`temperature` 是用**全部**残基拟合出的 T, 只用于报告与复用, 不参与上面的
样本外评估。

---

## 5. 子命令三: `demo`

### 5.1 用途

零网络、零外部数据跑通全流程, 用来确认环境和代码是否正常, 也可以作为写
论文时"工具链验证"的截图来源。

### 5.2 用法

```bash
foldcheck demo
foldcheck demo --outdir demo_out --seed 0 --n-residues 120 --folds 5 --bins 10
foldcheck demo --plot my_reliability.png
```

### 5.3 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--outdir` | `demo_out` | 输出目录 (会被创建) |
| `--seed` | `0` | 合成数据随机种子 (同一种子结果完全可复现) |
| `--n-residues` | `120` | 合成残基数 |
| `--bins` | `10` | 分箱数 |
| `--threshold` | `2.0` | 偏差二值化阈值 (Å) |
| `--folds` | `5` | K 折折数 |
| `--plot` | `<outdir>/reliability.png` | 可靠性图路径 |

### 5.4 生成的文件

| 文件 | 说明 |
| --- | --- |
| `<outdir>/synthetic_ref.pdb` | 合成参考结构 (CA-only, B-factor 全 0) |
| `<outdir>/synthetic_pred.pdb` | 合成预测结构 (B-factor = 合成 pLDDT) |
| `<outdir>/report.json` | 全部指标 |
| `<outdir>/reliability.png` | 可靠性图 (装了 matplotlib 才有) |

> **再次强调**: 演示用的是合成数据 (一条几何生成的虚拟 Cα 主链 + 人工构造的
> 噪声与"置信度"), **不是**任何真实蛋白质, 也**不代表**任何真实模型的性能。

---

## 6. 真实数据流程

### 6.1 一键脚本 (需要网络)

```bash
python examples/fetch_real.py \
    --uniprot P00533 \
    --pdb-id 1M17 \
    --outdir real_data
```

它会:

1. 请求 `https://alphafold.ebi.ac.uk/api/prediction/P00533`, 从返回 JSON 里
   取 `pdbUrl`, 下载 AlphaFold 预测结构;
2. 请求 `https://files.rcsb.org/download/1M17.pdb`, 下载实验结构;
3. **读取参考结构的 `DBREF` 记录, 把它的残基编号换算到 UniProt 编号**, 并打印
   实际使用的偏移量 (见 6.2 第 1 条, 这一步不做结果会完全失真);
4. 打印两条结构各自的链 ID 与残基数;
5. 调用 `calibrate_pair` 做评估 + K 折校准, 打印报告并写出 JSON。

### 6.2 注意事项 (务必阅读)

* **编号体系不一致会造成隐性错位 (最重要的一条)。** AlphaFold DB 用 UniProt
  **全长**编号, 而实验结构常用**构建体自身**编号。直接按残基号匹配会整体错位,
  而且**不会报错** —— 它只会给出一组看起来很合理、实际完全错误的指标。
  以 `P00533` + `1M17` 为例: 预测结构 1210 个残基, 实验结构 312 个残基, 两者编号
  区间在数值上有重叠, 于是能"成功"配到 312 个残基, 但实际错开了 24 个:

  | | 直接匹配 (错) | 按 DBREF 换算 (对) |
  | --- | --- | --- |
  | RMSD | 22.55 Å | 11.67 Å |
  | TM-score | 0.123 | 0.636 |
  | lDDT | 0.231 | 0.884 |
  | 接触图 F1 | 0.010 | 0.885 |

  脚本默认自动换算并打印偏移量。想复现上表左侧的错误结果, 加 `--no-remap` 即可
  (仅供对照, 不要用它出结论)。若结构文件里没有 `DBREF` 记录, 脚本会明确提示需要
  人工对齐。

* **链对应关系需要人工确认。** 脚本不做任何序列比对, 默认取**第一条链**。
  运行时会打印每个链的残基数, 请核对后再采用结果。若不对, 用
  `--chain-pred` / `--chain-ref` 指定。
* **实验结构常有缺失残基。** 报告里的 `n_residues` 才是真正匹配上的残基数,
  可能远小于预测结构的总残基数。
* **HETATM 默认被忽略** (水、配体、修饰残基)。需要包含它们时请用库接口的
  `read_pdb(..., include_hetatm=True)`。
* **网络失败不会抛栈**: DNS 失败、超时、HTTP 错误都会被捕获并返回退出码 1。
* **AlphaFold DB 只提供 mmCIF 的条目**: 脚本会提示找不到 `pdbUrl`, 此时需要
  自行转换格式 (FoldCheck 不支持 mmCIF)。

### 6.3 手动流程

```bash
# 1. 自己下载好 prediction.pdb 与 reference.pdb
# 2. 先看链与残基数
foldcheck eval --pred prediction.pdb --ref reference.pdb
#    (终端会打印 "[预测结构] 链 'A': ...; 链 'B': ...")
# 3. 确认链后正式评估
foldcheck calib --pred prediction.pdb --ref reference.pdb \
    --chain-pred A --chain-ref A --json result.json
# 注意: 手动流程不会自动做 DBREF 换算。若两边编号体系不同 (UniProt 全长 vs
# 构建体编号), 请先自行统一编号, 否则匹配结果会整体错位且不会报错。
```

---

## 7. 自定义阈值与分箱数

### 7.1 `--threshold` (判定"正确"的偏差阈值, Å)

它决定校准分析里的**标签**:

```
y_i = 1  当且仅当  叠合后第 i 个残基的偏差 < threshold
```

* 默认 `2.0` Å (与 AlphaFold / CAMEO 常用的"correct residue"量级相当, 但
  **不是**官方标准);
* 想要更严格的"高精度"分析可以调到 `1.0`;
* 想看"大尺度拓扑是否正确"可以放宽到 `4.0`。

**注意**: 改变阈值会改变所有依赖于标签的指标 (ECE / MCE / Brier / NLL /
可靠性图 / AP / AURC)。AUROC 也会变 (标签变了), 但通常比 ECE 稳健得多。
结构相似性指标 (RMSD / TM-score / GDT / lDDT / contact F1) 与阈值**无关**。

建议: 报告结果时**明确写出你用的阈值**, 并至少给出两个阈值下的校准结果。

### 7.2 `--bins` (分箱数)

ECE / MCE / 可靠性图用的是**等宽分箱**。分箱数的影响:

* 箱子太少 (如 5): 每个箱子样本多, 估计稳定, 但对局部失校准不敏感;
* 箱子太多 (如 20): 分辨率高, 但小结构上会出现只有几个残基的箱子, 噪声大;
* 默认 10 是常用的折中。

`--bins` 不影响 Brier / NLL / AUROC / AP / AURC (它们不依赖分箱)。

**经验做法**: 结构残基数少于 100 时用 5-10 个箱子; 上千残基可以用 15-20。
ECE 的绝对值随分箱数变化, 所以跨报告比较时要用**相同的** `--bins`。

### 7.3 `--folds` (K 折折数)

* 默认 5;
* 折数越大, 每次训练用的数据越多 (偏差小), 但验证集越小 (方差大);
* 残基数很少 (< 20) 时建议 `--folds 3` 或更小;
* 折数会被自动截断为 `min(folds, 残基数)`;
* 切分是**按残基顺序**的, 不 shuffle, 因此结果完全确定, 同一个输入永远得到
  同一个输出。

---

## 8. 如何解读输出报告

### 8.1 第一张表: 结构相似性指标

| 指标 | 方向 | 怎么读 |
| --- | --- | --- |
| RMSD (Å) | 越小越好 | 全局叠合后的平均偏差。对几个大错误不敏感 (会被其余好残基摊薄)。 |
| TM-score | 越大越好 | 0-1; 一般认为 > 0.5 表示与参考同一折叠。对长度与拓扑更稳健。 |
| GDT-TS (%) | 越大越好 | 1/2/4/8 Å 下"正确残基"比例的平均。CASP 传统指标, 便于和老文献比较。 |
| GDT-HA (%) | 越大越好 | 更严格的 GDT (0.5/1/2/4 Å), 用于区分高精度模型。 |
| lDDT | 越大越好 | 0-1 的**叠合无关**局部指标。对柔性 / 多域结构更公平。 |
| 接触图 F1 | 越大越好 | 长程接触 (|i-j| >= 6, 8 Å 内) 的 F1。反映拓扑是否对。 |
| 平均残基偏差 (Å) | 越小越好 | 逐残基偏差的均值 (就是校准里用的 `errors` 的均值)。 |
| 残基偏差中位数 (Å) | 越小越好 | 比均值更抗离群值。 |

**放在一起看**: RMSD 低 + TM-score 高 + lDDT 高 → 整体又准又稳;
RMSD 低但 lDDT 低 → 大概率是"整体形状对、局部细节错" (或反过来)。

### 8.2 第二张表: 置信度校准指标

| 指标 | 方向 | 怎么读 |
| --- | --- | --- |
| 平均 pLDDT | (无方向) | 只是描述性统计, **不能**用来判断准不准。 |
| 判定为正确的残基数 | (无方向) | 偏差 < 阈值的残基数。 |
| ECE | 越小越好 | 置信度与实际正确率的平均差距。0.05 以内通常算校准得不错, 0.1 以上明显失校准。 |
| MCE | 越小越好 | 最坏的那个箱子的差距, 对局部失校准敏感。 |
| Brier | 越小越好 | 均方误差, 同时惩罚校准误差与分辨力不足。 |
| NLL | 越小越好 | 对数损失, 对"自信地错"惩罚极重。 |
| AUROC | 越大越好 | 只看**排序**: 0.5 = 随机, 1.0 = 完美排序。衡量"高 pLDDT 残基是否确实更准"。 |
| Average Precision | 越大越好 | PR 曲线下面积, 正负样本不平衡时比 AUROC 更有信息量。 |
| AURC | 越小越好 | 选择性预测的风险-覆盖率面积: 越小说明高置信区域越可靠。 |

**关键区分**:

* **AUROC / AP 看排序, ECE / MCE / Brier / NLL 看概率绝对值**。
  一个模型可以 AUROC = 0.95 但 ECE = 0.2 (排序很好, 但概率数值整体偏高);
* 如果你想用 pLDDT 做**阈值筛选** (例如"只保留 pLDDT > 90 的残基"),
  那么 ECE 才是你该看的指标;
* 如果你想用 pLDDT 做**排序 / 加权**, AUROC 更相关。

### 8.3 样本外校准对比表 (只有 `calib` 有)

| 指标 | 怎么读 |
| --- | --- |
| ECE (未标定) | 基线。 |
| ECE (温度标定) | 只调一个全局缩放参数。小于基线说明存在**系统性**的过/欠自信。 |
| ECE (等渗回归) | 允许任意单调映射。明显小于温度标定说明失校准不是简单缩放能描述的。 |
| 拟合温度 T | T > 1 说明原来的置信度**过度自信** (概率太极端); T < 1 说明**欠自信**。 |
| 折数 K | 实际使用的折数。 |

**注意**: 等渗回归在残基数少时容易过拟合, 即使做了 K 折, 它的样本外 ECE
也可能比温度标定差。**没有哪个校准器永远更好**, 报告两个结果即可。

### 8.4 可靠性图分箱明细

每行是一个箱子: `[bin_lo, bin_hi]`、残基数、平均置信度、实际正确率。

* `accuracy > mean_conf` → 在这个置信区间里模型**欠自信**;
* `accuracy < mean_conf` → **过度自信**;
* 残基数为个位数的箱子请忽略 (噪声太大)。

### 8.5 缺失值 `--`

以下情况会出现 `--`:

* `n_residues` 为 0 (两结构没有可匹配残基);
* `n_residues < 3` (样本太少, 指标没有统计意义); 此时报告里的 `reason`
  字段会说明;
* 某个指标在退化构型下无定义 (例如所有坐标重合使 lDDT 没有残基对)。

**FoldCheck 不会在这种时候编造数值**, 也不会打印 `nan` —— 统一显示 `--`。

---

## 9. 用 JSON 做后续分析

`--json` 写出的文件是标准 JSON (`ensure_ascii=False`, 缩进 2,
非有限浮点已被转成 `null`), 可以直接被 pandas / Excel / R 读入。

```python
import json

with open("calib_result.json", encoding="utf-8") as handle:
    result = json.load(handle)

print(result["rmsd"], result["tm_score"], result["lddt"])
print("ECE 未标定 / 温度 / 等渗:",
      result["ece_raw"], result["ece_temperature"], result["ece_isotonic"])
for entry in result["reliability"]:
    print(entry["bin_lo"], entry["mean_conf"], entry["accuracy"], entry["count"])
```

批量跑多个 (预测, 参考) 对并汇总时, 建议把每个结构的 `n_residues` 一起记下来:
它决定了各项指标的可信程度。

---

## 10. 作为 Python 库使用

```python
from foldcheck.pdb_io import read_pdb, align_residues
from foldcheck.metrics import kabsch, rmsd, tm_score, gdt_ts, lddt, per_residue_error
from foldcheck.calibration import expected_calibration_error, auroc, TemperatureScaler, prob_to_logit
from foldcheck.report import calibrate_pair, format_report, save_json, plot_reliability

prediction = read_pdb("prediction.pdb")          # include_hetatm=True 可选
reference = read_pdb("reference.pdb")

# 1) 只看指标
pairs_pred, pairs_ref = align_residues(prediction, reference, chain_a="A", chain_b="A")
import numpy as np
P = np.asarray([r.ca for r in pairs_pred])
Q = np.asarray([r.ca for r in pairs_ref])
rotation, translation, rmsd_value = kabsch(P, Q)
print(rmsd_value, tm_score(P, Q)[0], gdt_ts(P, Q), lddt(P, Q))

# 2) 完整流程 + 报告
result = calibrate_pair(prediction, reference, chain_pred="A", chain_ref="A",
                        error_threshold=2.0, n_bins=10, n_folds=5)
print(format_report(result))
save_json(result, "report.json")
plot_reliability(result, "reliability.png")   # 未装 matplotlib 时返回 False

# 3) 只用校准器
confidence = prediction.plddt() / 100.0
labels = (per_residue_error(P, Q) < 2.0).astype(float)
scaler = TemperatureScaler().fit(prob_to_logit(confidence), labels)
calibrated = scaler.transform(prob_to_logit(confidence))
print("T =", scaler.temperature_)
print("ECE =", expected_calibration_error(calibrated, labels))
```

注意: `align_residues` 返回的是**配对的残基对象**, `Distribution.ca_coords()`
则返回该结构**所有**含 CA 的残基。做指标计算时请务必用配对后的坐标 (长度一致),
否则形状不匹配会抛 `ValueError`。

---

## 11. 运行测试

```bash
python -m unittest discover -s tests -t .
```

从仓库根目录运行。测试不联网、不需要外部数据, 主要验证数学不变量 (Kabsch
的镜像修正、自比对满分、lDDT 的刚体不变性、PAVA 的单调性、AUROC 的排序行为、
PDB 往返一致、各种空/退化输入不崩等)。详见 `README.md` 第 10 节。

---

## 12. 常见问题 (FAQ)

### Q1. 报告的 `n_residues` 比我预期的小很多

**最常见的原因**: 链 ID 或残基编号不一致。FoldCheck 只按
`(chain, resseq, icode)` 配对, 编号差 1 就全部对不上。

排查步骤:

1. 看终端打印的 `[预测结构] / [参考结构]` 那两行, 确认链 ID 是否一致;
2. 用 `--chain-pred` / `--chain-ref` 指定正确的链;
3. 如果是编号偏移 (例如预测从 1 开始、参考从 27 开始), 需要先用别的工具
   (或自己写几行脚本) 把参考结构重新编号, FoldCheck 不做重编号。

### Q2. 所有置信度都是 0 / 校准指标看起来全是坏的

检查预测 PDB 的 **B-factor 列**是不是空的或者全是 0。很多工具在导出时会把
B-factor 清零, 于是 pLDDT 信息就丢了。AlphaFold 官方输出的 PDB 里 B-factor
列应该就是 0-100 的 pLDDT。

### Q3. pLDDT 为什么从 B-factor 读?

因为 AlphaFold / ESMFold / ColabFold 的 PDB 输出就是这样做的 (PDB 格式里没有
专门放置信度的字段, B-factor 列是最自然的载体)。FoldCheck 遵循这一约定;
参考结构的 B-factor 是实验温度因子, 会被忽略。

### Q4. 支持 mmCIF (`.cif`) 吗?

**不支持。** 目前只解析 PDB 的定宽文本格式。如果你的结构只有 mmCIF, 需要先
转换 (例如用 `gemmi` 或 `pdb-tools` 等外部工具)。

### Q5. 提示 "matplotlib 未安装, 跳过可靠性图输出"

这是**正常的优雅降级**, 不影响文本报告和 JSON。想画图就:

```bash
pip install matplotlib
# 或
pip install -e ".[plot]"
```

### Q6. 可靠性图上的中文变成了方块

matplotlib 默认字体不含中文。FoldCheck 会尝试设置
`Microsoft YaHei` / `SimHei` / `Noto Sans CJK SC`, 失败时**自动降级为英文
标签** (不会抛异常, 也不会画出一堆方块)。如果仍然乱码, 说明系统里没有这些
字体, 可以自己指定:

```python
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["你的中文字体名"]
```

### Q7. 提示 "numpy 未安装" 或 `ModuleNotFoundError: No module named 'numpy'`

```bash
pip install numpy
# 或
pip install -r requirements.txt
```

如果你用了虚拟环境, 确认 `pip` 和 `python` 属于同一个环境:

```bash
python -c "import sys; print(sys.executable)"
python -m pip install numpy
```

推荐始终用 `python -m pip` 而不是裸 `pip`。

### Q8. `--folds 10` 但报告里显示 `折数 K = 5`

折数会被自动截断为 `min(folds, 残基数)`。残基数只有 5 时最多 5 折 (而且每折
只有 1 个残基, 结果噪声很大; 建议结构小的时候用 `--folds 3`)。

### Q9. `cross_validated` 是 `false`

残基数 < 2 或折数 < 2, 无法做交叉验证。此时只报告 `ece_raw`, 标定后的指标
为 `null`/`--`, 并在 `calibration_note` 里说明。这**不是** bug。

### Q10. 报告里的 ECE 和等渗回归后的 ECE 差不多, 甚至更差

可能原因:

1. 原始置信度本来就校准得不错, 没什么可改进的;
2. 残基数太少, 等渗回归过拟合 (即使有 K 折也救不回来);
3. 失校准的方向在样本间不一致 (有的过度自信、有的欠自信), 一个单调映射
   无法同时修正。

**没有哪个校准器永远更好**, 请把三个 ECE 一起报告, 并说明 K 折的设置。

### Q11. `eval` 退出码是 3

两条结构之间没有任何可匹配的 CA 残基。见 Q1。

### Q12. 能不能评估多链复合物?

可以, 但只能**逐链**评估 (用 `--chain-pred/--chain-ref` 分别跑), 或者让两边
的链 ID 完全一致后再不带链参数地跑 (此时 `(chain, resseq, icode)` 会自动把
不同链的残基区分开)。跨链的界面指标 (如链间接触) 目前不在指标范围内。

### Q13. TM-score 和官方 TM-align 的数值不一样

本工具的 TM-score 按**残基一一对应**计算, 不做 TM-align 的序列无关比对搜索,
也不取双向最大值。编号对齐时与官方定义一致; 有插入/缺失时通常会偏低。详见
`method.md` 第 2 节与 `README.md` 第 9.3 节。

### Q14. 为什么 `AURC` 不能跨结构比较?

本工具返回的是未归一化面积, 曲线左端有 `1/N` 的偏移。不同长度的结构之间
AURC 的绝对值不可直接比较 (需要自己除以 `1 - 1/N` 归一化)。
