# FoldCheck

**蛋白质结构预测质量评估与置信度校准工具** —— 一个轻量、纯 CPU、只依赖 `numpy` 的命令行工具, 用来评估 AlphaFold / ESMFold 等模型输出的预测结构到底有多准 (RMSD / TM-score / GDT-TS / lDDT), 并检验与校准模型自带的置信度分数 pLDDT (可靠性图、ECE、Brier、AUROC, 以及温度标定与等渗回归后处理)。

> 状态: `0.1.0` (alpha)。**暂无 CI**, 也暂无覆盖率报告; 仓库内提供了完整的 `unittest` 测试套件, 可本地一键运行。
>
> 📊 **成果速览**: 打开 [`docs/index.html`](docs/index.html) 可一页看完两张可靠性图与
> 全部实验指标; 也可直接下载 [`docs/showcase.pdf`](docs/showcase.pdf)。
> 这两份都是由 `demo_out/` 与 `real_data/` 中的实际运行产物生成的快照 ——
> 实验数据本身按惯例不入库, 重跑 `examples/run_demo.py` 即可复现。
>
> 📄 **课程论文**: [\docs/paper.pdf\](docs/paper.pdf) —— 基于本项目撰写的课程论文全文,
> 含两张可靠性图、4 张实验数据表与完整结论。

---

## 1. 项目背景与动机

AlphaFold2 与后续的结构预测模型在输出坐标的同时, 会为每个残基给出一个 0-100 的置信度分数 **pLDDT**。实践中最常见的用法是把 pLDDT 当作"可信度阈值": 高于 70 的残基被认为大致可靠, 高于 90 的残基被认为接近实验精度。这个习惯非常方便, 但它隐含了一个**从未被逐次验证过的假设**: pLDDT 的数值本身就是"预测正确的概率"。

这个假设至少在三处会出问题:

1. **pLDDT 是模型自报的**, 它是模型内部距离误差的期望, 而不是对某个具体参考结构、某个具体误差阈值 (例如"偏差 < 2 Å") 的校准概率。同一个 pLDDT 值在不同目标、不同长度、不同模型上的实际正确率可以相差很多。
2. **不同模型的 pLDDT 不可直接横向比较**。它们的尺度、训练目标、输出定义都不同; 直接比较"平均 pLDDT 谁高"并不能说明谁更准。
3. **下游用途对校准的要求不同**。如果只是画图, 排序正确 (AUROC 高) 就够了; 但如果要把 pLDDT 当作打分函数做**选择性预测** (只保留高置信区域再去做对接、突变分析或实验设计), 那么概率的**绝对值**必须可信, 否则给出的"置信区间"是假的。

FoldCheck 的目标就是把这件事变成一行命令: 给定一个预测结构和一个参考结构, 直接给出

* 结构与参考的**相似性** (客观误差);
* pLDDT 作为概率的**校准质量** (主观置信度是否可信);
* 以及**校准后处理** (温度标定、等渗回归) 能带来多少改善, 用 K 折样本外评估来量化。

本项目刻意做得很小: 无深度学习依赖、无网络依赖、无编译依赖, 所有算法都用 `numpy` 从零实现并配有可手算的单元测试, 便于审阅与在论文中引用。

---

## 2. 核心功能

1. **结构相似性指标** (纯 numpy): RMSD (带 Kabsch 最优刚体叠合)、TM-score、GDT-TS、GDT-HA、lDDT、接触图 F1、逐残基偏差。
2. **PDB 读写**: 严格按定宽列位置解析 `ATOM` 记录 (可选 `HETATM`), 并把结构写回列位置合法的 PDB; 直接支持 AlphaFold 系列把 pLDDT 写在 B-factor 列的做法。
3. **置信度校准指标**: 可靠性图 (reliability diagram)、ECE、MCE、Brier score、NLL、AUROC (秩和实现, 正确处理并列)、Average Precision、risk-coverage 曲线与 AURC。
4. **校准后处理**: 单参数**温度标定** (纯 numpy 黄金分割搜索最小化 BCE) 与**等渗回归** (自实现 PAVA), 并给出概率到 logit 的转换工具。
5. **样本外校准评估**: `calibrate_pair` 用 K 折交叉验证 (按残基顺序切分, 不 shuffle) 评估"面对新残基"的校准误差, 避免在自己身上拟合造成的虚高。
6. **零依赖演示与报告**: `python -m foldcheck demo` 用内置合成数据跑通全链路, 输出中文文本报告、JSON 与 (可选) 可靠性图 PNG。

---

## 3. 设计原则

* **纯 CPU**: 所有计算都是 `numpy` 向量化运算, 不需要 GPU。
* **硬依赖只有 numpy**: 其它全部来自标准库 (`argparse` / `dataclasses` / `math` / `json` / `urllib` / `pathlib` / `typing` / `unittest`)。不依赖 Biopython / SciPy / scikit-learn。
* **matplotlib 是可选的**: 只有画可靠性图时才会 `import`, 未安装时优雅降级为"只出文本报告 + 打印一行提示"。
* **无网络即可跑通**: 内置确定性合成数据演示, 真实数据抓取 (`examples/fetch_real.py`) 是可选功能。
* **可审计**: 每个算法都有对应的不变量单元测试 (自比对必须满分、刚体变换必须不改变 lDDT、镜像解必须被排除、PAVA 输出必须单调等), 不依赖任何外部数据集。
* **Python >= 3.9**: 不使用 3.10+ 独有语法, 不使用 `match` 语句。

---

## 4. 安装

需要 Python >= 3.9。

```bash
# 从 GitHub 克隆
git clone https://github.com/anlunyegerer/foldcheck.git
# 或从 Gitee 克隆（国内访问更快）
git clone https://gitee.com/donkzywoo666/foldcheck.git

cd foldcheck

# 方式一: 只装依赖 (硬依赖只有 numpy)
pip install -r requirements.txt

# 方式二: 以可编辑模式安装本项目, 并注册 `foldcheck` 命令
pip install -e .

# 可选: 需要画可靠性图时
pip install -e ".[plot]"
# 或者
pip install matplotlib
```

安装完成后可以用 `foldcheck --help` (方式二) 或 `python -m foldcheck --help` (两种方式都可用)。

---

## 5. 快速开始

### 5.1 零依赖演示脚本

```bash
python examples/run_demo.py
```

运行后会在 `./demo_out/` 下生成合成结构对与报告:

| 文件 | 内容 |
| --- | --- |
| `demo_out/synthetic_ref.pdb` | 合成参考结构 (CA-only) |
| `demo_out/synthetic_pred.pdb` | 合成预测结构 (B-factor 列 = 合成 pLDDT) |
| `demo_out/report.json` | 完整指标 (可 JSON 解析) |
| `demo_out/reliability.png` | 可靠性图 (仅在装了 matplotlib 时生成) |

同时把中文文本报告打印到终端。

### 5.2 命令行演示

```bash
python -m foldcheck demo
# 等价于: foldcheck demo
```

### 5.3 演示输出长什么样

`python examples/run_demo.py` 打印的是两张等宽文本表 (结构相似性指标、置信度校准指标) 加上 K 折校准对比表和可靠性图分箱明细, 末尾固定有一行提示:

```text
【提示】校准后的 ECE (温度标定 / 等渗回归) 需由 calibrate_pair 给出
```

> **关于数值**: 本 README 不列出任何具体指标数值。演示脚本运行在**合成数据**上, 其输出只用于验证工具链路是否跑通, 不代表任何真实模型的性能。请自行运行上面的命令查看实际输出。

---

## 6. 使用说明

### 6.1 `eval` —— 结构相似性 + 原始置信度校准

```bash
foldcheck eval --pred prediction.pdb --ref reference.pdb \
    [--chain-pred A] [--chain-ref A] \
    [--threshold 2.0] [--bins 10] [--json out.json]
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--pred` | 必填 | 预测结构 PDB (pLDDT 在 B-factor 列) |
| `--ref` | 必填 | 参考 (实验) 结构 PDB |
| `--chain-pred` | 无 | 只评估预测结构的该链, 如 `A` |
| `--chain-ref` | 无 | 只评估参考结构的该链, 如 `A` |
| `--threshold` | `2.0` | 把"残基偏差 < 阈值 (Å)"判为正确, 用于生成校准标签 |
| `--bins` | `10` | 可靠性图 / ECE / MCE 的等宽分箱数 |
| `--json` | 无 | 把结果写成 JSON 文件的路径 |

### 6.2 `calib` —— 加上 K 折样本外校准对比

```bash
foldcheck calib --pred prediction.pdb --ref reference.pdb \
    [--chain-pred A] [--chain-ref A] \
    [--bins 10] [--threshold 2.0] [--folds 5] \
    [--json out.json] [--plot reliability.png]
```

`eval` 的全部参数, 外加:

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--folds` | `5` | K 折交叉验证折数 (按残基顺序切分, 不 shuffle); 会被自动截断为 `min(folds, 残基数)` |
| `--plot` | 无 | 可靠性图 PNG 输出路径 (需要可选依赖 matplotlib) |

`calib` 的报告里会额外出现一张 "样本外 (K 折交叉验证) 校准对比" 表: 未标定 ECE、温度标定后 ECE、等渗回归后 ECE, 以及对应的 Brier / NLL 与拟合出的温度 T。

### 6.3 `demo` —— 内置合成数据一键演示

```bash
foldcheck demo [--outdir demo_out] [--seed 0] [--n-residues 120] \
    [--bins 10] [--threshold 2.0] [--folds 5] [--plot out.png]
```

`demo` **不依赖 `examples/` 目录**, 也不访问网络: 它直接在内存里用 `numpy.random.default_rng(seed)` 生成一条 CA-only 的合成主链, 写出 `synthetic_pred.pdb` / `synthetic_ref.pdb`, 然后跑 `calib` 流程并打印报告。

### 6.4 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `1` | 用法错误 (未给子命令) |
| `2` | 输入文件不存在 / 无法读取 / 没有任何 CA 原子 |
| `3` | 两条结构之间没有任何可匹配的 CA 残基 |

### 6.5 在 Python 里当作库使用

```python
from foldcheck.pdb_io import read_pdb
from foldcheck.report import calibrate_pair, format_report, save_json, plot_reliability

prediction = read_pdb("prediction.pdb")
reference = read_pdb("reference.pdb")

result = calibrate_pair(
    prediction, reference,
    chain_pred="A", chain_ref="A",
    error_threshold=2.0, n_bins=10, n_folds=5,
)
print(format_report(result))
save_json(result, "report.json")
plot_reliability(result, "reliability.png")   # 未装 matplotlib 时返回 False
```

---

## 7. 真实数据使用 (可选)

`examples/fetch_real.py` 会从 AlphaFold DB 下载一个 UniProt 条目的预测结构, 再从 RCSB 下载对应的实验结构, 然后调用 `evaluate_pair` / `calibrate_pair` 打印报告。它**只用标准库 `urllib`**, 需要网络:

```bash
python examples/fetch_real.py --uniprot P00533 --pdb-id 1M17 --outdir real_data
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--uniprot` | `P00533` | UniProt 编号 (默认 EGFR) |
| `--pdb-id` | `1M17` | RCSB PDB ID |
| `--outdir` | `real_data` | 下载与输出目录 |
| `--chain-pred` / `--chain-ref` | 无 | 手动指定参与比较的链 |
| `--bins` / `--threshold` / `--folds` | `10` / `2.0` / `5` | 同 `calib` |
| `--no-remap` | 关 | 跳过 DBREF 编号换算 (见下节, 仅供对照) |

### 7.1 编号换算 (DBREF) —— 真实数据最重要的一个坑

AlphaFold DB 输出使用 **UniProt 全长编号**, 而实验结构通常使用**构建体自身的编号**。
两者按残基号直接匹配会整体错位, 而且**不会报错**, 只会给出一组看起来很正常、实际完全
错误的指标。

以 `P00533` + `1M17` 为例: 预测结构 1210 个残基, 实验结构 312 个残基。两者编号区间在
数值上有重叠, 于是直接匹配会"成功"配到 312 个残基, 但实际错开了 24 个残基:

| | 直接匹配 (错) | 按 DBREF 换算 (对) |
| --- | --- | --- |
| RMSD | 22.55 Å | **11.67 Å** |
| TM-score | 0.123 | **0.636** |
| lDDT | 0.231 | **0.884** |
| 接触图 F1 | 0.010 | **0.885** |

脚本默认会读取参考结构的 `DBREF` 记录并把编号换算到 UniProt 空间 (本例偏移 `+24`),
并打印实际使用的偏移量供人工复核。若结构文件里没有 `DBREF`, 会明确提示需要人工对齐。


### 注意事项 (请务必阅读)

* **链对应关系需要人工确认。** 脚本**不做任何序列比对**, 默认取各自的**第一条链**, 并会打印两条结构所有链的 ID 与残基数, 请核对后再采用结果。
* 实验结构常有多条链、缺失残基、异源残基 (HETATM) 与插入码; 这些都会影响可匹配残基数。报告里的 `n_residues` 就是真正参与计算的残基数。
* 若链 ID 或残基编号不一致, 请用 `--chain-pred` / `--chain-ref` 指定, 或先把参考结构重新编号。
* **网络失败不会抛栈**: DNS 解析失败、超时、HTTP 错误都会被捕获, 打印中文提示并返回退出码 `1`。离线时请改用 `python examples/run_demo.py`。

---

## 8. 项目结构

```text
foldcheck/
├── README.md
├── LICENSE                      (MIT)
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── foldcheck/
│   ├── __init__.py
│   ├── __main__.py              (python -m foldcheck 入口)
│   ├── pdb_io.py                (PDB 定宽解析/写出, 残基匹配)
│   ├── metrics.py               (Kabsch / RMSD / TM-score / GDT / lDDT / 接触图)
│   ├── calibration.py           (ECE / Brier / AUROC / AP / AURC / 温度标定 / PAVA)
│   ├── synthetic.py             (确定性合成数据生成器)
│   ├── report.py                (端到端流程, 报告, JSON, 可靠性图)
│   └── cli.py                   (argparse 命令行)
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py          (Kabsch / 自比对不变量 / 刚体不变性 / 手算用例)
│   ├── test_calibration.py      (ECE / AUROC / PAVA / 温度标定)
│   ├── test_pdb_io.py           (列宽 / 往返 / HETATM / 短行)
│   └── test_report.py           (端到端流程 / JSON / CLI)
├── examples/
│   ├── make_demo_data.py        (生成合成 PDB)
│   ├── run_demo.py              (一键演示)
│   └── fetch_real.py            (可选: 抓取 AlphaFold DB + RCSB)
└── docs/
    ├── method.md                (算法原理, 可作论文技术文档)
    └── usage.md                 (面向使用者的详细教程)
```

---

## 9. 评价指标说明

### 9.1 结构相似性

| 指标 | 一句话说明 |
| --- | --- |
| **RMSD** | 最优刚体叠合 (Kabsch) 之后逐残基距离的均方根, 单位 Å; 越小越好, 但对局部错误不敏感 (几个大偏差会被其余好残基摊薄)。 |
| **TM-score** | 用 `d0(L) = 1.24·∛(L-15) - 1.8` 归一化的距离加权相似度, 值域 0-1; 对长度与拓扑更稳健, 一般认为 > 0.5 表示同一折叠。 |
| **GDT-TS** | 在 1/2/4/8 Å 四个阈值下"偏差小于阈值"的残基比例的平均值, 以百分数表示; 是 CASP 的传统指标。 |
| **GDT-HA** | 同 GDT, 但阈值取更严格的 0.5/1/2/4 Å, 用于区分高精度模型。 |
| **lDDT** | **叠合无关**的局部指标: 比较参考结构中 15 Å 内的残基对在预测中的距离是否保持在 0.5/1/2/4 Å 容差内, 逐残基打分 (1/0.75/0.5/0.25) 再平均, 值域 0-1。 |
| **接触图 F1** | 只统计序列间隔 `|i-j| >= 6` 的残基对, 比较 8 Å 内的接触集合, 返回 F1; 与刚体变换无关。 |

### 9.2 置信度校准 (把 pLDDT/100 当概率, 把"偏差 < 阈值"当标签)

| 指标 | 一句话说明 |
| --- | --- |
| **可靠性图** | 把置信度等宽分箱, 画"平均置信度 vs 实际正确率"; 理想校准下点落在 `y = x` 上。 |
| **ECE** | 各箱 `|accuracy - mean_conf|` 按样本数加权的平均; 越小越校准。 |
| **MCE** | 上述偏差的最大值; 对单个"坏箱子"更敏感。 |
| **Brier** | `mean((conf - y)^2)`; 同时惩罚校准误差与分辨力不足。 |
| **NLL** | 负对数似然; 对"自信地错"惩罚极重, 是把 pLDDT 当概率使用时的关键指标。 |
| **AUROC** | 只衡量**排序**质量 (随机取一正一负, 正样本分数更高的概率); 与校准无关, 用秩和公式实现, 并列分数按平均秩处理。 |
| **Average Precision** | PR 曲线下面积 (阶梯法), 在正负样本极不平衡时比 AUROC 更有信息量。 |
| **AURC** | risk-coverage 曲线 (按置信度降序逐点纳入) 的下面积, 用于**选择性预测**分析: 越小说明高置信区域越可靠。 |
| **温度标定** | 单参数后处理 `p = sigmoid(logit / T)`, 用 BCE 拟合 T; `T > 1` 缓解过度自信。 |
| **等渗回归** | 用 PAVA 拟合一个单调不减的映射 `conf -> P(correct)`, 更灵活但更容易过拟合。 |

### 9.3 本工具的简化假设 (引用结果时请一并说明)

1. **TM-score 不做序列无关的比对搜索。** 本实现按**残基一一对应**计算 `TM-score = (1/L_ref)·Σ 1/(1 + (d_i/d0)²)`, 不做 TM-align 那样基于动态规划的序列无关比对与迭代扩展, 也**不**取正反两个方向的较大值 (只按 `pred → ref` 单向计算)。当预测与参考的残基编号已经对齐、长度一致时, 定义与官方一致; 存在插入/缺失时本实现的结果会**低于或等于**官方实现。
2. **GDT 只做一次全局叠合。** 官方 GDT 程序会对每个阈值重新做最优子集叠合, 因此本实现的数值通常略低。
3. **lDDT 基于传入的原子。** 本工具的 PDB 读写与端到端流程默认使用 **CA 原子** (CA-lDDT)。lDDT 本身对全原子输入同样适用, 传入什么原子就按什么原子算距离, 容差定义不变。
4. **评价对象是"一一对应的残基"。** 配对键是 `(chain, resseq, icode)`, 两边都必须有 CA 原子; 不做序列比对, 不做结构比对 (structural alignment)。链 ID 或残基编号不一致时必须先处理。
5. **校准评估用 K 折样本外。** 温度 T 与等渗阶梯都是拟合出来的参数, 因此 `calibrate_pair` 用 K 折交叉验证 (按残基顺序切分, 不 shuffle) 评估留出折上的校准误差。注意切分是**按序列顺序分块**而不是随机切分: 相邻残基误差高度相关, 随机切分会造成信息泄漏。
6. **"正确"的标签定义是工程约定。** 默认把"逐残基偏差 < 2 Å"视为正确, 可用 `--threshold` 调整; 这不是任何官方标准, 换阈值会改变 ECE/Brier/NLL 的绝对值 (AUROC/AP 通常更稳健)。
7. **只支持 PDB, 不支持 mmCIF。** 也不处理多模型 (MODEL/ENDMDL) 与对称操作。
8. **指标缺失约定为 `None` / 报告里的 `--`。** 残基数少于 3、配对为空、或某个指标在退化构型下无定义时, 报告不会编造数值。

---

## 10. 运行测试

```bash
python -m unittest discover -s tests -t .
```

测试全部使用标准库 `unittest`, 不联网、不需要任何外部数据文件, 主要验证以下不变量:

* Kabsch: 自比对 RMSD = 0; 施加随机旋转 + 平移后 RMSD ≈ 0; **镜像不被接受** (验证行列式修正生效); `N = 0` 抛 `ValueError`; 一个 3 点的手算用例。
* `tm_score(P, P) == 1.0`、`gdt_ts(P, P) == 100.0`、`gdt_ha(P, P) == 100.0`、`lddt(P, P) == 1.0`、`rmsd(P, P) == 0.0`。
* `lddt` 对刚体变换不变。
* 完美校准数据的 ECE < 1e-9; 完全错位 (conf 全 0.9, 准确率 0.1) 的 ECE ≈ 0.8。
* PAVA 输出单调不减; 单调递减的输入被全局池化为常数。
* 温度标定能从按 `sigmoid(logit / T_true)` 采样的标签中恢复出 `T_true` (宽松容差)。
* `auroc` 对完美排序返回 1.0, 完全反向返回 0.0, 常数分数返回 0.5。
* PDB 写出再读回往返一致; 手写夹具的列位置在测试内被逐列断言。
* 空输入、单元素输入、短行、`HETATM`、缺失残基重叠等边界都不崩。

---

## 11. 局限性

诚实地说, 本工具目前有以下局限:

1. **合成数据不代表真实性能。** `demo` / `run_demo.py` 用的是合成主链, 其中的数字只反映"代码跑通了", 不能用于评价任何真实模型。
2. **未与官方实现做过大规模一致性比对。** TM-score / GDT / lDDT 都是按公开定义独立实现的, 单元测试验证的是**数学不变量**, 而不是"与官方二进制在数千个结构上逐位一致"。若要把数值写进论文, 建议在少量结构上与官方程序交叉验证。
3. **只支持 PDB, 不支持 mmCIF。** 目前 (2026 年) 大量新结构以 mmCIF 发布; 需要先转换格式。
4. **不做结构比对 (structural alignment) 与序列比对。** 残基对应关系完全由 `(chain, resseq, icode)` 决定, 域交换、重复序列、编号不同的同源结构都会导致配对失败或指标偏低。
5. **校准分析只做逐残基的二分类视角。** 没有建模残基间的空间相关, 也没有做结构层面的校准 (例如"预测的 TM-score 是否校准")。
6. **`AURC` 未做长度归一化。** 不同长度的结构之间不应直接比较 AURC 的绝对值。
7. **没有 CI、没有打包发布。** 目前只在本地以源码 / 可编辑安装方式使用。

---

## 12. 许可证

本项目采用 [MIT License](LICENSE) 发布。

```text
Copyright (c) 2026 Baozhijie
```

---

## 13. 引用 / 致谢

本工具实现的算法来自以下工作, 使用 FoldCheck 时建议一并引用:

* **Kabsch 1976** —— W. Kabsch, *A solution for the best rotation to relate two sets of vectors*, Acta Cryst. A 32, 922-923. (最小 RMSD 刚体叠合; 本工具的行列式修正即用于排除镜像解)
* **Zhang & Skolnick 2004** —— Y. Zhang, J. Skolnick, *Scoring function for automated assessment of protein structure template quality*, Proteins 57, 702-710. (TM-score 与 `d0` 公式)
* **Zemla 2003** —— A. Zemla, *LGA: a method for finding 3D similarities in protein structures*, Nucleic Acids Research 31, 3370-3374. (GDT-TS / GDT-HA)
* **Mariani 2013** —— V. Mariani, M. Biasini, A. Barbato, T. Schwede, *lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests*, Bioinformatics 29, 2724-2730. (lDDT)
* **Guo et al. 2017** —— C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, *On Calibration of Modern Neural Networks*, ICML 2017. (温度标定; ECE)
* **Jumper et al. 2021** —— J. Jumper et al., *Highly accurate protein structure prediction with AlphaFold*, Nature 596, 583-589. (pLDDT 的来源)

致谢: 本工具的合成数据生成器参考了真实 Cα 主链的局部刚性与"埋藏残基 pLDDT 更高"这一经验观察来构造数据, 但生成过程完全由几何与随机数决定, 与任何真实模型无关。
