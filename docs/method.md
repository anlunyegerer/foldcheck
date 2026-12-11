# FoldCheck 方法文档 (算法原理)

本文档描述 FoldCheck 中各指标的**精确定义与实现方式**, 写成可直接被论文
技术章节引用的形式。所有公式都用纯文本 / LaTeX 记法给出, 不依赖任何实验
数值。凡需要"实测数字"才能填写的表格, 一律留空并标注"**(该表由
`examples/run_demo.py` 输出后填入)**"。

记号约定
--------
* 预测结构 (prediction) 的坐标矩阵记作 ``P``, 参考结构 (reference) 的坐标
  矩阵记作 ``Q``; 两者都是 ``(N, 3)`` 的 ``float64`` 数组, 且 ``P[i]`` 与
  ``Q[i]`` 对应**同一个残基**。
* 端到端流程中, ``P`` / ``Q`` 取**逐残基 CA 原子**坐标; 配对键为
  ``(chain, resseq, icode)``, 且两边都必须存在 CA 原子。
* 除非特别说明, 距离单位都是 Å。
* ``n`` 或 ``N`` 表示参与计算的残基对数, ``L`` 表示序列 / 对齐长度。

---

## 1. Kabsch 最优刚体叠合

### 1.1 问题

给定一一对应的两组点 ``P``、``Q``, 求旋转矩阵 ``R`` (``3x3``, 正交且
``det R = +1``) 与平移向量 ``t`` (``3``), 使

```
E(R, t) = (1/N) * Σ_i || R p_i + t - q_i ||²
```

最小。等价地写成 ``P R^T + t ≈ Q`` (本工具的 :func:`foldcheck.metrics.kabsch`
采用后一种"行向量"约定, 返回的 ``R`` 满足 ``P @ R.T + t ≈ Q``)。

### 1.2 推导

**第一步: 平移的最优解。** 对 ``t`` 求导并令其为零:

```
∂E/∂t = (2/N) * Σ_i (R p_i + t - q_i) = 0
  =>  t = q̄ - R p̄
```

其中 ``p̄ = (1/N) Σ p_i``, ``q̄ = (1/N) Σ q_i`` 是两组点的质心。也就是说
**最优平移永远等于"把两边的质心对齐"**。

**第二步: 去质心。** 令 ``P₀ = P - p̄``, ``Q₀ = Q - q̄``。把 ``t = q̄ - R p̄``
代回目标函数, 交叉项互相抵消, 得到只与 ``R`` 有关的问题:

```
min_R || P₀ R^T - Q₀ ||_F²  =  min_R ( ||P₀||_F² + ||Q₀||_F² - 2 tr(R^T H) )
```

其中协方差矩阵

```
H = P₀^T Q₀          (3x3)
```

因此最大化 ``tr(R^T H)`` 即可。

**第三步: SVD。** 令 ``H = U S V^T`` (``S`` 为奇异值对角阵, 非负递减)。
对任意正交矩阵 ``R`` 有

```
tr(R^T H) = tr(R^T U S V^T) = tr(V^T R^T U S) = tr(Z S),   Z = V^T R^T U
```

``Z`` 也是正交矩阵, 其元素满足 ``|Z_ii| <= 1``, 于是

```
tr(Z S) = Σ_i Z_ii S_i <= Σ_i S_i
```

等号在 ``Z = I`` 时成立, 即 ``R = V diag(1, 1, 1) U^T``。

**第四步: 行列式修正 (关键)。** 上面得到的 ``Z = I`` 只在允许**反射**的
正交群里可达到。如果 ``det(V U^T) = -1``, 那么 ``R = V U^T`` 是一个镜像
变换 (improper rotation), 它会把手性相反的结构也叠合得"完美", 从而虚高
所有相似性指标。正确的做法是限制 ``det R = +1``, 此时最优点为

```
d = sign( det(V^T U^T) )        # 注意 V = Vt.T, U = U
R = V^T diag(1, 1, d) U^T
t = q̄ - R p̄
```

其中 ``U, S, Vt = svd(H)`` 是 numpy 的返回顺序 (``Vt = V^T``), 因此:

```
d = sign( det( Vt.T @ U.T ) )
R = Vt.T @ diag([1, 1, d]) @ U.T
t = q̄ - R p̄
```

这正是 :func:`foldcheck.metrics.kabsch` 的实现。行列式修正的效果由单元测试
直接验证: 把结构沿一个轴取反 (镜像) 后再做叠合, 得到的 RMSD 必须**明显大于
0**; 若省略修正, 该测试会得到接近 0 的 RMSD 而失败。

**第五步: RMSD。**

```
RMSD = sqrt( (1/N) * Σ_i || R p_i + t - q_i ||² )
```

### 1.3 实现细节与边界

* 质心除法始终是除以 ``N >= 1``, 不会除零。
* ``N < 3`` 时旋转矩阵不唯一 (点集不满秩), 但 SVD 仍然有定义, 叠合 RMSD
  仍然正确: ``N = 1`` 时 RMSD 恒为 0, ``N = 2`` 时最优旋转把两点连线对齐,
  剩余的偏差来自键长差。
* ``N = 0`` 抛 ``ValueError`` (无定义)。
* 输入必须是 ``(N, 3)``; 形状不一致 (或第二维不是 3) 抛 ``ValueError``。

---

## 2. TM-score

### 2.1 定义 (Zhang & Skolnick 2004)

```
TM-score = max over alignment of  (1 / L_ref) * Σ_i 1 / (1 + (d_i / d0)²)
```

其中 ``d_i`` 是叠合后第 ``i`` 个残基对的欧氏距离, ``L_ref`` 是参考结构的
长度, ``d0`` 是长度归一化因子:

```
d0(L) = 1.24 * cbrt(L - 15) - 1.8
d0    = max( d0(L), 0.5 )            # 下夹到 0.5 Å
```

``L = 15`` 时公式给出 ``-1.8``; ``L < 15`` 时 ``cbrt`` 的自变量为负
(实立方根为负), 因此必须用 ``max(·, 0.5)`` 兜底, 否则会出现负的 ``d0``
导致分数被放大到 > 1。

### 2.2 本实现的三点简化 (必须说明)

1. **不做序列无关的比对搜索。** TM-align 用动态规划 (Needleman-Wunsch 变体
   加迭代扩展) 寻找最优残基对应关系; 本工具按**残基一一对应**直接求和,
   即把 ``max over alignment`` 退化为"给定对齐"。当预测与参考的编号已对齐、
   长度一致时与官方定义一致; 存在插入/缺失时会**低于或等于**官方结果。
2. **只按单向 ``P -> Q`` 计算**, 不取正反两次的较大值。官方程序在长度差异
   较大时会算两个方向并取大者; 本工具刻意保持单方向, 使数值可解释、可复现。
3. **``L_ref`` 恒取对齐长度 ``N``** (即参与配对的残基数), 不做长度选择逻辑。

### 2.3 不变量

自比对时 ``d_i ≡ 0``, 每一项都是 ``1 / (1 + 0) = 1``, 和为 ``N``, 于是

```
TM-score(P, P) = N / N = 1.0     (浮点意义下精确相等)
```

---

## 3. GDT-TS 与 GDT-HA

### 3.1 定义 (Zemla 2003)

GDT (Global Distance Test) 衡量"在某个距离阈值 ``c`` 下, 有多少比例的残基
能被叠合到偏差小于 ``c``":

```
GDT(c) = (1/N) * #{ i : || R p_i + t - q_i || < c }
```

* **GDT-TS** 取 ``c ∈ {1, 2, 4, 8}`` Å:

```
GDT-TS = 100 * (1/4) * Σ_{c ∈ {1,2,4,8}} GDT(c)          [百分数]
```

* **GDT-HA** 取更严格的 ``c ∈ {0.5, 1, 2, 4}`` Å:

```
GDT-HA = 100 * (1/4) * Σ_{c ∈ {0.5,1,2,4}} GDT(c)        [百分数]
```

注意判断是**严格小于** ``c``。

### 3.2 本实现的简化

本工具先用 Kabsch **做一次全局叠合**, 再在所有阈值上复用同一个 ``R, t``。
官方 GDT 程序会对每个阈值重新搜索"最优残基子集"并重新叠合, 因此本实现的
数值通常略低 (本工具偏向保守)。

### 3.3 不变量

自比对时所有偏差为 0, 每个阈值下比例都是 1, 于是 ``GDT-TS = GDT-HA = 100.0``。

---

## 4. lDDT

### 4.1 定义 (Mariani et al. 2013)

lDDT 是**叠合无关** (superposition-free) 的局部指标: 它只比较结构**内部**
的成对距离, 而刚体变换不改变内部距离。因此 lDDT **不需要也不能**先做全局
叠合 (做了也不会改变结果, 只是浪费计算)。

对参考结构中每个残基 ``i``, 定义它的邻居集合

```
N_i = { j : |i - j| >= 1  and  d_ref(i, j) < cutoff }        (默认 cutoff = 15 Å)
```

对每一对 ``(i, j) ∈ N_i``, 计算预测与参考的距离差 ``δ_ij = | d_pred(i,j) - d_ref(i,j) |``,
并按容差打分:

```
                 ⎧ 1.00   δ < 0.5
                 ⎪ 0.75   0.5 <= δ < 1.0
  s(δ) =         ⎨ 0.50   1.0 <= δ < 2.0
                 ⎪ 0.25   2.0 <= δ < 4.0
                 ⎩ 0.00   δ >= 4.0
```

残基 ``i`` 的局部得分是它参与的所有对的平均:

```
lDDT_i = (1 / |N_i|) * Σ_{j ∈ N_i} s(δ_ij)          (|N_i| > 0)
```

最终

```
lDDT = (1 / |{ i : |N_i| > 0 }|) * Σ_{i : |N_i| > 0} lDDT_i
```

即**没有任何邻居对的残基被跳过** (既不计入分子也不计入分母), 这是标准做法。

### 4.2 实现细节

* 本工具的端到端流程使用 **CA 原子** (即 CA-lDDT)。lDDT 本身对全原子输入
  同样适用: 传入什么原子就按什么原子算距离, 容差定义不变。
* ``N < 2`` 时不存在任何残基对, lDDT 无定义, 返回 ``float('nan')``; 报告层
  会跳过它 (显示为 ``--``)。
* 所有残基都没有邻居 (例如全部坐标重合) 时同样返回 ``nan``。
* 实现上先算参考与预测的距离矩阵, 用掩码 ``(d_ref < cutoff) & (i != j)``
  取邻居, 再对每个残基按行求均值; 完全是 ``numpy`` 向量化运算。

### 4.3 不变量

* ``lDDT(P, P) = 1.0`` (所有 ``δ ≡ 0``, 每对都是满分)。
* 对任意刚体变换 ``T``, ``lDDT(T(P), Q) = lDDT(P, Q)``, 也等于
  ``lDDT(T(P), T(Q))``。单元测试用显式构造的旋转矩阵验证这一点。

---

## 5. 接触图 F1

对结构 ``X`` 定义接触集合 (只保留序列上足够远的残基对):

```
C_X = { (i, j) : |i - j| >= min_sep  and  d_X(i, j) < cutoff }        (默认 min_sep = 6, cutoff = 8 Å)
```

与参考比较得到

```
precision = |C_P ∩ C_Q| / |C_P|
recall    = |C_P ∩ C_Q| / |C_Q|
F1        = 2 * precision * recall / (precision + recall)
```

若 ``C_P ∪ C_Q`` 为空 (两边都没有满足条件的接触), ``F1`` 无定义, 本工具约定
返回 ``0.0`` 并由调用方结合 ``n_residues`` 判断该值是否可用。

接触图与刚体变换无关, 因此**不做叠合**。

---

## 6. 置信度校准指标

### 6.1 问题设定

把每个配对残基看成一个二分类样本:

* **置信度** ``conf_i = pLDDT_i / 100 ∈ [0, 1]`` (AlphaFold 系列把 pLDDT
  写在 PDB 的 B-factor 列, 值域 0-100, 见 `docs/usage.md` 的常见问题一节);
* **标签** ``y_i = 1`` 当且仅当该残基的叠合后偏差 ``< τ`` (默认 ``τ = 2 Å``)。

**理想校准** 的定义是

```
P( y = 1 | conf = p ) = p        对几乎所有 p ∈ [0, 1]
```

### 6.2 可靠性图与 ECE / MCE

把 ``[0, 1]`` 等宽分成 ``B`` 个箱子 (第 ``b`` 个覆盖 ``[b/B, (b+1)/B]``, 最后
一箱右端闭合, 保证 ``conf = 1`` 不被丢弃), 第 ``b`` 箱的样本数为 ``n_b``,
并定义

```
conf_b = (1/n_b) Σ_{i ∈ b} conf_i          (平均置信度)
acc_b  = (1/n_b) Σ_{i ∈ b} y_i             (实际正确率)
```

* **ECE** (Expected Calibration Error):

```
ECE = Σ_{b : n_b > 0} (n_b / N) * | acc_b - conf_b |
```

* **MCE** (Maximum Calibration Error):

```
MCE = max_{b : n_b > 0} | acc_b - conf_b |
```

**空箱必须被跳过** (否则会出现 ``0/0``)。``acc_b > conf_b`` 表示**欠自信**,
``acc_b < conf_b`` 表示**过度自信**。

### 6.3 Brier 与 NLL

```
Brier = (1/N) Σ_i (conf_i - y_i)²
NLL   = -(1/N) Σ_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ] ,   p_i = clip(conf_i, 1e-12, 1 - 1e-12)
```

Brier 同时包含校准误差与分辨力; NLL 对"自信地错"的惩罚随 ``p → 0`` 发散,
是把置信度当概率使用 (例如做选择性预测) 时最关键的指标。

### 6.4 AUROC (秩和 / Mann-Whitney U 实现)

定义

```
AUROC = (1 / (n_pos * n_neg)) * Σ_{i ∈ pos} Σ_{j ∈ neg} [ 1(s_i > s_j) + 0.5 * 1(s_i = s_j) ]
```

用秩和公式等价计算 (不依赖 scikit-learn):

```
r_i     = 第 i 个样本的平均秩 (并列分数共享平均秩, 秩从 1 开始)
U1      = Σ_{i ∈ pos} r_i - n_pos (n_pos + 1) / 2
AUROC   = U1 / (n_pos * n_neg)
```

* **并列处理**: 先用稳定排序, 再把"值相同"的连续区间赋成该区间的平均秩。
* **标签只有一类** (``n_pos = 0`` 或 ``n_neg = 0``): AUROC 无定义, 本工具
  约定返回 ``0.5``; 调用方应结合样本量判断该值是否可用。
* 分数全为常数时, 所有秩并列, 公式恰好给出 ``0.5``。
* 空输入返回 ``nan``。

### 6.5 Average Precision

按分数降序排序, 逐样本累加。每当遇到一个正样本, 就结算一次当前的 precision:

```
AP = (1 / n_pos) * Σ_{i : y_(i) = 1} precision@i
```

其中 ``precision@i = (#前 i 个中的正样本) / i``。这等价于对 PR 曲线做左端点
阶梯积分。若没有正样本, 约定返回 ``0.0``; 空输入返回 ``nan``。

### 6.6 risk-coverage 曲线与 AURC

把残基按置信度**降序**排列, 依次保留前 ``k`` 个 (``k = 1..N``):

```
coverage(k) = k / N
risk(k)     = 1 - (1/k) Σ_{i <= k} y_(i)              (保留部分的错误率)
```

```
AURC = ∫ risk d(coverage)          (对离散点用梯形积分)
```

AURC 越小说明"高置信区域确实更可靠", 它是**选择性预测** (selective prediction)
的标准评估方式。本实现返回**未归一化**的面积 (值域 ``[0, 1]``); 因为曲线
左端有 ``1/N`` 的偏移, 不同长度的结构之间不应直接比较该绝对值。

---

## 7. 校准后处理

### 7.1 概率转 logit

pLDDT 是概率, 而温度标定作用在 logit 上, 因此需要

```
logit(p) = log( p / (1 - p) )        p 先夹到 [eps, 1 - eps]   (默认 eps = 1e-6)
```

### 7.2 温度标定 (Guo et al. 2017)

引入单参数 ``T > 0``:

```
p_calibrated = sigmoid( logit / T ) = 1 / (1 + exp(-logit / T))
```

``T > 1`` 把概率往 0.5 拉 (缓解过度自信), ``T < 1`` 把概率推离 0.5
(缓解欠自信)。参数通过最小化二分类交叉熵拟合:

```
T* = argmin_T  -(1/N) Σ_i [ y_i log σ(z_i / T) + (1 - y_i) log(1 - σ(z_i / T)) ]
```

本工具用**纯 numpy 的一维黄金分割搜索**在 ``log T ∈ [-3, 3]`` (即
``T ∈ [0.0498, 20.09]``) 上求解, 迭代上限 200 次, 不依赖 SciPy。

黄金分割搜索的更新规则 (最小化 ``f``, 初始 ``[a, b]``, ``φ = (√5-1)/2 ≈ 0.618``):

```
c = b - φ (b - a) ,  d = a + φ (b - a)
若 f(c) < f(d):  b ← d, d ← c, c ← b - φ (b - a)
否则:            a ← c, c ← d, d ← a + φ (b - a)
```

``f`` 是单峰函数时该过程线性收敛 (每轮区间缩短到 ``φ ≈ 0.618`` 倍)。由于
BCE 关于 ``log T`` 并不严格单峰, 本实现只在有正有负样本时执行搜索, 标签只有
一类时直接保持 ``T = 1`` (此时最优 T 不存在或不唯一)。

### 7.3 等渗回归 (PAVA)

目标: 找一个**单调不减**的函数 ``g: [0,1] → [0,1]`` 最小化

```
Σ_i ( g(conf_i) - y_i )²        约束:  g 单调不减
```

这是带序约束的最小二乘问题, 用 **PAVA** (Pool Adjacent Violators Algorithm)
求解:

1. 按 ``conf`` 升序排序; 相同 ``conf`` 的样本先聚合成一个块, 块的值是该块
   标签的**加权平均** (权重 = 样本数);
2. 从左到右扫描: 若"当前块的均值 < 前一个块的均值", 则违反单调性, 把两块
   合并为一个块, 新值仍是标签的**加权平均**;
3. 重复第 2 步 (新块可能继续违反与前一块的单调性, 因此需要回退检查), 直到
   所有相邻块满足"左 ≤ 右"。得到的块序列就是一个单调不减的阶梯函数;
4. 预测时用 ``np.interp`` 在该阶梯上做线性插值; 查询点落在拟合区间之外时
   ``np.interp`` 返回端点值 (即钳位到 ``y_[0]`` 或 ``y_[-1]``), 这正是校准
   场景想要的边界行为。

**为什么加权**: 相同置信度可能对应多个残基, 聚合时用样本数加权才能保证
第 2、3 步的解与"逐样本 PAVA"完全一致。

**拟合与评估必须分开**: 等渗回归是分段常数函数, 若在同一批残基上既拟合又
评估, 它可以把训练集上的校准误差压到接近 0 而完全不过拟合到真实分布。因此
必须用样本外评估, 见下一节。

---

## 8. 为什么必须用 K 折做样本外校准评估

设校准映射 ``g_θ`` 由参数 ``θ`` (温度 ``T``, 或等渗阶梯的全部块值) 决定。

* **温度标定只有 1 个参数**, 过拟合风险低, 但如果 ``T`` 是在待报告的那批
  残基上拟合的, 报告的 ECE 仍然是"训练误差", 系统性偏低。
* **等渗回归的参数个数随不同置信度取值的个数增长** (最坏情况约 ``N/2`` 个
  自由度)。在极端情况下它可以把每个残基单独放进一个块, 使训练集上的误差
  降到 0 —— 这个 "ECE = 0" 完全是假象。

因此 :func:`foldcheck.report.calibrate_pair` 强制使用 K 折交叉验证:

1. 把残基按**序列顺序**切成 ``K`` 段 (不 shuffle), 第 ``f`` 段作为验证集,
   其余 ``K-1`` 段作为训练集;
2. 在训练集上拟合 ``T`` (或等渗阶梯), 只对**验证集**的残基做 ``transform``;
3. 把 ``K`` 个验证集的预测拼成一个与原始长度相同的向量;
4. 在这条**完全样本外**的预测向量上计算 ECE / Brier / NLL, 记为
   ``ece_temperature`` / ``ece_isotonic`` 等。

这样得到的数值与"未标定"的 ``ece_raw`` 可直接比较: 两者都建立在同一批
残基上, 区别只在于置信度是否经过了 (样本外的) 标定。

**为什么按顺序切分而不是随机切分**: 序列上相邻的残基在结构与误差上高度
相关。随机切分会让相邻残基同时出现在训练集和验证集里, 造成信息泄漏, 使样本外
估计重新变得乐观。按顺序分块至少保证验证段与训练段在序列上是分离的。

**折数与边界**: 实际折数取 ``min(n_folds, n_residues)``。若残基数 < 2,
或请求的折数 < 2, 无法交叉验证, 此时只报告 ``ece_raw`` 并置
``cross_validated = False``, 同时把标定后的指标记为 ``None`` (不编造数值)。

---

## 9. 报告中的字段与缺失约定

`calibrate_pair` 返回的字典里, 每个指标的含义如下 (所有浮点都转成 Python
``float``, 不可计算或非有限的记为 ``None``, 因此一定能被 ``json.dumps``
序列化):

| 字段 | 含义 |
| --- | --- |
| `n_residues` | 实际参与计算的配对 CA 残基数 |
| `n_aligned` | 与 `n_residues` 相同 (TM-score 的对齐长度) |
| `tm_score_rmsd_aligned` | TM-score 内部使用的叠合 RMSD |
| `rmsd` / `tm_score` / `gdt_ts` / `gdt_ha` / `lddt` / `contact_f1` | 结构相似性指标 |
| `error_threshold` | 二值化阈值 τ (Å) |
| `error_mean` / `error_median` | 逐残基偏差的均值 / 中位数 (Å) |
| `plddt_mean` | 参与计算残基的平均 pLDDT (0-100) |
| `n_correct` | 偏差 < τ 的残基数 |
| `ece` / `mce` / `brier` / `nll` / `auroc` / `average_precision` / `aurc` | 原始置信度的校准指标 |
| `reliability` | 可靠性图分箱明细 (list of dict) |
| `n_bins` | 分箱数 |
| `reason` | 指标缺失或部分失败时的说明 (仅在需要时出现) |
| `ece_raw` | 同 `ece` (便于与标定后指标并列比较) |
| `ece_temperature` / `brier_temperature` / `nll_temperature` | K 折样本外的温度标定结果 |
| `ece_isotonic` / `brier_isotonic` / `nll_isotonic` | K 折样本外的等渗回归结果 |
| `temperature` | 用**全部**残基拟合出的 T (便于复用; 不用于上面的样本外评估) |
| `n_folds` / `cross_validated` | 实际折数与是否成功做了交叉验证 |
| `calibration_note` | 无法交叉验证时的说明 |

**缺失约定**: 配对残基数为 0 时所有指标为 `None`; 残基数少于 3 时相似性与
校准指标全部为 `None` (只有 `error_mean` / `error_median` / `plddt_mean`
仍会给出), 并在 `reason` 里说明。报告里缺失值统一显示为 `--`。

---

## 10. 待填表格 (由演示输出填入)

> 下表**有意留空**: 本文档不编造任何实验数值。请运行
> `python examples/run_demo.py` (合成数据) 或
> `python examples/fetch_real.py --uniprot ... --pdb-id ...` (真实数据),
> 把 `demo_out/report.json` 里的字段填入。

**(该表由 `examples/run_demo.py` 输出后填入)**

| 字段 | 合成演示值 |
| --- | --- |
| `n_residues` | |
| `rmsd` | |
| `tm_score` | |
| `gdt_ts` | |
| `gdt_ha` | |
| `lddt` | |
| `contact_f1` | |
| `error_mean` | |
| `error_median` | |
| `plddt_mean` | |
| `ece` | |
| `mce` | |
| `brier` | |
| `nll` | |
| `auroc` | |
| `average_precision` | |
| `aurc` | |
| `ece_temperature` | |
| `ece_isotonic` | |
| `temperature` | |

**注意**: 即使把上表填满, 它描述的也只是**合成数据**上的行为, 不是任何真实
模型的性能。若要让表格具有科学意义, 必须改用真实结构对, 并在表格中注明
数据来源、UniProt/PDB 编号、使用的链与残基范围。

---

## 11. 参考文献

1. W. Kabsch. *A solution for the best rotation to relate two sets of vectors.*
   Acta Crystallographica Section A, 32(5):922-923, 1976.
2. Y. Zhang and J. Skolnick. *Scoring function for automated assessment of
   protein structure template quality.* Proteins, 57(4):702-710, 2004.
3. A. Zemla. *LGA: a method for finding 3D similarities in protein structures.*
   Nucleic Acids Research, 31(13):3370-3374, 2003.
4. V. Mariani, M. Biasini, A. Barbato, and T. Schwede. *lDDT: a local
   superposition-free score for comparing protein structures and models using
   distance difference tests.* Bioinformatics, 29(21):2722-2728, 2013.
5. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. *On Calibration of Modern
   Neural Networks.* ICML 2017.
6. J. Jumper et al. *Highly accurate protein structure prediction with
   AlphaFold.* Nature, 596:583-589, 2021.
7. B. Efron and C. Stein. *The Jackknife Estimate of Variance.* Annals of
   Statistics, 9(3):586-596, 1981. (交叉验证 / 样本外评估的一般原理)
