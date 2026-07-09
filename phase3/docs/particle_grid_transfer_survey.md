# Particle-grid transfer 文献调研

检索日期:2026-07-07

## 0. 结论

particle-grid transfer 不是单一问题，而是三类设计叠在一起:

1. **形函数/核函数**: 粒子影响哪些网格点，以及权重如何随相对位置变化。典型选择包括 NGP/CIC/TSC、线性/二次/三次 B-spline、GIMP/CPDI、MLS kernel、compact kernel。
2. **动量映射格式**: 网格更新后，粒子如何从网格取回速度或速度增量。典型选择包括 PIC、FLIP、PIC/FLIP blend、XPIC、APIC、PolyPIC、PowerPIC。
3. **时间积分和结构保持**: 是否显式、隐式、能量守恒、辛结构保持、charge/moment 保持。这类在 plasma PIC 文献中更常见，例如 iPIC、energy-conserving PIC、geometric PIC。

对当前 LPGT 项目最相关的主线是:

$$
\mathrm{PIC}
\rightarrow
\mathrm{FLIP}
\rightarrow
\mathrm{PIC/FLIP}
\rightarrow
\mathrm{APIC}
\rightarrow
\mathrm{PolyPIC/XPIC/PowerPIC}
\rightarrow
\mathrm{compact/MLS/staggered/learned\ transfer}.
$$

这里的核心矛盾一直没有变: PIC 稳但耗散, FLIP 保能量但噪声/不稳定, APIC/PolyPIC 通过在粒子上保存局部速度场的低阶/高阶矩来减少信息丢失, 但代价是更复杂的矩更新和更强的局部支撑依赖。

需要特别注意: 我没有找到图形学/MPM momentum mapping 谱系中明确叫 **IPIC** 的标准方法。多数 `iPIC/IPIC` 检索结果指向 plasma 领域的 **implicit PIC** 或 **energy-conserving implicit PIC**。这类方法重要, 但它们主要改变时间积分和场方程耦合, 不等价于 PolyPIC/APIC 这种 G2P/P2G momentum mapping。

---

## 1. 基本符号

粒子为 $p$, 位置 $x_p$, 质量 $m_p$, 速度 $v_p$。网格节点或 face 为 $i$, 位置 $x_i$, 权重为

$$
w_{ip}=N_i(x_p).
$$

标准 P2G 质量和动量 scatter 为

$$
m_i=\sum_p w_{ip}m_p,
$$

$$
(m u)_i=\sum_p w_{ip}m_p v_p,
$$

$$
u_i=\frac{(m u)_i}{m_i+\epsilon}.
$$

不同 transfer 方法主要差别出现在:

1. P2G 时粒子贡献的是常值速度、affine velocity, 还是更高阶多项式速度。
2. G2P 时粒子取回的是网格速度、网格速度增量, 还是对局部网格速度场的投影。
3. 是否额外更新粒子上的矩变量, 例如 APIC 的 $C_p$ 或 PolyPIC 的多项式系数。

---

## 2. 经典 PIC

PIC 的 G2P 直接把网格速度插值回粒子:

$$
v_p^{n+1}
=
\sum_i w_{ip}^{n}u_i^{n+1}.
$$

优点:

- 实现简单。
- 对高频噪声有强过滤作用。
- 长期 rollout 往往稳定。

缺点:

- 数值耗散严重。
- 相向速度在同一 cell 内被平均后会损失动能。
- 对涡量、细节和高频模式保留很差。

对当前项目的含义: PIC 型 transfer 可以看成一个强低通滤波器。它不容易爆炸, 但会把 Green-Taylor 高 k 模式很快磨掉。

---

## 3. FLIP

FLIP 不直接覆盖粒子速度, 而是从网格取回速度增量:

$$
v_p^{n+1}
=
v_p^n+
\sum_i w_{ip}^{n}
\left(
u_i^{n+1}-u_i^{n}
\right).
$$

优点:

- 比 PIC 更少数值耗散。
- 对动能和细节保留更好。

缺点:

- 容易积累粒子上的 null-space velocity mode。
- 噪声比 PIC 强。
- 长时间仿真可能出现速度抖动和局部不稳定。

对当前项目的含义: FLIP 说明“保留粒子信息”本身并不自动稳定。learned G2P 如果把 P2G scatter 丢失的信息强行猜回粒子, 也可能形成类似 FLIP null-space 积累的问题。

---

## 4. PIC/FLIP blend

常见做法是线性混合 PIC 和 FLIP:

$$
v_p^{n+1}
=
(1-\alpha)v_{p,\mathrm{PIC}}^{n+1}
\alpha v_{p,\mathrm{FLIP}}^{n+1}.
$$

其中 $\alpha=0$ 是 PIC, $\alpha=1$ 是 FLIP。

优点:

- 用一个参数在耗散和噪声之间折中。
- 工程上非常常用。

缺点:

- $\alpha$ 通常是经验参数。
- 不从根本上解决粒子-grid transfer 的信息压缩问题。

对当前项目的含义: learned transfer 也可以考虑显式引入这种稳定混合:

$$
T_{\mathrm{final}}
=
(1-\alpha)T_{\mathrm{stable}}
\alpha T_{\mathrm{learned}},
$$

而不是让网络完全接管 transfer。

---

## 5. GIMP/CPDI/核函数改进

GIMP 和 CPDI 更关注形函数与粒子域, 而不是单纯 G2P momentum format。

标准 MPM 把粒子当作点积分, cell crossing 时权重和梯度可能不连续。GIMP 把粒子看成有限域, CPDI 进一步让粒子域随变形 convect, 目标是降低 cell-crossing error 和 quadrature error。

这一类方法解决的是:

- 粒子穿过 cell 边界时的力/梯度跳变。
- 低阶 shape function 带来的应力振荡。
- 大变形下粒子积分域退化。

它们不直接等价于 APIC/PolyPIC, 但经常和 PIC/FLIP/APIC 组合使用。

对当前项目的含义: 如果 learned 模型仍依赖 spline scatter, 则核函数连续性和支撑域选择仍会影响 rollout 稳定性。attention 模型可以弱化固定核权重, 但仍需要固定邻域半径和稳定的 partition-of-unity 或 moment constraint。

---

## 6. APIC

APIC 的核心是让粒子携带局部 affine velocity field:

$$
v_p(x)
=
v_p+C_p(x-x_p).
$$

P2G 时不再只 scatter 常值 $v_p$, 而是 scatter 粒子在网格点 $x_i$ 处的局部 affine 速度:

$$
(m u)_i
=
\sum_p
w_{ip}m_p
\left[
v_p+C_p(x_i-x_p)
\right].
$$

G2P 时更新粒子速度和 affine 矩:

$$
v_p^{n+1}
=
\sum_i w_{ip}u_i^{n+1},
$$

$$
C_p^{n+1}
=
\left(
\sum_i
w_{ip}u_i^{n+1}(x_i-x_p)^T
\right)
D_p^{-1},
$$

其中

$$
D_p=\sum_i w_{ip}(x_i-x_p)(x_i-x_p)^T.
$$

APIC 的关键贡献:

- 保留局部一阶速度场。
- 在 transfer 中保持线动量和角动量。
- 比 PIC 更少耗散。
- 比 FLIP 更不容易积累粒子 velocity noise。

对当前项目的含义: APIC 解释了为什么单纯学习 $v_p\leftrightarrow u_i$ 不够。稳定 transfer 需要粒子携带局部速度场矩, 否则 P2G scatter 会把局部梯度信息压扁。

---

## 7. MLS-MPM

MLS-MPM 可以看成把 MPM transfer 和 moving least squares 形函数/局部拟合联系起来。它的工程价值很大: APIC affine 项、P2G force term、形函数导数可以写成更紧凑的 MLS 形式。

从 transfer 视角看, MLS-MPM 的重点是:

- 用局部加权最小二乘解释 particle-grid 近似。
- 把局部速度/变形梯度估计写成 moment fitting。
- 使 APIC/MPM 的实现更简洁。

对当前项目的含义: attention transfer 如果想要稳定, 不应只学习任意 attention 权重, 而应让 attention 权重满足局部 moment fitting 条件。否则它可能比 spline 更灵活, 但也更容易破坏守恒和低阶一致性。

---

## 8. PolyPIC

PolyPIC 把 APIC 的 affine velocity field 推广到更高阶多项式。APIC 可看成一次多项式, PolyPIC 允许粒子保存更多局部 velocity mode:

$$
v_p(x)
\approx
\sum_{|\alpha|\le r}
a_{p,\alpha}
\phi_\alpha(x-x_p).
$$

其中 $r=1$ 接近 APIC, $r>1$ 可以表达更高阶局部速度结构。

优点:

- 比 APIC 更能保留涡量和高频细节。
- 可以降低 transfer 的数值耗散。
- 从局部投影角度理解 G2P, 比直接插值更接近局部速度场重建。

缺点:

- 粒子状态更大。
- 局部矩阵可能病态。
- 高阶模式如果没有限制, 也可能引入不稳定。

对当前项目的含义: PolyPIC 很接近我们现在关心的问题: scatter 到 grid 后, 仅保存常值/一阶信息会丢失高频结构。learned transfer 如果不显式保存或约束这些局部 mode, 网络可能只能靠 rollout 中“猜测”恢复它们, 从而导致误差放大。

需要注意: plasma 领域也有一个同名 PolyPIC, 代表 polymorphic particle-in-cell, 目标是流体-动理学耦合, 与图形学里的 polynomial PIC 不是同一个方法。

---

## 9. XPIC-m

XPIC-m, 即 eXtended Particle-In-Cell of order $m$, 目标是在 PIC 的过滤稳定性和 FLIP 的低耗散之间取得更系统的折中。XPIC-1 等价于标准 PIC, 更高阶 XPIC 通过递推 correction 减少 PIC 过度平滑, 同时避免 FLIP 的粒子 null-space 噪声。

可以把它理解为:

$$
\mathrm{XPIC}
=
\mathrm{PIC}
+ \mathrm{controlled\ high\ order\ correction}.
$$

优点:

- 比纯 PIC 少耗散。
- 比 FLIP 更稳定。
- 不需要像 PolyPIC 那样显式保存很高阶多项式状态。

缺点:

- 主要针对 MPM particle update 噪声和稳定性。
- 不一定直接解决高阶局部 velocity field 的完整表达。

对当前项目的含义: XPIC 的思想对 learned transfer 很有价值。与其直接学习完整 G2P, 可以学习 PIC/APIC 上的受控 correction, 并限制 correction 的谱半径。

---

## 10. PowerPIC

PowerPIC 是较新的 optimization-based mapping 思路。公开索引中对其描述是: 用优化方式构造更稳定、更准确的 mapping, 同时维持体积和较均匀的粒子分布。

这一类方法的共同动机是:

- 不只把 transfer 当成局部插值。
- 把 transfer 写成满足若干约束的优化问题。
- 用优化目标在稳定性、耗散、体积保持、粒子分布之间折中。

对当前项目的含义: learned transfer 可以借鉴这条路线。也就是说, 网络不一定直接输出速度, 而是输出优化问题中的权重、残差或 regularizer, 最终 transfer 由一个带守恒约束的 projection/solve 给出。

---

## 11. compact kernel / CK-MPM

CK-MPM 提出 $C^2$ 连续 compact kernel, 目标是兼顾:

- cell-crossing 稳定性;
- 低数值扩散;
- 小支撑域和高性能;
- 与 APIC、MLS-MPM 兼容。

它的一个关键设计是 dual-grid/staggered-grid 风格的框架: 粒子只和其所在 cell 内两个错开的 grid 上的节点关联, 从而实现紧支撑和连续性之间的折中。

对当前项目的含义: 这直接支持“staggered/dual grid + learned transfer”的方向。与其只把 staggered grid 理解为流体 MAC grid, 还可以把它理解为改善 transfer kernel 连续性和支撑结构的手段。

---

## 12. iPIC / IPIC: implicit PIC 和结构保持 PIC

这里需要区分命名。检索到的 `iPIC/IPIC` 主要是 plasma 领域的 implicit particle-in-cell:

- iPIC3D: fully kinetic implicit PIC code。
- energy-conserving PIC: 用隐式 midpoint rule 和 JFNK 同时求粒子运动和 Maxwell 方程, 目标是精确能量守恒和抑制 finite-grid instability。
- ECC-IPIC: energy/charge conserving implicit PIC 的一个近期分支。

这类方法的重点不是把 APIC 的 affine transfer 改成另一个 G2P formula, 而是:

- 粒子和场方程隐式耦合;
- 大时间步稳定;
- charge/energy/momentum 等结构保持;
- 长时间 plasma 仿真的非物理网格不稳定控制。

对当前项目的含义:

1. 如果你说的 IPIC 是 implicit PIC, 它说明“长期稳定性”很多时候必须进入离散结构本身, 不能只靠单步插值误差。
2. 但它不是 PolyPIC/APIC 这条图形学 transfer 谱系中的直接替代品。
3. 对 learned transfer 最有用的启发是: 把网络输出放进一个隐式/投影/守恒约束框架, 而不是让网络自由输出下一步粒子或网格速度。

---

## 13. moment-preserving pseudo-inverse transfer

XGC 等 gyrokinetic PIC 代码中有一类 higher-order velocity-space mapping。其动机是: 双线性 particle-grid mapping 能较好保持粒子数和动量, 但能量误差可能很大。改进方法使用 pseudo-inverse, 精确保留离散空间中给定阶数的 moments。

这类方法可以抽象成:

$$
\min_T \|T-T_0\|^2
$$

subject to

$$
\sum T f_k = M_k,
\quad
k=0,1,\ldots,r.
$$

其中 $M_k$ 是需要保持的质量、动量、能量或更高阶 moment。

对当前项目的含义: 这和 attention transfer 很契合。attention 权重可以不是自由 softmax, 而是通过约束投影后满足:

$$
\sum_{p\in\mathcal N(i)}\alpha_{ip}=1,
$$

$$
\sum_{p\in\mathcal N(i)}\alpha_{ip}(x_p-x_i)=0,
$$

以及更高阶 moment 条件。这样 attention 才不会变成一个没有物理一致性的黑盒 scatter。

---

## 14. MP-PIC

MP-PIC 是 multiphase particle-in-cell, 常用于 dense particle flow 和工业颗粒流。它把粒子既作为 computational particles, 又通过 Eulerian grid 表示 continuum fields, 并加入 particle stress model。

它和 APIC/PolyPIC 的关系:

- 都是 particle-grid 方法。
- 但 MP-PIC 重点是多相颗粒流的 continuum closure 和 interphase coupling。
- 它不是单纯的 G2P/P2G velocity transfer upgrade。

对当前项目的含义: 如果未来研究密度场、粒子拥挤和体积分数, MP-PIC 的 stress/volume fraction 思想有参考价值。但对 Green-Taylor velocity transfer 稳定性, 它不是第一优先级。

---

## 15. learned particle-grid transfer

近期 learned simulator 中有 NeuralMPM 这类方法: 先把 Lagrangian particles voxelize 到 grid, 在 grid 上用 neural network 更新, 再插值回 particles。它说明神经网络确实可以利用 particle-grid hybrid structure, 但通常仍保留固定 voxelization/interpolation 路径。

对当前 LPGT 的判断:

- 直接学习 P2G/G2P transfer 的文献并不多。
- 已有 learned simulator 文献普遍强调 rollout 稳定性, 而不是只看单步误差。
- 我们当前 Phase 7 的失败现象可以放在这一背景下: 单步 roundtrip 好不代表闭环 transfer 算子稳定。

未来更合理的 learned transfer 形式应当是:

$$
T_{\theta}
=
\Pi_{\mathcal C}
\left(
T_{\mathrm{base}}+\Delta T_{\theta}
\right),
$$

其中 $\Pi_{\mathcal C}$ 是投影到守恒/一致性约束集合:

$$
\mathcal C
=
\{
\text{mass conservation},
\text{linear momentum},
\text{angular momentum},
\text{low-order moment consistency}
\}.
$$

attention 应该服务于 $\Delta T_{\theta}$ 或局部权重预测, 而不是完全替代物理 transfer。

---

## 16. 方法对比

| 方法 | 粒子携带的信息 | 主要目标 | 优点 | 主要风险 |
| --- | --- | --- | --- | --- |
| PIC | $v_p$ | 稳定过滤 | 简单稳定 | 严重耗散 |
| FLIP | $v_p$ 和 grid 增量 | 低耗散 | 保能量细节 | 噪声和 null-space |
| PIC/FLIP | $v_p$ | 经验折中 | 易调 | 缺少理论最优参数 |
| GIMP/CPDI | 有限粒子域 | 降低 cell crossing | 更平滑 | 支撑域和实现更复杂 |
| APIC | $v_p,C_p$ | 保一阶局部速度场 | 线/角动量好, 低耗散 | affine 状态可能病态 |
| MLS-MPM | MLS 局部拟合 | 统一 transfer/force | 实现紧凑 | 仍依赖核和邻域 |
| PolyPIC | 高阶多项式系数 | 保更高阶 velocity mode | 更少耗散, 细节好 | 状态更大, 可能不稳 |
| XPIC-m | controlled correction | 降低 PIC 过滤且抑制 FLIP 噪声 | 稳定折中 | 表达能力有限 |
| PowerPIC | optimization-based map | 稳定/体积/粒子分布 | 可加入约束 | 优化开销和实现复杂 |
| CK-MPM | compact $C^2$ kernel | 小支撑+稳定 | 高性能低扩散 | 新核需要重新实现 |
| iPIC/IPIC | 隐式时间耦合 | 大步长/能量或电荷守恒 | 长期稳定结构强 | 不是 APIC 类 transfer |
| learned attention | token/latent | 自适应 transfer | 可学习非固定核 | 不自动守恒, 易 rollout 爆炸 |

---

## 17. 对 LPGT 下一步的建议

### 17.1 baseline 不应只放 APIC/PolyPIC

建议至少保留:

- PIC;
- APIC;
- PolyPIC;
- 一个 PIC/FLIP blend 或 XPIC 风格 baseline;
- 如果工程量允许, 加 compact kernel 或 constrained moment transfer。

### 17.2 attention transfer 不应是自由 softmax

自由 attention:

$$
\alpha_{ip}
=
\operatorname{softmax}_p(q_i^Tk_{ip})
$$

不保证:

$$
\sum_p \alpha_{ip}=1,
$$

不保证一阶一致性:

$$
\sum_p \alpha_{ip}(x_p-x_i)=0,
$$

也不保证动量守恒。因此更合理的是:

1. 网络给出 raw score;
2. raw score 生成候选权重;
3. 权重经过 moment projection;
4. 用 projected 权重做 transfer。

### 17.3 staggered grid 是必要方向

Green-Taylor 和不可压流 benchmark 中, center-grid 速度会让 pressure projection、divergence、transfer 误差混在一起。MAC/staggered grid 把速度分量放在 face 上:

$$
u_{i+\frac12,j},\quad v_{i,j+\frac12},
$$

压力在 cell center:

$$
p_{i,j}.
$$

这样 pressure gradient 和 divergence 更自然:

$$
(\nabla\cdot u)_{i,j}
=
\frac{
u_{i+\frac12,j}-u_{i-\frac12,j}
}{h}
+
\frac{
v_{i,j+\frac12}-v_{i,j-\frac12}
}{h}.
$$

对 learned transfer 来说, face token 也比 center-grid vector token 更符合不可压流离散结构。

### 17.4 不要只监督单步 roundtrip

我们的 Phase 7 结果已经说明:

$$
\|T_{G2P}T_{P2G}-I\|
\text{ small}
\nRightarrow
\rho(\mathcal R_\theta)<1.
$$

这里 $\mathcal R_\theta$ 是完整 rollout 一步闭环算子。后续训练至少要监控:

$$
\frac{\|e_{t+1}\|}{\|e_t\|},
$$

以及不同 wave number 下的长期增长率:

$$
\gamma_k
=
\frac{1}{T}
\log
\frac{
\|e_T^{(k)}\|+\epsilon
}{
\|e_0^{(k)}\|+\epsilon
}.
$$

---

## 18. 参考文献和链接

1. Jiang, Schroeder, Teran. **An angular momentum conserving Affine-Particle-In-Cell method**. arXiv:1603.06188. <https://arxiv.org/abs/1603.06188>
2. Fu, Guo, Gast, Jiang, Teran. **A polynomial particle-in-cell method**. ACM TOG,2017. 该条为 PolyPIC 原始图形学论文, 检索中主要通过 momentum mapping 综述索引确认。
3. Dennison, Maddock. **Using The Polynomial Particle-In-Cell Method For Liquid-Fabric Interaction**. arXiv:2308.01060. <https://arxiv.org/abs/2308.01060>
4. Liu, Wang, Li. **CK-MPM: A Compact-Kernel Material Point Method**. arXiv:2412.10399. <https://arxiv.org/abs/2412.10399>
5. Cao et al. **Unstructured Moving Least Squares Material Point Methods**. arXiv:2312.10338. <https://arxiv.org/abs/2312.10338>
6. Markidis, Lapenta. **The Energy Conserving Particle-in-Cell Method**. arXiv:1108.1959. <https://arxiv.org/abs/1108.1959>
7. Sishtla et al. **Multi-GPU Acceleration of the iPIC3D Implicit Particle-in-Cell Code**. arXiv:1904.03684. <https://arxiv.org/abs/1904.03684>
8. Mollén et al. **Implementation of higher-order velocity mapping between marker particles and grid in the particle-in-cell code XGC**. arXiv:2012.11764. <https://arxiv.org/abs/2012.11764>
9. Sharabi, Lewin, Louppe. **A Neural Material Point Method for Particle-based Simulations**. arXiv:2408.15753. <https://arxiv.org/abs/2408.15753>
10. Momentum mapping format overview. <https://en.wikipedia.org/wiki/Momentum_mapping_format>
