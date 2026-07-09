# Pure Attention Staggered Grid Transfer 模型设计

## 1. 总体设定

本模型使用 kernel transfer 给出局部低阶 baseline，再用 attention 学习残差修正。P2G 和 G2P 都使用同一个固定支撑半径：

$$
R=1.5h.
$$

训练时可以混合不同 kernel function 的形状，但所有 kernel 的支撑半径固定为 $1.5h$。attention 邻域也使用同一个支撑半径，不再额外定义独立的 attention radius。

寻找 token 邻域时，整数 cell offset 的搜索范围固定为：

$$
\{-2,-1,0,1,2\}^2.
$$

最终是否进入邻域仍由周期距离 $\|r\|<1.5h$ 判定。

二维 staggered grid 中，每个 cell 记为 $i=(a,b)$，cell center 为 $c_i$，网格间距为 $h$。速度采样在每条边的中心：

* 左右两条竖直边保存 $x$ 方向速度；
* 上下两条水平边保存 $y$ 方向速度；
* 密度保存在 cell 上。

对 cell $i$，四个 face 速度记为：

$$
u^x_{i,L},
u^x_{i,R},
u^y_{i,D},
u^y_{i,U}.
$$

为了让 grid decoder 只输出 3 个量，同时避免同一条 face 被两个 cell 重复预测，本文约定每个 cell 只输出自己拥有的右侧 $x$-face 速度、上侧 $y$-face 速度和 cell 密度：

$$
y_i^g=
\left(
u^x_{i,R},
u^y_{i,U},
\rho_i
\right)
\in\mathbb R^3.
$$

粒子 $p$ 的位置、速度和质量分别为：

$$
x_p,\quad
v_p=(v^x_p,v^y_p),\quad
m_p.
$$

所有速度、质量和密度默认使用训练集统一尺度做无量纲化。下面公式只写维度和结构，不把归一化常数展开。

---

## 2. Particle Encoder

每个粒子先找到自己所在的 cell，cell center 记为 $c(p)$。Particle Encoder 的输入为：

$$
f_p=
\left[
\frac{x_p-c(p)}{h},
v^x_p,
v^y_p,
m_p
\right]
\in\mathbb R^5.
$$

维度分解为：

$$
2+2+1=5.
$$

Particle Encoder 输出 16 维粒子 latent：

$$
z_p=
\operatorname{ParticleEncoder}(f_p)
\in\mathbb R^{16}.
$$

MLP 结构为：

$$
5\to32\to32\to16.
$$

中间层使用近似 GELU 激活，并在两个 32 维 hidden 层之间使用残差连接：

$$
h^p_0=
\operatorname{GELU}
\left(
W^p_0 f_p+b^p_0
\right),
$$

$$
h^p_1=
h^p_0+
\operatorname{GELU}
\left(
W^p_1 h^p_0+b^p_1
\right),
$$

$$
z_p=
W^p_2 h^p_1+b^p_2.
$$

其中：

$$
W^p_0:\mathbb R^5\to\mathbb R^{32},
\quad
W^p_1:\mathbb R^{32}\to\mathbb R^{32},
\quad
W^p_2:\mathbb R^{32}\to\mathbb R^{16}.
$$

---

## 3. Grid Encoder

Grid token 以 cell 为单位。每个 cell 的输入包括上下左右四个 face 的标量速度和该 cell 的密度：

$$
f_i=
\left[
u^x_{i,L},
u^x_{i,R},
u^y_{i,D},
u^y_{i,U},
\rho_i
\right]
\in\mathbb R^5.
$$

维度分解为：

$$
4+1=5.
$$

Grid Encoder 输出 16 维 grid latent：

$$
z_i=
\operatorname{GridEncoder}(f_i)
\in\mathbb R^{16}.
$$

MLP 结构与 Particle Encoder 统一：

$$
5\to32\to32\to16.
$$

中间层同样使用近似 GELU 激活和 32 维 hidden residual：

$$
h^g_0=
\operatorname{GELU}
\left(
W^g_0 f_i+b^g_0
\right),
$$

$$
h^g_1=
h^g_0+
\operatorname{GELU}
\left(
W^g_1 h^g_0+b^g_1
\right),
$$

$$
z_i=
W^g_2 h^g_1+b^g_2.
$$

其中：

$$
W^g_0:\mathbb R^5\to\mathbb R^{32},
\quad
W^g_1:\mathbb R^{32}\to\mathbb R^{32},
\quad
W^g_2:\mathbb R^{32}\to\mathbb R^{16}.
$$

---

## 4. Cross Attention 公共结构

两个方向都使用局部 multi-head cross attention：

$$
H=2,
\quad
d_k=8.
$$

这里 $H$ 是 head 数，$d_k$ 是每个 head 的 key/query 维度。取 $d_k=8$ 的原因是 encoder latent 为 16 维，两个 head 拼接后仍为 16 维，不需要扩大 attention 输出宽度。

每个 head 独立计算：

$$
s_{ab}^{(h)}
=
\frac{
\left(q_a^{(h)}\right)^{\mathsf T}
k_{ab}^{(h)}
}{
\sqrt{d_k}
}.
$$

本模型的 cross attention 不使用 kernel 权重，也不使用质量测度加权 softmax。kernel 只用于构造 baseline transfer 和密度输入；attention 权重只由 query/key 相似度和 mask 决定。

对每个 batch，先统计当前方向所有 target token 的最长邻域长度：

$$
L_{\max}
=
\max_t
|\mathcal N(t)|.
$$

所有较短邻域都 padding 到 $L_{\max}$。同时构造 mask：

$$
M_{t\ell}
=
\begin{cases}
1,&\ell\text{ 是有效邻居},\\
0,&\ell\text{ 是 padding}.
\end{cases}
$$

mask 后 padding slot 的最终 attention 权重为 0。实现 softmax 时不能只把 padding 的 logit 设成 0，因为这样 padding 仍会参与归一化；应在 softmax 前把 padding logit 排除，或在 softmax 后乘 mask 并重新归一化。数学上写为：

$$
\alpha_{t\ell}^{(h)}
=
\frac{
M_{t\ell}\exp(s_{t\ell}^{(h)})
}{
\sum_r
M_{tr}\exp(s_{tr}^{(h)})
}.
$$

若某个 target 没有有效邻居，则该方向的 attention 输出置为 0，只保留 target 自身 latent 进入 decoder。

---

## 5. Particle-to-Grid Cross Attention

P2G 方向中，target 是 grid cell，context 是该 cell 局部半径 $R=1.5h$ 内的粒子。这里的 $R$ 与 kernel function 的支撑半径一致。

对 cell $i$，邻域定义为：

$$
\mathcal N_p(i)
=
\left\{
p\mid
\|x_p-c_i\|<R
\right\}.
$$

每个邻居粒子相对当前 cell center 的位置为：

$$
r_{ip}
=
\frac{x_p-c_i}{h}
\in\mathbb R^2.
$$

### Query 网络

Grid latent 作为 query 输入：

$$
z_i\in\mathbb R^{16}.
$$

第 $h$ 个 head 的 query projection 为：

$$
q_i^{(h)}
=
W_{Q,g}^{(h)}z_i+b_{Q,g}^{(h)}
\in\mathbb R^8.
$$

输入输出维度为：

$$
16\to8.
$$

### Key/Value 网络

Particle latent 与相对位置拼接：

$$
a_{ip}
=
\left[
z_p,
r_{ip}
\right]
\in\mathbb R^{18}.
$$

第 $h$ 个 head 的 key/value projection 为：

$$
k_{ip}^{(h)}
=
W_{K,p}^{(h)}a_{ip}+b_{K,p}^{(h)}
\in\mathbb R^8,
$$

$$
v_{ip}^{(h)}
=
W_{V,p}^{(h)}a_{ip}+b_{V,p}^{(h)}
\in\mathbb R^8.
$$

输入输出维度均为：

$$
18\to8.
$$

### Attention 聚合

对每个 head：

$$
s_{ip}^{(h)}
=
\frac{
\left(q_i^{(h)}\right)^{\mathsf T}
k_{ip}^{(h)}
}{
\sqrt8
},
$$

$$
\alpha_{ip}^{(h)}
=
\frac{
M_{ip}\exp(s_{ip}^{(h)})
}{
\sum_{q\in\mathcal N_p(i)}
M_{iq}\exp(s_{iq}^{(h)})
},
$$

$$
o_i^{(h)}
=
\sum_{p\in\mathcal N_p(i)}
\alpha_{ip}^{(h)}v_{ip}^{(h)}
\in\mathbb R^8.
$$

两个 head 拼接后得到 16 维 attention 输出：

$$
o_i^{p\to g}
=
\left[
o_i^{(1)},
o_i^{(2)}
\right]
\in\mathbb R^{16}.
$$

可选的 output projection 保持维度不变：

$$
\tilde o_i^{p\to g}
=
W_{O,g}o_i^{p\to g}+b_{O,g}
\in\mathbb R^{16},
\quad
16\to16.
$$

### Grid Decoder

P2G 先由粒子速度和质量经过当前 kernel 得到 grid baseline：

$$
y^{g,\mathrm{PIC}}_i
=\left(
u^{x,\mathrm{PIC}}_{i,R},
u^{y,\mathrm{PIC}}_{i,U},
\rho^{\mathrm{PIC}}_i
\right).
$$

随后令当前 grid 速度和密度先等于该 PIC baseline。Grid Encoder 使用 baseline 的四个 face 速度和密度编码，Particle Encoder 使用输入粒子速度和质量编码。cross attention 连接 grid baseline token 和 particle token，decoder 只输出对 baseline 的残差。

Grid Decoder 的输入是 grid 自身 latent 与 P2G attention 输出：

$$
\hat z_i^g
=
\left[
z_i,
\tilde o_i^{p\to g}
\right]
\in\mathbb R^{32}.
$$

Grid Decoder 是 FFN：

$$
32\to32\to32\to3.
$$

Grid Decoder 输出该 cell 拥有的两个 staggered face 速度和 cell 密度的残差：

$$
\Delta y_i^g
=
\operatorname{GridDecoder}(\hat z_i^g)
=
\left(
\Delta u^x_{i,R},
\Delta u^y_{i,U},
\Delta\rho_i
\right)
\in\mathbb R^3.
$$

最终 grid 输出为：

$$
y_i^g
=
y^{g,\mathrm{PIC}}_i
+
\Delta y_i^g.
$$

---

## 6. Grid-to-Particle Cross Attention

G2P 方向中，target 是粒子，context 是粒子局部半径 $R=1.5h$ 内的 grid cell token。这里的 $R$ 与 kernel function 的支撑半径一致。

对粒子 $p$，邻域定义为：

$$
\mathcal N_g(p)
=
\left\{
i\mid
\|c_i-x_p\|<R
\right\}.
$$

每个邻居 cell 相对粒子的位置为：

$$
r_{pi}
=
\frac{c_i-x_p}{h}
\in\mathbb R^2.
$$

### Query 网络

Particle latent 作为 query 输入：

$$
z_p\in\mathbb R^{16}.
$$

第 $h$ 个 head 的 query projection 为：

$$
q_p^{(h)}
=
W_{Q,p}^{(h)}z_p+b_{Q,p}^{(h)}
\in\mathbb R^8.
$$

输入输出维度为：

$$
16\to8.
$$

### Key/Value 网络

Grid latent 与相对位置拼接：

$$
a_{pi}
=
\left[
z_i,
r_{pi}
\right]
\in\mathbb R^{18}.
$$

第 $h$ 个 head 的 key/value projection 为：

$$
k_{pi}^{(h)}
=
W_{K,g}^{(h)}a_{pi}+b_{K,g}^{(h)}
\in\mathbb R^8,
$$

$$
v_{pi}^{(h)}
=
W_{V,g}^{(h)}a_{pi}+b_{V,g}^{(h)}
\in\mathbb R^8.
$$

输入输出维度均为：

$$
18\to8.
$$

### Attention 聚合

对每个 head：

$$
s_{pi}^{(h)}
=
\frac{
\left(q_p^{(h)}\right)^{\mathsf T}
k_{pi}^{(h)}
}{
\sqrt8
},
$$

$$
\alpha_{pi}^{(h)}
=
\frac{
M_{pi}\exp(s_{pi}^{(h)})
}{
\sum_{j\in\mathcal N_g(p)}
M_{pj}\exp(s_{pj}^{(h)})
},
$$

$$
o_p^{(h)}
=
\sum_{i\in\mathcal N_g(p)}
\alpha_{pi}^{(h)}v_{pi}^{(h)}
\in\mathbb R^8.
$$

两个 head 拼接后得到 16 维 attention 输出：

$$
o_p^{g\to p}
=
\left[
o_p^{(1)},
o_p^{(2)}
\right]
\in\mathbb R^{16}.
$$

可选的 output projection 保持维度不变：

$$
\tilde o_p^{g\to p}
=
W_{O,p}o_p^{g\to p}+b_{O,p}
\in\mathbb R^{16},
\quad
16\to16.
$$

### Particle Decoder

G2P 先由当前 staggered grid 速度经过 kernel 插值得到粒子 baseline：

$$
v_p^{\mathrm{PIC}}
=
\operatorname{KernelG2P}(u^g,\rho^g,x_p).
$$

随后令当前粒子速度先等于该 PIC baseline。Particle Encoder 使用 baseline 粒子速度和质量编码，Grid Encoder 使用输入 grid 速度和密度编码。cross attention 连接 particle baseline token 和 grid token，decoder 只输出对 baseline 的残差。

Particle Decoder 的输入是粒子自身 latent 与 G2P attention 输出：

$$
\hat z_p^p
=
\left[
z_p,
\tilde o_p^{g\to p}
\right]
\in\mathbb R^{32}.
$$

Particle Decoder 是 FFN：

$$
32\to32\to32\to2.
$$

Particle Decoder 输出粒子两个速度分量的残差：

$$
\Delta v_p
=
\operatorname{ParticleDecoder}(\hat z_p^p)
=
\left(
\Delta v^x_p,
\Delta v^y_p
\right)
\in\mathbb R^2.
$$

最终粒子速度为：

$$
v_p
=
v_p^{\mathrm{PIC}}
+
\Delta v_p.
$$

---

## 7. 当前训练与评估设定

主训练每个 epoch 固定使用 1 个样本，不使用 minibatch。

训练时粒子相对质量随机采样：

$$
\eta_p\sim\operatorname{TruncNormal}(1.5,1/6;1,2).
$$

Particle Encoder 的质量输入为 $\eta_p$。用于 P2G 和密度统计的物理质量归一化到总质量 1：

$$
m_p=\frac{\eta_p}{\sum_q\eta_q}.
$$

eval 时所有粒子相对质量固定为 1，物理质量为均匀归一化质量。eval 使用串行路径：先 G2P 修正粒子速度并计算 $L_p$，再用修正后的粒子速度做 kernel P2G baseline，之后 P2G attention 修正 grid velocity 并计算 $L_u$。eval 的 density 使用 clean kernel density，不加噪声，density 误差只作为诊断量。

训练中的一次 P2G 监督：

1. 粒子速度使用解析速度；
2. 用 kernel P2G 得到 grid velocity baseline；
3. 用 kernel density 得到 clean grid density；
4. grid encoder 的 density 输入为 clean density 加 Gaussian noise，噪声标准差为 0.1；
5. attention 输出 grid 残差；
6. grid velocity loss 相对解析 staggered grid 速度计算，grid density loss 相对 clean kernel density 计算。

训练中的一次 G2P 监督：

1. grid 速度使用解析 staggered grid 速度；
2. grid density 使用 clean kernel density，不加噪声；
3. 用 kernel G2P 得到 particle velocity baseline；
4. attention 输出 particle velocity 残差；
5. particle velocity loss 相对解析粒子速度计算。

最终训练目标为：

$$
L=L_p+L_u+L_\rho.
$$

## 8. 网络输入输出汇总

| 模块 | 输入 | 输出 | 结构 |
|---|---:|---:|---|
| Particle Encoder | 5 | 16 | 5->32->32->16 |
| Grid Encoder | 5 | 16 | 5->32->32->16 |
| P2G Query | 16 | 2x8 | 每个 head 为 16->8 |
| P2G Key | 18 | 2x8 | 每个 head 为 18->8 |
| P2G Value | 18 | 2x8 | 每个 head 为 18->8 |
| P2G Output Projection | 16 | 16 | 16->16 |
| Grid Decoder | 32 | 3 | 32->32->32->3，输出 kernel P2G 残差 |
| G2P Query | 16 | 2x8 | 每个 head 为 16->8 |
| G2P Key | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Value | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Output Projection | 16 | 16 | 16->16 |
| Particle Decoder | 32 | 2 | 32->32->32->2，输出 kernel G2P 残差 |

---
