# Pure Attention Staggered Grid Transfer 模型设计

## 1. 总体设定

本模型直接使用纯 attention 完成粒子和 staggered grid 之间的信息传递，不再使用 PIC/APIC 作为 base transfer，也不再学习 PIC/APIC 残差。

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

本模型的 cross attention 不使用 PIC kernel 权重，也不使用质量测度加权 softmax。注意力权重只由 query/key 相似度和 mask 决定。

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

P2G 方向中，target 是 grid cell，context 是该 cell 局部半径 $R$ 内的粒子。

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

输出为该 cell 拥有的两个 staggered face 速度和 cell 密度：

$$
\hat y_i^g
=
\operatorname{GridDecoder}(\hat z_i^g)
=
\left(
\hat u^x_{i,R},
\hat u^y_{i,U},
\hat\rho_i
\right)
\in\mathbb R^3.
$$

这是直接预测结果，不再加 PIC base，不再输出残差：

$$
y_i^g=\hat y_i^g.
$$

---

## 6. Grid-to-Particle Cross Attention

G2P 方向中，target 是粒子，context 是粒子局部半径 $R$ 内的 grid cell token。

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

输出为粒子两个速度分量：

$$
\hat v_p
=
\operatorname{ParticleDecoder}(\hat z_p^p)
=
\left(
\hat v^x_p,
\hat v^y_p
\right)
\in\mathbb R^2.
$$

这是直接预测结果，不再加 PIC base，不再输出残差：

$$
v_p=\hat v_p.
$$

---

## 7. 网络输入输出汇总

| 模块 | 输入 | 输出 | 结构 |
|---|---:|---:|---|
| Particle Encoder | 5 | 16 | 5->32->32->16 |
| Grid Encoder | 5 | 16 | 5->32->32->16 |
| P2G Query | 16 | 2x8 | 每个 head 为 16->8 |
| P2G Key | 18 | 2x8 | 每个 head 为 18->8 |
| P2G Value | 18 | 2x8 | 每个 head 为 18->8 |
| P2G Output Projection | 16 | 16 | 16->16 |
| Grid Decoder | 32 | 3 | 32->32->32->3 |
| G2P Query | 16 | 2x8 | 每个 head 为 16->8 |
| G2P Key | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Value | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Output Projection | 16 | 16 | 16->16 |
| Particle Decoder | 32 | 2 | 32->32->32->2 |

---

## 8. 与旧 attn_model 的区别

1. **使用 staggered grid**
   速度采样在 face center，grid token 输入包含上下左右四个 face 的速度。

2. **不使用 PIC/APIC base**
   decoder 输出完整预测值，而不是对标准 transfer 的残差。

3. **不输入 roundtrip error**
   Particle Encoder 输入只有相对 cell center 位置、速度和质量；Grid Encoder 输入只有四个 face 速度和 cell 密度。

4. **cross attention 不使用 kernel 权重**
   邻域由半径 $R$ 决定，权重由 query/key 相似度学习得到，不乘 PIC kernel、APIC kernel 或质量测度。

5. **padding 后并行计算**
   每个方向先找最长 context，把其余 context padding 到同一长度，再用 mask 保证 padding token 的最终 attention 权重为 0。
