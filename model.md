# Pure Attention Staggered Grid Transfer 模型设计

## 1. 总体设定

本模型使用 kernel transfer 给出局部低阶 velocity baseline，再用 attention 学习 velocity residual。当前版本只建模速度传递，网络输入、网络输出和训练目标都不包含密度通道或粒子质量通道。

P2G 和 G2P 都使用同一个固定支撑半径：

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
* 上下两条水平边保存 $y$ 方向速度。

对 cell $i$，四个 face 速度记为：

$$
u^x_{i,L},
u^x_{i,R},
u^y_{i,D},
u^y_{i,U}.
$$

为了避免同一条 face 被两个 cell 重复预测，本文仍约定每个 cell 拥有自己的右侧 $x$-face 和上侧 $y$-face：

$$
c_i^x=c_i+\left(\frac h2,0\right),
\quad
c_i^y=c_i+\left(0,\frac h2\right).
$$

对应的两个 P2G 目标为：

$$
y_i^x=u^x_{i,R}\in\mathbb R,
\quad
y_i^y=u^y_{i,U}\in\mathbb R.
$$

粒子 $p$ 的状态只包含位置和速度：

$$
x_p,\quad
v_p=(v^x_p,v^y_p).
$$

所有速度默认使用训练集统一尺度做无量纲化。下面公式只写维度和结构，不把归一化常数展开。

---

## 2. Particle Encoder

每个粒子先找到自己所在的 cell，cell center 记为 $c(p)$。Particle Encoder 的输入为：

$$
f_p=
\left[
\frac{x_p-c(p)}{h},
v^x_p,
v^y_p
\right]
\in\mathbb R^4.
$$

维度分解为：

$$
2+2=4.
$$

Particle Encoder 输出 16 维粒子 latent：

$$
z_p=
\operatorname{ParticleEncoder}(f_p)
\in\mathbb R^{16}.
$$

MLP 结构为：

$$
4\to32\to32\to16.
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
W^p_0:\mathbb R^4\to\mathbb R^{32},
\quad
W^p_1:\mathbb R^{32}\to\mathbb R^{32},
\quad
W^p_2:\mathbb R^{32}\to\mathbb R^{16}.
$$

---

## 3. Grid and Face Encoders

G2P 仍使用 cell-centered grid token。每个 cell 的输入包括上下左右四个 face 的标量速度：

$$
f_i^g=
\left[
u^x_{i,L},
u^x_{i,R},
u^y_{i,D},
u^y_{i,U}
\right]
\in\mathbb R^4.
$$

Cell Grid Encoder 输出 16 维 grid latent：

$$
z_i^g=
\operatorname{CellGridEncoder}(f_i^g)
\in\mathbb R^{16}.
$$

MLP 结构为：

$$
4\to32\to32\to16.
$$

P2G 不再使用 cell token 同时预测两个 face，而是拆成两个 face target branch。

### X-face Encoder

$x$-face branch 的 target 是 cell $i$ 拥有的右侧 $x$-face，target center 为 $c_i^x$。输入只使用该 face 的 kernel velocity baseline：

$$
f_i^x=
\left[
u^{x,K}_{i,R}
\right]
\in\mathbb R^1.
$$

XFace Encoder 输出：

$$
z_i^x=
\operatorname{XFaceEncoder}(f_i^x)
\in\mathbb R^{16}.
$$

MLP 结构为：

$$
1\to32\to16.
$$

### Y-face Encoder

$y$-face branch 的 target 是 cell $i$ 拥有的上侧 $y$-face，target center 为 $c_i^y$。输入只使用该 face 的 kernel velocity baseline：

$$
f_i^y=
\left[
u^{y,K}_{i,U}
\right]
\in\mathbb R^1.
$$

YFace Encoder 输出：

$$
z_i^y=
\operatorname{YFaceEncoder}(f_i^y)
\in\mathbb R^{16}.
$$

MLP 结构为：

$$
1\to32\to16.
$$

XFace Encoder 和 YFace Encoder 第一版不共享参数，也不使用 hidden residual。这样可以单独诊断两个 MAC 分量的误差。

---

## 4. Cross Attention 公共结构

P2G face branch 使用 single-head cross attention。每个 face branch 的 attention 输出保持 16 维：

$$
H_{\mathrm{P2G}}=1,
\quad
d_k^{\mathrm{P2G}}=16.
$$

G2P branch 保持 two-head cross attention：

$$
H_{\mathrm{G2P}}=2,
\quad
d_k^{\mathrm{G2P}}=8.
$$

这里 $H$ 是 head 数，$d_k$ 是 key/query 维度。P2G 每个 face branch 只预测一个标量 residual，因此不使用多 head 拆分；G2P 仍用两个 head 拼接成 16 维 attention 输出。

每个 attention 单元计算：

$$
s_{ab}
=
\frac{
\left(q_a\right)^{\mathsf T}
k_{ab}
}{
\sqrt{d_k}
}.
$$

本模型的 cross attention 不使用 kernel 权重。kernel 只用于构造 velocity baseline；attention 权重只由 query/key 相似度和 mask 决定。

对每个 batch，先统计当前方向所有 target token 的最长邻域长度：

$$
L_{\max}
=
\max_t
|\mathcal N(t)|.
$$

所有较短邻域都 padding 到 $L_{\max}$。padding slot 不参与 softmax。实现时直接在 score 上加 additive mask：

$$
\bar s_{t\ell}
=
\begin{cases}
s_{t\ell},&\ell\text{ 是有效邻居},\\
-\infty,&\ell\text{ 是 padding}.
\end{cases}
$$

attention 权重是 masked score 上的普通 softmax：

$$
\alpha_{t\ell}
=
\frac{
\exp(\bar s_{t\ell})
}{
\sum_r
\exp(\bar s_{tr})
}.
$$

若某个 target 没有有效邻居，则该方向的 attention 输出置为 0，只保留 target 自身 latent 进入 decoder。

---

## 5. Particle-to-Grid Cross Attention

P2G 方向中，target 不再是 cell，而是两个 MAC face branch：

```text
x-face branch: target/query 在 x-face center，输出一个 x-face velocity residual
y-face branch: target/query 在 y-face center，输出一个 y-face velocity residual
```

两个 branch 的结构相同，但参数独立。

### 5.1 X-face Branch

对 cell $i$ 拥有的右侧 $x$-face，邻域定义为：

$$
\mathcal N_p^x(i)
=
\left\{
p\mid
\|x_p-c_i^x\|<R
\right\}.
$$

每个邻居粒子相对当前 $x$-face center 的位置为：

$$
r^x_{ip}
=
\frac{x_p-c_i^x}{h}
\in\mathbb R^2.
$$

XFace latent 作为 query 输入：

$$
z_i^x\in\mathbb R^{16}.
$$

single-head query projection 为：

$$
q_i^x
=
W_{Q,x}z_i^x+b_{Q,x}
\in\mathbb R^{16}.
$$

Particle latent 与相对位置拼接：

$$
a^x_{ip}
=
\left[
z_p,
r^x_{ip}
\right]
\in\mathbb R^{18}.
$$

single-head key/value projection 为：

$$
k_{ip}^x
=
W_{K,x}a^x_{ip}+b_{K,x}
\in\mathbb R^{16},
$$

$$
v_{ip}^x
=
W_{V,x}a^x_{ip}+b_{V,x}
\in\mathbb R^{16}.
$$

attention score 和归一化权重为：

$$
s_{ip}^x
=
\frac{
\left(q_i^x\right)^{\mathsf T}
k_{ip}^x
}{
\sqrt{16}
},
$$

$$
\bar s_{ip}^x
=
\begin{cases}
s_{ip}^x,&p\in\mathcal N_p^x(i),\\
-\infty,&p\text{ 是 padding}.
\end{cases}
$$

$$
\alpha_{ip}^x
=
\frac{
\exp(\bar s_{ip}^x)
}{
\sum_q
\exp(\bar s_{iq}^x)
},
$$

$$
o_i^{p\to x}
=
\sum_{p\in\mathcal N_p^x(i)}
\alpha_{ip}^x v_{ip}^x
\in\mathbb R^{16}.
$$

output projection 保持维度不变：

$$
\tilde o_i^{p\to x}
=
W_{O,x}o_i^{p\to x}+b_{O,x}
\in\mathbb R^{16},
\quad
16\to16.
$$

XFace Decoder 的输入是 face latent 与 attention 输出：

$$
\hat z_i^x
=
\left[
z_i^x,
\tilde o_i^{p\to x}
\right]
\in\mathbb R^{32}.
$$

XFace Decoder 是 FFN：

$$
32\to32\to32\to1.
$$

XFace Decoder 输出一个标量 residual：

$$
\Delta u^x_{i,R}
=
\operatorname{XFaceDecoder}(\hat z_i^x)
\in\mathbb R.
$$

最终 $x$-face 输出为：

$$
u^x_{i,R}
=
u^{x,K}_{i,R}
+
\Delta u^x_{i,R}.
$$

### 5.2 Y-face Branch

对 cell $i$ 拥有的上侧 $y$-face，邻域定义为：

$$
\mathcal N_p^y(i)
=
\left\{
p\mid
\|x_p-c_i^y\|<R
\right\}.
$$

每个邻居粒子相对当前 $y$-face center 的位置为：

$$
r^y_{ip}
=
\frac{x_p-c_i^y}{h}
\in\mathbb R^2.
$$

YFace latent 作为 query 输入：

$$
z_i^y\in\mathbb R^{16}.
$$

single-head query projection 为：

$$
q_i^y
=
W_{Q,y}z_i^y+b_{Q,y}
\in\mathbb R^{16}.
$$

Particle latent 与相对位置拼接：

$$
a^y_{ip}
=
\left[
z_p,
r^y_{ip}
\right]
\in\mathbb R^{18}.
$$

single-head key/value projection 为：

$$
k_{ip}^y
=
W_{K,y}a^y_{ip}+b_{K,y}
\in\mathbb R^{16},
$$

$$
v_{ip}^y
=
W_{V,y}a^y_{ip}+b_{V,y}
\in\mathbb R^{16}.
$$

attention score 和归一化权重为：

$$
s_{ip}^y
=
\frac{
\left(q_i^y\right)^{\mathsf T}
k_{ip}^y
}{
\sqrt{16}
},
$$

$$
\bar s_{ip}^y
=
\begin{cases}
s_{ip}^y,&p\in\mathcal N_p^y(i),\\
-\infty,&p\text{ 是 padding}.
\end{cases}
$$

$$
\alpha_{ip}^y
=
\frac{
\exp(\bar s_{ip}^y)
}{
\sum_q
\exp(\bar s_{iq}^y)
},
$$

$$
o_i^{p\to y}
=
\sum_{p\in\mathcal N_p^y(i)}
\alpha_{ip}^y v_{ip}^y
\in\mathbb R^{16}.
$$

output projection 保持维度不变：

$$
\tilde o_i^{p\to y}
=
W_{O,y}o_i^{p\to y}+b_{O,y}
\in\mathbb R^{16},
\quad
16\to16.
$$

YFace Decoder 的输入是 face latent 与 attention 输出：

$$
\hat z_i^y
=
\left[
z_i^y,
\tilde o_i^{p\to y}
\right]
\in\mathbb R^{32}.
$$

YFace Decoder 是 FFN：

$$
32\to32\to32\to1.
$$

YFace Decoder 输出一个标量 residual：

$$
\Delta u^y_{i,U}
=
\operatorname{YFaceDecoder}(\hat z_i^y)
\in\mathbb R.
$$

最终 $y$-face 输出为：

$$
u^y_{i,U}
=
u^{y,K}_{i,U}
+
\Delta u^y_{i,U}.
$$

### 5.3 P2G 输出打包

两个 branch 输出后，按 MAC grid 拥有关系打包回 staggered grid：

$$
y_i^{p\to g}
=
\left(
u^x_{i,R},
u^y_{i,U}
\right)
\in\mathbb R^2.
$$

P2G loss 只对 staggered face velocity 计算：

$$
L_u
=
\frac1{N_g}
\sum_i
\left[
\left(u^x_{i,R}-u^{x,*}_{i,R}\right)^2
+
\left(u^y_{i,U}-u^{y,*}_{i,U}\right)^2
\right].
$$

---

## 6. Grid-to-Particle Cross Attention

G2P 方向中，target 是粒子，context 是粒子局部半径 $R=1.5h$ 内的 grid cell token。这里的 grid cell token 仍使用 cell center。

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

Grid latent 与相对位置拼接：

$$
a_{pi}
=
\left[
z_i^g,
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
\bar s_{pi}^{(h)}
=
\begin{cases}
s_{pi}^{(h)},&i\in\mathcal N_g(p),\\
-\infty,&i\text{ 是 padding}.
\end{cases}
$$

$$
\alpha_{pi}^{(h)}
=
\frac{
\exp(\bar s_{pi}^{(h)})
}{
\sum_j
\exp(\bar s_{pj}^{(h)})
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

output projection 保持维度不变：

$$
\tilde o_p^{g\to p}
=
W_{O,p}o_p^{g\to p}+b_{O,p}
\in\mathbb R^{16},
\quad
16\to16.
$$

G2P 先由当前 staggered grid 速度经过 kernel 插值得到粒子 velocity baseline：

$$
v_p^K
=
\operatorname{KernelG2P}(u^g,x_p).
$$

随后令当前粒子速度先等于该 baseline。Particle Encoder 使用 baseline 粒子速度编码，Cell Grid Encoder 使用输入 grid 速度编码。cross attention 连接 particle baseline token 和 grid token，decoder 只输出对 baseline 的 residual。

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

Particle Decoder 输出粒子两个速度分量的 residual：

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
v_p^K
+
\Delta v_p.
$$

G2P loss 为：

$$
L_p
=
\frac1{N_p}
\sum_p
\left\|
v_p-v_p^*
\right\|_2^2.
$$

---

## 7. 当前训练与评估设定

主训练每个 epoch 固定使用 1 个样本，不使用 minibatch。训练样本只构造速度监督，不构造额外标量监督。

训练中的一次 P2G 监督：

1. 粒子速度使用解析速度；
2. 用 kernel P2G 得到两个 staggered face velocity baseline；
3. x-face branch 使用 x-face center 构造邻域和相对位置，输出 $\Delta u^x_{i,R}$；
4. y-face branch 使用 y-face center 构造邻域和相对位置，输出 $\Delta u^y_{i,U}$；
5. P2G velocity loss 相对解析 staggered grid 速度计算。

训练中的一次 G2P 监督：

1. grid 速度使用解析 staggered grid 速度；
2. 用 kernel G2P 得到 particle velocity baseline；
3. attention 输出 particle velocity residual；
4. particle velocity loss 相对解析粒子速度计算。

eval 使用串行路径：

```text
analytic grid velocity
-> kernel G2P baseline
-> G2P attention residual
-> corrected particle velocity
-> kernel P2G baseline
-> x-face/y-face P2G attention residual
-> corrected staggered grid velocity
```

最终训练目标为：

$$
L=L_p+L_u.
$$

---

## 8. 网络输入输出汇总

| 模块 | 输入 | 输出 | 结构 |
|---|---:|---:|---|
| Particle Encoder | 4 | 16 | 4->32->32->16 |
| Cell Grid Encoder | 4 | 16 | 4->32->32->16 |
| XFace Encoder | 1 | 16 | 1->32->16，无 hidden residual |
| YFace Encoder | 1 | 16 | 1->32->16，无 hidden residual |
| P2G-X Query | 16 | 16 | single-head 16->16 |
| P2G-X Key | 18 | 16 | single-head 18->16 |
| P2G-X Value | 18 | 16 | single-head 18->16 |
| P2G-X Output Projection | 16 | 16 | 16->16 |
| XFace Decoder | 32 | 1 | 32->32->32->1，输出 x-face velocity residual |
| P2G-Y Query | 16 | 16 | single-head 16->16 |
| P2G-Y Key | 18 | 16 | single-head 18->16 |
| P2G-Y Value | 18 | 16 | single-head 18->16 |
| P2G-Y Output Projection | 16 | 16 | 16->16 |
| YFace Decoder | 32 | 1 | 32->32->32->1，输出 y-face velocity residual |
| G2P Query | 16 | 2x8 | 每个 head 为 16->8 |
| G2P Key | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Value | 18 | 2x8 | 每个 head 为 18->8 |
| G2P Output Projection | 16 | 16 | 16->16 |
| Particle Decoder | 32 | 2 | 32->32->32->2，输出 particle velocity residual |
