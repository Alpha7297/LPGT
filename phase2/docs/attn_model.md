# Learned Particle Grid Transfer 模型设计

## Cross Attention 结构

### 1. 网络结构

两个 Encoder：

* **Particle Encoder**
  将粒子自身特征输入 MLP，得到粒子 latent：

  $$
  z_p=\operatorname{ParticleEncoder}(f_p).
  $$

* **Grid Encoder**
  将网格点自身特征输入 MLP，得到网格 latent：

  $$
  z_i=\operatorname{GridEncoder}(f_i).
  $$

两个局部 Cross Attention 模块：

* **Particle-to-Grid Cross Attention**
  每个网格点作为 Query，查询其局部范围内的所有粒子 token。粒子 token 的 attention 归一化使用物理测度加权的 softmax，物理测度取粒子质量。

* **Grid-to-Particle Cross Attention**
  每个粒子作为 Query，查询其局部范围内的所有网格点 token。

两个 Decoder：

* **Grid Decoder**
  输入网格自身 latent 与由附近粒子 attention 得到的 latent，输出对标准 P2G 结果的速度残差。

* **Particle Decoder**
  输入粒子自身 latent 与由附近网格 attention 得到的 latent，输出对标准 G2P 结果的速度残差。

与 MLP Encoder-Decoder 模型相比，Cross Attention 模型不再通过固定核函数对 latent 做加权平均，而是根据当前网格点、粒子状态以及相对位置，自适应决定每个邻居的重要性。

---

### 2. P2G：粒子信息传递到网格

对于每个网格点 $i$，先通过 Grid Encoder 得到：

$$
z_i=\operatorname{GridEncoder}(f_i).
$$

选取距离该网格点不超过半径 $R$ 的所有粒子：

$$
\mathcal N_p(i)=
\left\{
p\mid |x_p-x_i|<R
\right\}.
$$

每个附近粒子 $p$ 先由 Particle Encoder 得到自身 latent：

$$
z_p=\operatorname{ParticleEncoder}(f_p).
$$

然后把粒子 latent 与该粒子相对网格点的位置结合，得到该粒子相对于网格点 $i$ 的 key 和 value：

$$
k_{ip}=
\operatorname{KeyMLP}
\left(
z_p,
\frac{x_p-x_i}{h}
\right),
$$

$$
v_{ip}=
\operatorname{ValueMLP}
\left(
z_p,
\frac{x_p-x_i}{h}
\right).
$$

网格 latent 作为 query：

$$
q_i=
\operatorname{QueryMLP}(z_i).
$$

令

$$
s_{ip}=
q_i^{\mathsf T}k_{ip}/\sqrt d.
$$

粒子到网格的注意力权重使用以粒子质量为物理测度的 softmax：

$$
\alpha_{ip}
=

\frac{
\mu_p
\exp\left(
s_{ip}
\right)
}{
\sum_{q\in\mathcal N_p(i)}
\mu_q
\exp\left(
s_{iq}
\right)
}.
$$

其中 $\mu_p$ 为粒子 $p$ 的质量。等价地，可以把 $\log\mu_p$ 加到 attention logit 上。

这样做的原因是 attention 应该对物理质量测度归一化，而不是对 token 数量归一化。若把一个质量为 $\mu$ 的粒子拆成 $r$ 个状态相同、质量为 $\mu/r$ 的粒子，质量加权 softmax 中这 $r$ 个粒子的总权重仍与拆分前一致；如果使用普通 softmax，它们的总 numerator 会因为 token 数量变为 $r$ 倍而上升。

本次实验中所有粒子质量一致，因此 $\mu_p$ 在分子和分母中相互抵消，实现时可以略去质量项，退化为普通 softmax。

将所有附近粒子的 value 按注意力权重聚合：

$$
z_i^{p\to g}
=

\sum_{p\in\mathcal N_p(i)}
\alpha_{ip}v_{ip}.
$$

最后把网格自身 latent 与粒子聚合 latent 拼接：

$$
\hat z_i=
[z_i,z_i^{p\to g}],
$$

输入 Grid Decoder，得到残差速度：

$$
\Delta u_i=
s_u
\tanh
\left(
\operatorname{GridDecoder}(\hat z_i)
\right).
$$

标准 P2G 先得到基础网格速度：

$$
u_i^{\mathrm{base}}.
$$

最终网格速度为：

$$
u_i=
u_i^{\mathrm{base}}+\Delta u_i.
$$

第一版仍可沿用 Model 1 的处理：对所有网格残差速度减去平均值，避免网络直接改变整体动量。

---

### 3. G2P：网格信息传递回粒子

对于每个粒子 $p$，先通过 Particle Encoder 得到：

$$
z_p=\operatorname{ParticleEncoder}(f_p).
$$

选取粒子附近半径 $R$ 内的网格点：

$$
\mathcal N_g(p)=
\left\{
i\mid |x_i-x_p|<R
\right\}.
$$

每个网格点先由 Grid Encoder 得到：

$$
z_i=
\operatorname{GridEncoder}(f_i).
$$

将网格 latent 与相对位置结合，生成 key 和 value：

$$
k_{pi}=
\operatorname{KeyMLP}
\left(
z_i,
\frac{x_i-x_p}{h}
\right),
$$

$$
v_{pi}=
\operatorname{ValueMLP}
\left(
z_i,
\frac{x_i-x_p}{h}
\right).
$$

粒子 latent 生成 query：

$$
q_p=
\operatorname{QueryMLP}(z_p).
$$

注意力权重为：

$$
\alpha_{pi}
=

\frac{
\exp\left(
q_p^{\mathsf T}k_{pi}/\sqrt d
\right)
}{
\sum_{j\in\mathcal N_g(p)}
\exp\left(
q_p^{\mathsf T}k_{pj}/\sqrt d
\right)
}.
$$

聚合附近网格信息：

$$
z_p^{g\to p}
=

\sum_{i\in\mathcal N_g(p)}
\alpha_{pi}v_{pi}.
$$

拼接粒子自身 latent 与网格聚合 latent：

$$
\hat z_p=
[z_p,z_p^{g\to p}].
$$

输入 Particle Decoder，得到 G2P 残差：

$$
\Delta v_p=
s_v
\tanh
\left(
\operatorname{ParticleDecoder}(\hat z_p)
\right).
$$

标准 G2P 得到基础粒子速度：

$$
v_p^{\mathrm{base}}.
$$

最终粒子速度为：

$$
v_p=
v_p^{\mathrm{base}}+\Delta v_p.
$$

第一版只修正粒子速度，不输出 affine matrix 或 Hessian。这样可以先单独验证 attention 是否真的改善 G2P，再考虑扩展输出。

---

### 4. 如何处理可变数量的邻居

每个网格点附近的粒子数可以不同，每个粒子附近的网格点数也可以不同。

Attention 天然支持：

$$
|\mathcal N_p(i)|
\neq
|\mathcal N_p(j)|.
$$

实现时，将一个 batch 中不同长度的邻居集合 padding 到相同长度，并用 attention mask 忽略 padding token。

因此网络不需要假设：

* 每个网格点附近恰好有固定数量粒子；
* 每个粒子只连接固定数量网格；
* 每个局部区域必须使用同一个核函数支撑域。

但邻域半径 $R$ 仍需要固定，因为它决定模型的局部感受野。

---

### 5. 优势与问题

#### 优势

1. **邻居数量可以变化**
   不再要求每个网格点附近都有固定数量粒子。

2. **不再完全依赖固定核函数平均**
   标准 PIC/APIC 核函数仍可作为基础 transfer，但 learned 模块不再只能使用同一种固定加权平均。

3. **可以自适应选择重要邻居**
   某些粒子可能处于速度梯度大、粒子分布不均匀或高阶矩病态的区域，attention 可以学习提高它们的权重。

4. **P2G 与 G2P 结构对称**
   两个方向都可以使用“目标点作为 Query，邻域作为 Key/Value”的相同框架。

5. **更适合未来扩展**
   后续可以自然加入粒子邻居 token、网格邻居 token、不同半径邻域或时间 latent。

#### 问题

1. **计算量更大**
   每个 grid node 或粒子都要对附近 token 计算 attention，邻域过大时成本会明显增加。

2. **不自动保证守恒**
   Attention 本身不保证质量、动量或角动量守恒。第一版可以保留标准 PIC/APIC transfer，并只学习残差；之后再考虑更强的守恒结构。

3. **仍然受限于半径$R$**
   该方法仍然受限于半径R，如果直接对所有粒子求ATTN复杂度过高显然不可行，KV Cache长度都是N^2量级
