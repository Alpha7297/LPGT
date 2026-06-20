# Phase 1：随机 Fourier 初值下的 Learned P2G 训练方案

## 1. 目标

本阶段只训练 learned P2G，不训练 learned G2P，不执行 student pressure solve，也不做 student 多步 rollout。

训练目标是：

> 给定周期随机粒子位置和解析 Fourier 初始速度，在 $64\times64$ student 网格上，用 learned P2G 尽量恢复同一粒子初始状态对应的 coarse APIC P2G 速度场。

teacher 不做时间推进。它只用解析 Fourier 速度梯度构造 $C_p^T$，再执行一次 coarse APIC P2G 生成监督标签。student 不读取 $C_p^T$；该状态只用于 target P2G。

本阶段比较三个模型：

| 模型                                           | 输出定义域 | 最终输出                    | 是否需要 grid-to-particle gather |
| ---------------------------------------------- | ---------- | --------------------------- | -------------------------------- |
| Model A：Local Affine P2G                      | 粒子       | 每粒子矩阵 $A_p$            | 否                               |
| Model B：Conservative Grid Momentum Correction | 网格       | 每网格动量修正 $\delta q_g$ | 否                               |
| Model C：Contextual Affine P2G                 | 粒子       | 每粒子矩阵 $A_p$            | 是                               |

---

## 2. 计算域、网格与粒子

### 2.1 周期域

所有位置都定义在二维单位周期域：

$$
\Omega=[0,1)^2.
$$

任意坐标分量在位置更新后都执行：

$$
x\leftarrow x-\lfloor x\rfloor.
$$

因此所有位置始终位于 $[0,1)$。

### 2.2 Teacher 与 student 网格

teacher 网格分辨率为：

$$
N_T=256,
\qquad
\Delta x_T=\frac{1}{N_T}=\frac{1}{256}.
$$

student 网格分辨率为：

$$
N_S=64,
\qquad
\Delta x=\frac{1}{N_S}=\frac{1}{64}.
$$

student 网格中心由两个整数索引 $i,j\in\{0,1,\ldots,63\}$ 表示：

$$
x_{i,j}=
\left(
\left(i+\frac12\right)\Delta x,
\left(j+\frac12\right)\Delta x
\right).
$$

下文把一个 student 网格中心统一记为 $x_g$，其中 $g$ 表示某个二元索引 $(i,j)$。

### 2.3 粒子数、质量与初始位置

teacher 中固定使用：

$$
N_p=4N_T^2=262144
$$

个粒子。

参考密度取：

$$
\rho_0=1.
$$

由于域面积为 $1$，每个粒子质量为：

$$
m_p=\frac{\rho_0}{N_p}=\frac{1}{262144}.
$$

训练开始前，离线生成 $16$ 个周期蓝噪声点集。每个点集恰有 $N_p$ 个点，并且任意两个不同点之间的周期距离不小于：

$$
r_{\rm blue}=\frac{0.7}{512}.
$$

第 $p$ 个蓝噪声点记为 $\widetilde x_p$。每个 teacher 样本从 $16$ 个点集中均匀随机选取一个，并独立采样一个二维平移：

$$
\tau=(\tau_x,\tau_y),
\qquad
\tau_x,\tau_y\sim U[0,1).
$$

初始粒子位置为：

$$
x_p^0=
\left(
\widetilde x_p+\tau
\right)
\bmod 1.
$$

其中 $(\cdot)\bmod1$ 表示对两个坐标分量分别取周期余数。

蓝噪声点集只在离线阶段生成；训练时不在 GPU 上重复运行 Poisson-disk sampler。训练时的随机平移已经足够改变粒子相对 teacher 和 student 网格的亚网格相位。

---

## 3. 随机 Fourier 流函数

### 3.1 目的

每个 teacher 样本都由一个随机、周期、光滑、无散度的初始速度场初始化。

使用流函数 $\psi$ 定义速度：

$$
u_x=\frac{\partial\psi}{\partial y},
\qquad
u_y=-\frac{\partial\psi}{\partial x}.
$$

因此速度自动满足：

$$
\frac{\partial u_x}{\partial x}
+
\frac{\partial u_y}{\partial y}
=0.
$$

本阶段不要求随机初值是 Navier--Stokes 的解析解。teacher 会用完整 `APIC + IDP` 推进该初值。

### 3.2 Fourier 波矢集合

一个 Fourier 波矢记为：

$$
k_\ell=
(k_{\ell,x},k_{\ell,y}),
$$

其中 $k_{\ell,x}$ 和 $k_{\ell,y}$ 都是整数，$\ell$ 是 mode 编号。

定义波矢长度：

$$
|k_\ell|=
\sqrt{k_{\ell,x}^2+k_{\ell,y}^2}.
$$

为避免 $k$ 与 $-k$ 同时出现，只保留半平面：

$$
\mathcal H=
\left\{
(k_x,k_y)\in\mathbb Z^2:
k_x>0
\ \text{或}\
(k_x=0\ \text{且}\ k_y>0)
\right\}.
$$

定义低频候选集合：

$$
\mathcal K_{\rm low}=
\left\{
k\in\mathcal H:
1\leq |k|\leq4
\right\}.
$$

定义高频候选集合：

$$
\mathcal K_{\rm high}=
\left\{
k\in\mathcal H:
5\leq |k|\leq16
\right\}.
$$

每个样本固定使用 $8$ 个 Fourier mode：

- 从 $\mathcal K_{\rm low}$ 中均匀、无放回地随机选取 $4$ 个波矢；
- 从 $\mathcal K_{\rm high}$ 中均匀、无放回地随机选取 $4$ 个波矢。

得到：

$$
k_1,k_2,\ldots,k_8.
$$

这样每条初值同时包含大尺度与接近 student 分辨率极限的结构。最高训练波数为 $16$，其波长为 $1/16$；该波长覆盖 $16$ 个 teacher cells 和 $4$ 个 student cells。

### 3.3 相位与振幅

对每个 $\ell\in\{1,2,\ldots,8\}$，独立采样相位：

$$
\phi_\ell\sim U[0,2\pi).
$$

再独立采样振幅系数：

$$
\xi_\ell\sim U[0.5,1].
$$

定义未归一化流函数振幅：

$$
a_\ell^{\rm raw}
=
\frac{\xi_\ell}
{2\pi |k_\ell|^2}.
$$

这对应速度谱衰减参数 $s=1$：

$$
|u_\ell|
\propto
\frac{1}{|k_\ell|}.
$$

也就是说，高频 mode 不会因为求导而获得更大的速度振幅；相反，单个 mode 的典型速度幅值随波数长度反比减小。

### 3.4 未归一化流函数与速度

对任意位置：

$$
x=(x,y)\in[0,1)^2,
$$

定义第 $\ell$ 个 mode 的相位：

$$
\theta_\ell(x,y)
=
2\pi
\left(
k_{\ell,x}x+k_{\ell,y}y
\right)
+
\phi_\ell.
$$

未归一化流函数为：

$$
\psi^{\rm raw}(x,y)
=
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
\cos\left(
\theta_\ell(x,y)
\right).
$$

对应的未归一化速度为：

$$
u_x^{\rm raw}(x,y)
=
-2\pi
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,y}
\sin\left(
\theta_\ell(x,y)
\right),
$$

$$
u_y^{\rm raw}(x,y)
=
2\pi
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,x}
\sin\left(
\theta_\ell(x,y)
\right).
$$

### 3.5 离散 RMS 速度归一化

固定训练速度尺度：

$$
U_{\rm ref}=1.
$$

在 $256\times256$ teacher 网格中心上计算未归一化速度的离散 RMS。teacher 网格中心为：

$$
x^T_{i,j}=
\left(
\frac{i+\frac12}{256},
\frac{j+\frac12}{256}
\right),
\qquad
i,j\in\{0,1,\ldots,255\}.
$$

定义：

$$
U_{\rm raw}
=
\sqrt{
\frac{1}{256^2}
\sum_{i=0}^{255}
\sum_{j=0}^{255}
\left[
\left(
u_x^{\rm raw}(x^T_{i,j})
\right)^2
+
\left(
u_y^{\rm raw}(x^T_{i,j})
\right)^2
\right]
}.
$$

定义缩放系数：

$$
\gamma=
\frac{U_{\rm ref}}
{U_{\rm raw}+10^{-8}}.
$$

最终流函数与速度为：

$$
\psi(x,y)=
\gamma\psi^{\rm raw}(x,y),
$$

$$
u_x(x,y)=
\gamma u_x^{\rm raw}(x,y),
$$

$$
u_y(x,y)=
\gamma u_y^{\rm raw}(x,y).
$$

因此每个初始样本都满足离散意义下的：

$$
\sqrt{
\frac{1}{256^2}
\sum_{i=0}^{255}
\sum_{j=0}^{255}
\left[
u_x(x^T_{i,j})^2+
u_y(x^T_{i,j})^2
\right]
}
\approx1.
$$

这一步固定了 teacher 的速度尺度和网络输入的速度归一化尺度。随机的 $\xi_\ell$ 只控制不同 mode 之间的相对能量，不再改变整个样本的总速度量级。

### 3.6 速度梯度的明确公式

teacher APIC 初始化需要速度梯度：

$$
C(x,y)=
\begin{bmatrix}
\frac{\partial u_x}{\partial x} &
\frac{\partial u_x}{\partial y}
\\
\frac{\partial u_y}{\partial x} &
\frac{\partial u_y}{\partial y}
\end{bmatrix}.
$$

四个分量由下式直接计算：

$$
\frac{\partial u_x}{\partial x}
=
-4\pi^2\gamma
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,x}k_{\ell,y}
\cos\left(
\theta_\ell(x,y)
\right),
$$

$$
\frac{\partial u_x}{\partial y}
=
-4\pi^2\gamma
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,y}^2
\cos\left(
\theta_\ell(x,y)
\right),
$$

$$
\frac{\partial u_y}{\partial x}
=
4\pi^2\gamma
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,x}^2
\cos\left(
\theta_\ell(x,y)
\right),
$$

$$
\frac{\partial u_y}{\partial y}
=
4\pi^2\gamma
\sum_{\ell=1}^{8}
a_\ell^{\rm raw}
k_{\ell,x}k_{\ell,y}
\cos\left(
\theta_\ell(x,y)
\right).
$$

---

## 4. Teacher 样本生成

### 4.1 初始状态

对每个粒子 $p\in\{1,2,\ldots,N_p\}$，初始速度为：

$$
v_p^0=
\begin{bmatrix}
u_x(x_p^0)\\
u_y(x_p^0)
\end{bmatrix}.
$$

初始 APIC affine state 为：

$$
C_p^0=
C(x_p^0).
$$

这里采用的 APIC 约定是：P2G 中的 affine contribution 写成：

$$
C_p(x_g-x_p).
$$

若实现中的 APIC state 使用了不同缩放或不同矩阵定义，必须在初始化时转换为实现对应的变量；但所有理论 target 都应还原为这个速度梯度语义。

### 4.2 单次 Teacher P2G

每个训练样本直接使用初始状态：

$$
x_p=x_p^0,
\qquad
v_p=v_p^0,
\qquad
C_p^T=C_p^0.
$$

teacher 只在 $64\times64$ coarse grid 上执行一次 APIC P2G，生成
$m_g$、$q_g^{\rm PIC}$ 和 $q_g^T$。实现中三者在同一个 scatter kernel 内
累计，共用完全相同的粒子遍历和插值权重。

teacher 不执行：

```text
时间推进
黏性更新
IDP pressure solve
APIC G2P
粒子位置更新
snapshot 采样
```

teacher P2G 在 `wp.Tape` 外运行，只生成 detached target。随后 Tape 内只执行
一次当前模型的 P2G 和损失计算。

---

## 5. Student P2G 核、PIC baseline 与 coarse APIC target

### 5.1 周期相对位移

对 grid center $x_g$ 与 particle position $x_p$，定义每个坐标分量的周期相对位移：

$$
d_{gp,\alpha}
=
x_{g,\alpha}
-
x_{p,\alpha}
-
\operatorname{round}
\left(
x_{g,\alpha}-x_{p,\alpha}
\right),
\qquad
\alpha\in\{x,y\}.
$$

其中 $\operatorname{round}$ 把实数映射到最近整数。

定义二维位移：

$$
d_{gp}=
(d_{gp,x},d_{gp,y}).
$$

### 5.2 二次 B-spline 权重

定义一维二次 B-spline：

$$
B(r)=
\begin{cases}
\frac34-r^2,
&
0\leq |r|<\frac12,
\\
\frac12
\left(
\frac32-|r|
\right)^2,
&
\frac12\leq |r|<\frac32,
\\
0,
&
|r|\geq\frac32.
\end{cases}
$$

student P2G 权重为：

$$
w_{gp}
=
B
\left(
\frac{d_{gp,x}}{\Delta x}
\right)
B
\left(
\frac{d_{gp,y}}{\Delta x}
\right).
$$

所有下标按周期规则 wrap 到：

$$
\{0,1,\ldots,63\}.
$$

该权重满足：

$$
\sum_gw_{gp}=1,
$$

$$
\sum_gw_{gp}d_{gp}=0.
$$

### 5.3 PIC baseline

student 网格质量为：

$$
m_g=
\sum_{p=1}^{N_p}
w_{gp}m_p.
$$

PIC 动量为：

$$
q_g^{\rm PIC}
=
\sum_{p=1}^{N_p}
w_{gp}m_pv_p.
$$

PIC 速度为：

$$
\hat u_g=
\frac{q_g^{\rm PIC}}
{m_g+10^{-8}}.
$$

网格密度为：

$$
\rho_g=
\frac{m_g}{\Delta x^2}.
$$

### 5.4 Coarse APIC target

监督 target 不从 teacher 的 $256\times256$ 网格速度线性插值得到。

目标直接由当前 teacher 初始粒子样本在 student $64\times64$ 网格上做一次传统 APIC P2G 得到：

$$
q_g^T=
\sum_{p=1}^{N_p}
w_{gp}m_p
\left[
v_p+
C_p^Td_{gp}
\right].
$$

target grid velocity 为：

$$
u_g^T=
\frac{q_g^T}
{m_g+10^{-8}}.
$$

这一定义保证 target 与 student output：

- 使用完全相同的 coarse-grid nodes；
- 使用完全相同的 interpolation weights；
- 使用完全相同的 mass field；
- 都描述 pressure solve 前的 P2G velocity；
- 总线性动量一致。

由于：

$$
\sum_gw_{gp}d_{gp}=0,
$$

有：

$$
\sum_gq_g^T
=
\sum_{p=1}^{N_p}m_pv_p
=
\sum_gq_g^{\rm PIC}.
$$

因此 target 相对 PIC 的总动量修正为零。

---

## 6. 共同输入特征

### 6.1 Diagnostic PIC round-trip

对当前初始样本进行一次不推进位置的普通 PIC G2P gather：

$$
\bar u_p=
\sum_gw_{gp}\hat u_g.
$$

定义 particle round-trip residual：

$$
e_p=
v_p-\bar u_p.
$$

定义 student grid velocity gradient：

$$
\nabla\hat u_g=
\begin{bmatrix}
\frac{
\hat u_{i+1,j,x}-\hat u_{i-1,j,x}
}{
2\Delta x
}
&
\frac{
\hat u_{i,j+1,x}-\hat u_{i,j-1,x}
}{
2\Delta x
}
\\
\frac{
\hat u_{i+1,j,y}-\hat u_{i-1,j,y}
}{
2\Delta x
}
&
\frac{
\hat u_{i,j+1,y}-\hat u_{i,j-1,y}
}{
2\Delta x
}
\end{bmatrix}.
$$

其中：

- $\hat u_{i,j,x}$ 是 grid center $(i,j)$ 的 $x$ 方向速度；
- $\hat u_{i,j,y}$ 是 grid center $(i,j)$ 的 $y$ 方向速度；
- 所有相邻索引都按 $64$ 周期 wrap。

粒子处的速度梯度为：

$$
\nabla\hat u_p=
\sum_gw_{gp}\nabla\hat u_g.
$$

粒子处的密度为：

$$
\rho_p=
\sum_gw_{gp}\rho_g.
$$

令 $c_p$ 为 particle $p$ 所在 student cell 的中心，定义亚网格坐标：

$$
r_p=
\frac{x_p-c_p}{\Delta x}.
$$

因此：

$$
r_p\in
\left[
-\frac12,
\frac12
\right)^2.
$$

### 6.2 9 维 particle feature

每个粒子的输入 feature 定义为：

$$
s_p=
\left[
r_{p,x},
r_{p,y},
\frac{e_{p,x}}{U_{\rm ref}},
\frac{e_{p,y}}{U_{\rm ref}},
\frac{\Delta x}{U_{\rm ref}}
\frac{\partial\hat u_x}{\partial x}\Big|_p,
\frac{\Delta x}{U_{\rm ref}}
\frac{\partial\hat u_x}{\partial y}\Big|_p,
\frac{\Delta x}{U_{\rm ref}}
\frac{\partial\hat u_y}{\partial x}\Big|_p,
\frac{\Delta x}{U_{\rm ref}}
\frac{\partial\hat u_y}{\partial y}\Big|_p,
\frac{\rho_p-\rho_0}{\rho_0}
\right].
$$

其中 $s_p\in\mathbb R^9$。

不输入：

- particle 的绝对位置；
- particle 的绝对速度；
- teacher APIC affine state $C_p^T$；
- teacher 的 pressure；
- teacher 的 fine-grid velocity。

绝对速度已经显式存在于 PIC P2G baseline $q_g^{\rm PIC}$ 中。网络只学习相对于普通 PIC 的 unresolved correction。

---

## 7. 共同编码器与 grid feature

### 7.1 Particle encoder

三种模型都使用：

```text
ParticleEncoder:
9 → 32 → 32 → 16
activation:SiLU
```

对每个 particle：

$$
z_p=
E_{\rm P}(s_p),
\qquad
z_p\in\mathbb R^{16}.
$$

### 7.2 Latent scatter

把 $z_p$ mass-weighted scatter 到 student grid：

$$
Z_g=
\frac{
\sum_{p=1}^{N_p}
w_{gp}m_pz_p
}{
m_g+10^{-8}
}.
$$

其中：

$$
Z_g\in\mathbb R^{16}.
$$

### 7.3 供 Model B 和 Model C 使用的 grid feature

把下列量沿 channel 方向拼接：

$$
X_g=
\left[
Z_g,\;
\frac{\hat u_{g,x}}{U_{\rm ref}},\;
\frac{\hat u_{g,y}}{U_{\rm ref}},\;
\frac{\rho_g-\rho_0}{\rho_0},\;
\frac{m_g}{\rho_0\Delta x^2}
\right].
$$

因此：

$$
X_g\in\mathbb R^{20}.
$$

最后一个通道是 normalized mass occupancy。它与 density error 相关但不完全重复：density error 使用相对于 $\rho_0$ 的偏差，而 occupancy 明确标识当前节点的粒子覆盖量。

---

## 8. Model A：Local Affine P2G

### 8.1 结构

```text
s_p
→ ParticleEncoder
→ z_p
→ P2GParticleDecoder-A
→ A_p
→ affine P2G
```

decoder 为：

```text
P2GParticleDecoder-A:
16 → 32 → 32 → 4
activation:SiLU
```

定义 raw matrix：

$$
\widetilde A_p=
D_A(z_p),
\qquad
\widetilde A_p\in\mathbb R^{2\times2}.
$$

定义最大 affine scale：

$$
A_{\max}=
\frac{2U_{\rm ref}}{\Delta x}.
$$

模型输出：

$$
A_p=
A_{\max}
\tanh
\left(
\widetilde A_p
\right).
$$

双曲正切对矩阵逐元素作用。

输出层权重和输出层偏置都初始化为零，因此初始时：

$$
A_p=0.
$$

### 8.2 Learned affine P2G

Model A 的 learned momentum 为：

$$
q_g^A=
\sum_{p=1}^{N_p}
w_{gp}m_p
\left[
v_p+A_pd_{gp}
\right].
$$

Model A 的速度为：

$$
u_g^A=
\frac{q_g^A}
{m_g+10^{-8}}.
$$

由于一阶矩条件：

$$
\sum_gw_{gp}d_{gp}=0,
$$

Model A 自动满足：

$$
\sum_gq_g^A=
\sum_{p=1}^{N_p}m_pv_p.
$$

当 $A_p=0$ 时：

$$
q_g^A=q_g^{\rm PIC},
\qquad
u_g^A=\hat u_g.
$$

Model A 是最小的 particle-affine baseline。它检验：仅依赖单粒子 diagnostics，能否预测足以改善 coarse P2G 的 affine correction。

---

## 9. Model B：Conservative Grid Momentum Correction

### 9.1 结构

```text
s_p
→ ParticleEncoder
→ z_p
→ latent scatter
→ X_g
→ GridCNN-B
→ h_g^B
→ GridDecoder-B
→ raw momentum correction
→ total-momentum projection
→ q_g^PIC+δq_g
```

GridCNN-B 使用周期卷积：

```text
GridCNN-B:
CircularConv(20,32,3)
SiLU
ResidualBlock(32) × 4
CircularConv(32,16,3)
```

定义：

$$
h_g^B=
\mathcal C_B(X)_g,
\qquad
h_g^B\in\mathbb R^{16}.
$$

pointwise decoder 为：

```text
GridDecoder-B:
16 → 32 → 32 → 2
activation:SiLU
```

定义：

$$
\widetilde{\delta u}_g=
D_B(h_g^B),
\qquad
\widetilde{\delta u}_g\in\mathbb R^2.
$$

### 9.2 Raw correction 与动量投影

定义 raw momentum correction：

$$
\widetilde{\delta q}_g=
m_gU_{\rm ref}
\tanh
\left(
\widetilde{\delta u}_g
\right).
$$

定义总质量：

$$
M=
\sum_gm_g.
$$

定义 raw correction 的总动量：

$$
\Delta P=
\sum_g
\widetilde{\delta q}_g.
$$

定义投影后的 correction：

$$
\delta q_g=
\widetilde{\delta q}_g
-
\frac{m_g}{M+10^{-8}}
\Delta P.
$$

于是严格有：

$$
\sum_g\delta q_g=0.
$$

最终动量与速度为：

$$
q_g^B=
q_g^{\rm PIC}+\delta q_g,
$$

$$
u_g^B=
\frac{q_g^B}
{m_g+10^{-8}}.
$$

因此：

$$
\sum_gq_g^B=
\sum_{p=1}^{N_p}m_pv_p.
$$

Model B 的输出层零初始化时：

$$
\widetilde{\delta q}_g=0,
\qquad
\delta q_g=0,
$$

所以它严格退化为普通 PIC。

Model B 不输出 particle affine matrix。它是直接在 grid 上学习 conservative momentum correction 的 baseline。

---

## 10. Model C：Contextual Affine P2G

### 10.1 结构

```text
s_p
→ ParticleEncoder
→ z_p
→ latent scatter
→ X_g
→ ParticleCNN-C
→ h_g^C
→ gather
→ h_p^C
→ P2GParticleDecoder-C
→ A_p
→ affine P2G
```

ParticleCNN-C 使用与 Model B 相同的层数、通道数和感受野，但参数独立：

```text
ParticleCNN-C:
CircularConv(20,32,3)
SiLU
ResidualBlock(32) × 4
CircularConv(32,16,3)
```

定义：

$$
h_g^C=
\mathcal C_C(X)_g,
\qquad
h_g^C\in\mathbb R^{16}.
$$

把 grid context gather 回 particle：

$$
h_p^C=
\sum_gw_{gp}h_g^C.
$$

### 10.2 Particle decoder 与 affine output

decoder 为：

```text
P2GParticleDecoder-C:
32 → 32 → 32 → 4
activation:SiLU
```

定义：

$$
\widetilde A_p=
D_C
\left(
[z_p,h_p^C]
\right),
\qquad
\widetilde A_p\in\mathbb R^{2\times2}.
$$

输出为：

$$
A_p=
A_{\max}
\tanh
\left(
\widetilde A_p
\right),
$$

其中：

$$
A_{\max}=
\frac{2U_{\rm ref}}{\Delta x}.
$$

Model C 使用与 Model A 完全相同的 affine parameterization、输出尺度和 affine regularizer。

### 10.3 Learned P2G

Model C 的 momentum 为：

$$
q_g^C=
\sum_{p=1}^{N_p}
w_{gp}m_p
\left[
v_p+A_pd_{gp}
\right].
$$

速度为：

$$
u_g^C=
\frac{q_g^C}
{m_g+10^{-8}}.
$$

因此：

$$
\sum_gq_g^C=
\sum_{p=1}^{N_p}m_pv_p.
$$

Model C 与 Model A 的区别只有一点：Model C 允许每粒子 $A_p$ 依赖通过 CNN 得到的邻域 particle/grid context。

若不做 gather，CNN 输出只能留在 grid 上，模型就不再是 particle-affine P2G，而会退化为类似 Model B 的 grid-side correction。

---

## 11. 损失函数

### 11.1 主损失

对任一模型 $M\in\{A,B,C\}$，把其输出速度记为 $u_g^M$。

主损失是 mass-weighted grid velocity L2：

$$
\mathcal L_v^M=
\frac{
\sum_g
m_g
\left[
\left(
\frac{
u_{g,x}^M-u_{g,x}^T
}{
U_{\rm ref}
}
\right)^2
+
\left(
\frac{
u_{g,y}^M-u_{g,y}^T
}{
U_{\rm ref}
}
\right)^2
\right]
}{
\sum_gm_g+10^{-8}
}.
$$

这里的质量加权确保高粒子覆盖节点承担更高权重。它不是 occupancy mask；所有节点依然参与指标计算。

### 11.2 Affine 模型正则化

对 Model A 和 Model C，定义：

$$
\mathcal L_A=
\frac{1}{N_p}
\sum_{p=1}^{N_p}
\sum_{\alpha\in\{x,y\}}
\sum_{\beta\in\{x,y\}}
\left(
\frac{
\Delta xA_{p,\alpha\beta}
}{
U_{\rm ref}
}
\right)^2.
$$

训练损失为：

$$
\mathcal L^A=
\mathcal L_v^A+
10^{-4}\mathcal L_A,
$$

$$
\mathcal L^C=
\mathcal L_v^C+
10^{-4}\mathcal L_A.
$$

### 11.3 Grid correction 模型正则化

对 Model B，定义：

$$
\mathcal L_q=
\frac{1}{64^2}
\sum_g
\left[
\left(
\frac{
\delta q_{g,x}
}{
\rho_0\Delta x^2U_{\rm ref}
}
\right)^2
+
\left(
\frac{
\delta q_{g,y}
}{
\rho_0\Delta x^2U_{\rm ref}
}
\right)^2
\right].
$$

训练损失为：

$$
\mathcal L^B=
\mathcal L_v^B+
10^{-4}\mathcal L_q.
$$

---

## 12. 数据划分

随机数生成器只初始化一次，之后连续取样；不能每个 epoch 用相同 seed 重置。

使用三套独立随机数种子：

| 用途         | 随机种子 |
| ------------ | -------: |
| 训练数据     |        0 |
| 验证数据     |        1 |
| IID 测试数据 |        2 |

训练数据按需在线生成。验证和测试各预先固定 $128$ 个 teacher 初始样本，以便不同 checkpoint 的比较完全一致。

所有训练、验证和测试样本都使用：

- $4$ 个 $\mathcal K_{\rm low}$ mode；
- $4$ 个 $\mathcal K_{\rm high}$ mode；
- 相同的 $U_{\rm ref}=1$；
- 不同 Fourier mode、phase、amplitude、蓝噪声点集和随机平移。

### 12.1 Fourier OOD 测试

额外构造一个 Fourier-only OOD 测试集。保持低频 mode 不变，但把高频 mode 改为：

$$
17\leq |k|\leq20.
$$

该 OOD 集同样使用 $4$ 个低频 mode 和 $4$ 个高频 mode。它测试模型是否只记住训练时的频率范围。

---

## 13. 训练顺序

三种模型独立训练。为保证比较公平：

- 不把 Model A 的参数复制给 Model C；
- 不共享 Model B 与 Model C 的 CNN 参数；
- 三种模型使用完全相同的 teacher 初始样本生成规则；
- 三种模型使用完全相同的 optimizer 和总更新次数；
- 每个模型的最后输出层都从零初始化。

训练顺序为：

```text
Step 0：验证 PIC baseline、coarse APIC target 和守恒关系
Step 1：训练 Model A
Step 2：训练 Model B
Step 3：训练 Model C
Step 4：比较 IID、Fourier OOD 和不同蓝噪声相位结果
```

### 13.1 Step 0：不训练时的验证

必须先验证：

$$
\sum_gq_g^{\rm PIC}
=
\sum_{p=1}^{N_p}m_pv_p,
$$

$$
\sum_gq_g^T
=
\sum_{p=1}^{N_p}m_pv_p.
$$

数值误差应仅为浮点累加误差。

还必须验证：

- Model A 与 Model C 在输出层全零时，逐元素等于 PIC；
- Model B 在输出层全零时，逐元素等于 PIC；
- $u_g^T$ 与 $u_g^M$ 都定义在同一组 $64\times64$ grid centers；
- $m_g$、$q_g^{\rm PIC}$、$q_g^T$ 使用同一组 $w_{gp}$；
- 三个模型的所有可训练参数在固定样本上都能获得有限且非零的梯度。

### 13.2 每次 optimizer update 的 batch

每次 optimizer update 使用 $4$ 个独立生成的初始样本。

对于第 $b$ 个样本，$b\in\{1,2,3,4\}$，计算对应损失：

$$
\mathcal L_b^M.
$$

该 update 的总损失为：

$$
\mathcal L_{\rm batch}^M=
\frac14
\sum_{b=1}^{4}
\mathcal L_b^M.
$$

实现上顺序处理四个样本，并把四次梯度累积后再执行一次 `optimizer.step()`；这样不需要同时把四份 $262144$ 粒子数据保存在显存中。

### 13.3 优化器与学习率

所有模型使用 AdamW：

```text
learning rate:0.001
beta1:0.9
beta2:0.999
epsilon:1e-8
weight decay:1e-5
global gradient norm clip:1.0
```

每个模型最多训练：

$$
60000
$$

次 optimizer update。

学习率 schedule：

```text
update 1 to 30000:0.001
update 30001 to 45000:0.0003
update 45001 to 60000:0.0001
```

每 $1000$ 次 update 在固定 validation 样本上评估一次。

若验证主损失连续 $10$ 次评估没有改善，则停止当前模型训练，并恢复验证损失最低的 checkpoint。

---

## 14. 单个训练 update 的精确流程

对一个模型 $M$，一次 update 的完整过程为：

```text
loss_sum=0

repeat 4 times:
    1. 使用训练 RNG 生成一个随机 Fourier 初值
    2. 随机选择一个预生成蓝噪声点集，并采样随机周期平移
    3. 在 Tape 外根据解析速度和速度梯度初始化 v_p 与 C_p^T
    4. 在 Tape 外执行一次 teacher coarse APIC P2G，并同时计算:
       m_g,q_g^PIC,u_hat_g,rho_g,
       u_bar_p,e_p,grad_u_hat_p,rho_p,r_p,
       q_g^T,u_g^T
    5. 在 Tape 内运行 Model M 的一次 learned P2G 前向传播
    6. 计算该样本的 L_b^M
    7. 对 L_b^M 反传，并把参数梯度累积到当前 batch

optimizer.step()
clear all parameter gradients
```

Phase 1 的 Tape 内不包含：

```text
teacher pressure solve
teacher G2P
student pressure solve
student G2P
student position update
student multi-step rollout
```

因此 Phase 1 的反向传播只穿过一次 selected P2G model。

---

## 15. 训练指标

### 15.1 主指标

每个模型报告：

$$
E_{\rm weighted}^M=
\mathcal L_v^M.
$$

### 15.2 无权全网格误差

额外报告：

$$
E_{\rm unweighted}^M=
\frac{1}{64^2}
\sum_g
\left[
\left(
\frac{
u_{g,x}^M-u_{g,x}^T
}{
U_{\rm ref}
}
\right)^2
+
\left(
\frac{
u_{g,y}^M-u_{g,y}^T
}{
U_{\rm ref}
}
\right)^2
\right].
$$

这个指标不能替代主损失，但它能揭示模型是否只在高质量节点改善。

### 15.3 相对 PIC 改善率

定义 PIC 的 weighted error：

$$
E_{\rm PIC}=
\frac{
\sum_g
m_g
\left[
\left(
\frac{
\hat u_{g,x}-u_{g,x}^T
}{
U_{\rm ref}
}
\right)^2
+
\left(
\frac{
\hat u_{g,y}-u_{g,y}^T
}{
U_{\rm ref}
}
\right)^2
\right]
}{
\sum_gm_g+10^{-8}
}.
$$

对任一模型 $M$，定义改善率：

$$
I^M=
1-
\frac{
E_{\rm weighted}^M
}{
E_{\rm PIC}+10^{-8}
}.
$$

其中：

- $I^M>0$ 表示优于 PIC；
- $I^M=0$ 表示与 PIC 相同；
- $I^M<0$ 表示劣于 PIC。

### 15.4 守恒误差

对任一模型 $M$，报告：

$$
E_{\rm momentum}^M=
\left\|
\sum_gq_g^M-
\sum_{p=1}^{N_p}m_pv_p
\right\|_2.
$$

该误差应接近浮点累加误差，而不应随训练明显变大。

### 15.5 覆盖与输出统计

每次 validation 还记录：

$$
m_{\min}=
\min_gm_g,
$$

$$
m_{1\%}=
\text{all }m_g\text{ 的第 }1\%\text{分位数},
$$

以及：

- Model A / C 中 $\Delta xA_p/U_{\rm ref}$ 的均值、标准差和最大绝对值；
- Model A / C 中 `tanh` 输出绝对值大于 $0.95$ 的元素比例；
- Model B 中 $\delta q_g$ 的均值、标准差和最大绝对值；
- Model B 的投影前后总动量 correction。

这些指标用于判断模型是否靠少数极端 correction 降低 loss。

---

## 16. 最低验收条件

每个模型在进入下一阶段前都必须满足：

1. 固定小数据集上能够稳定过拟合，训练损失明显下降；
2. IID validation 上的 $I^M$ 为正；
3. Fourier OOD validation 上的 $I^M$ 不显著转为负；
4. $E_{\rm momentum}^M$ 接近浮点误差；
5. 输出不长期大面积 `tanh` 饱和；
6. 无权误差和质量加权误差的趋势不完全矛盾；
7. 改善不只出现在某一个蓝噪声点集或某一类 Fourier 初值。

三种模型的结果按以下逻辑解释：

| 结果                            | 可支持的结论                                                 |
| ------------------------------- | ------------------------------------------------------------ |
| Model A 优于 PIC                | 单粒子 local feature 已含有可预测的 APIC-like transfer information |
| Model C 优于 Model A            | 邻域 particle/grid context 对预测每粒子 affine matrix 有额外信息 |
| Model B 优于 A 与 C             | 当前单步 P2G target 更适合 grid-side conservative correction |
| Model C 接近或优于 Model B      | 邻域 context 有价值，同时 particle-affine representation 没有明显性能损失 |
| 三种模型都接近 PIC              | 不能直接推出 learned P2G 无效；先检查 target、feature、output scale、blue-noise coverage 和 teacher 初始样本质量 |
| IID 有改善但 Fourier OOD 无改善 | 网络可能记住训练频带，而非学习可泛化的 transfer rule         |

---

## 17. 本阶段结束后的决策

Phase 1 结束后，不直接选择 validation loss 最小的模型进入 learned G2P。

优先选择同时满足下列条件的模型：

1. 在 IID 和 Fourier OOD 上都稳定优于 PIC；
2. 严格保持总线性动量；
3. 对蓝噪声点集与随机平移不过度敏感；
4. 输出具有可解释的后续闭环语义。

因此：

- 若 Model C 接近或优于 Model B，优先把 Model C 带入 Phase 2，因为它仍通过 particle affine contribution 执行 P2G；
- 若只有 Model B 有效，先把它保留为强 grid-side P2G baseline，不应直接把它解释为完整的 APIC-like learned transfer；
- 若 Model A 已经接近 Model C，Phase 2 可以优先使用更便宜的 Model A，再判断邻域 CNN 是否值得保留。
