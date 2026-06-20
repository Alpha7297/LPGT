# Learned P2G/G2P Correction for 2D PIC Fluid

## 1. 目标

构建一个不使用 IDP 的 `PIC + Neural Transfer` student，使其在周期边界二维流体中尽量接近 `APIC + IDP` teacher。

核心不是让网络在网格上事后修正速度场，而是同时学习：

1. 粒子信息如何更准确地传递到网格，即 learned P2G；
2. 网格演化后的信息如何更准确地回到粒子，即 learned G2P。

整体流程：

$$
\text{particle state}
\rightarrow
\text{learned P2G}
\rightarrow
\text{PIC grid solver}
\rightarrow
\text{learned G2P}
\rightarrow
\text{next particle state}
$$

其中：

- Student：PIC grid solver，不使用 IDP；
- Teacher：APIC + IDP；
- 边界：二维周期边界；
- 第一版不引入 $C_p$ 或 LSTM hidden state；
- 所有网络每一步重新根据当前粒子/网格状态预测 correction。

------

## 2. 研究假设

PIC 的 P2G/G2P 往返会造成局部速度结构的平滑与混合。

对当前粒子状态 $(x_p,v_p)$，先做一次不推进时间的标准 PIC round-trip：

$$
(x_p,v_p)
\overset{\mathrm{PIC\ P2G}}{\longrightarrow}
\hat u_g
\overset{\mathrm{PIC\ G2P}}{\longrightarrow}
\bar u_p
$$

则：

$$
e_p=v_p-\bar u_p
$$

表示该粒子速度经过一次 PIC 往返后被滤掉或混合掉的部分。

网络的任务是利用：

- 粒子位于 cell 内的亚网格位置；
- PIC round-trip residual；
- 局部速度梯度；
- 局部密度误差；
- 周围粒子与网格状态；

学习更好的 P2G 与 G2P transfer。

------

## 3. 总体结构

```text
Current particles (x_p^n,v_p^n)
        │
        ├── Diagnostic standard PIC round-trip
        │       └── particle feature s_p^n
        │
        ├── Particle encoder
        │       └── particle latent z_p
        │
        ├── latent splat to grid
        │       └── z_g
        │
        ├── Pre-grid CNN + P2G head
        │       └── A_p^n
        │
        ├── Learned P2G
        │       └── u_g^n
        │
        ├── Original PIC grid solver
        │       └── u_g^{n+1}
        │
        ├── Post-grid CNN + G2P head
        │       └── δv_p^{n+1}
        │
        └── Learned G2P
                └── (x_p^{n+1},v_p^{n+1})
```

其中 P2G 和 G2P 都使用网络，但输入和输出不同。

------

## 4. Step 0：诊断性 PIC round-trip

这一步只用于构造网络输入，不推进时间，不计算力，不做压力求解，不更新粒子位置。

### 4.1 标准 PIC P2G

$$
m_g^n=\sum_p w_{gp}m_p
$$

$$
\hat u_g^n=
\frac{
\sum_p w_{gp}m_pv_p^n
}{
m_g^n+\varepsilon
}
$$

其中 $\hat u_g^n$ 是普通 PIC P2G 得到的网格速度。

### 4.2 立即标准 PIC G2P

$$
\bar u_p^n=
\sum_gw_{gp}\hat u_g^n
$$

得到 PIC round-trip residual：

$$
e_p^n=v_p^n-\bar u_p^n
$$

### 4.3 局部网格量

$$
\nabla u_p^n=
\sum_gw_{gp}\nabla \hat u_g^n
$$

$$
\rho_g^n=
\frac{m_g^n}{\Delta x^2}
$$

$$
\rho_p^n=
\sum_gw_{gp}\rho_g^n
$$

粒子相对所在 cell 中心的位置：

$$
r_p=
\frac{x_p-x_{\mathrm{cell}(p)}}{\Delta x}
\in
\left[-\frac12,\frac12\right)^2
$$

------

## 5. 粒子输入特征

第一版每个粒子的输入定义为：

$$
s_p^n=
\left[
r_p,\;
\frac{v_p^n-\bar u_p^n}{u_0},\;
\frac{\Delta x}{u_0}\nabla u_p^n,\;
\frac{\rho_p^n-\rho_0}{\rho_0}
\right]
$$

二维下维度为：

| 特征                       | 维度 | 含义                          |
| -------------------------- | ---- | ----------------------------- |
| $r_p$                      | 2    | 粒子在 cell 内的位置          |
| $(v_p-\bar u_p)/u_0$       | 2    | PIC round-trip 丢失的速度残差 |
| $(\Delta x/u_0)\nabla u_p$ | 4    | 局部速度梯度                  |
| $(\rho_p-\rho_0)/\rho_0$   | 1    | 局部相对密度误差              |

总维度：

$$
\dim(s_p)=9
$$

不输入：

- 绝对位置 $x_p$；
- 绝对速度 $v_p$；
- APIC 的 $C_p$；
- teacher 的压力或中间状态。

这样网络不会依赖固定空间位置，也不会直接读取 APIC 保存的一阶仿射信息。

------

## 6. Shared Particle Encoder

对每个粒子使用共享 MLP：

$$
z_p=E_\theta(s_p)
$$

推荐第一版：

```text
ParticleEncoder:
9 → 32 → 32 → 16
activation:SiLU
```

输出：

$$
z_p\in\mathbb R^{16}
$$

$z_p$ 表示网络从当前粒子状态中提取出的局部 unresolved information。

------

## 7. Latent P2G

将 particle latent 按普通 P2G 核 splat 到网格：

$$
z_g=
\frac{
\sum_pw_{gp}m_pz_p
}{
m_g+\varepsilon
}
$$

这里：

- $z_g$ 不是物理速度或动量；
- 它只是给 grid CNN 的粒子信息表示；
- 它让 CNN 不仅看见 Eulerian 网格量，也看见"邻域粒子丢失了什么"。

------

## 8. Learned P2G

### 8.1 P2G 网络输入

先构造 P2G 前的网格输入：

$$
q_g^{\mathrm{pre}}=
\left[
\frac{\hat u_g^n}{u_0},\;
\frac{\rho_g^n-\rho_0}{\rho_0},\;
\frac{m_g^n}{\rho_0\Delta x^2},\;
z_g
\right]
$$

通道数为：

$$
2+1+1+16=20
$$

通过周期卷积 CNN：

$$
c_g^{\mathrm{pre}}=
G_{\mathrm{pre}}
\left(
q_g^{\mathrm{pre}}
\right)
$$

然后 gather 回粒子：

$$
c_p^{\mathrm{pre}}=
\sum_gw_{gp}c_g^{\mathrm{pre}}
$$

### 8.2 P2G head 输出

P2G head 输入：

$$
[s_p^n,c_p^{\mathrm{pre}}]
$$

输出每个粒子的一个 $2\times2$ 矩阵：

$$
\widetilde A_p^n=
H_{\mathrm{P2G}}
\left(
s_p^n,c_p^{\mathrm{pre}}
\right)
$$

经过尺度限制：

$$
A_p^n=
\frac{u_0}{\Delta x}
\alpha_A
\tanh(\widetilde A_p^n)
$$

其中 $\alpha_A$ 是小常数，初始可取 $0.05$。

$A_p$ 与 APIC 的 affine matrix 形式相似，但：

- 不作为显式 persistent state 保存；
- 每个时间步重新由当前 PIC residual 预测。

### 8.3 Learned P2G 公式

实际进入 grid solver 的动量：

$$
q_g^n=
\sum_p
w_{gp}m_p
\left[
v_p^n+
A_p^n(x_g-x_p^n)
\right]
$$

网格速度：

$$
u_g^n=
\frac{q_g^n}{m_g^n+\varepsilon}
$$

由于：

$$
\sum_gw_{gp}(x_g-x_p)=0
$$

附加项不会改变每个粒子的总线性动量贡献。

------

## 9. PIC Grid Solver

将 learned P2G 后的网格速度送入现有 PIC 网格求解器：

$$
u_g^{n+1}=
\mathcal S_{\mathrm{PIC}}
\left(
u_g^n
\right)
$$

Student 中：

- 不使用 IDP；
- 保留 PIC 求解器的基础力、边界、投影等操作；
- 不读取 teacher 的压力或速度；
- 不让网络直接替代网格 PDE 更新。

Teacher 中：

$$
\text{APIC + IDP}
$$

用于生成监督目标与最终评估 reference。

------

## 10. Learned G2P

### 10.1 标准 PIC G2P baseline

先做普通速度插值：

$$
v_{p,\mathrm{PIC}}^{n+1}=
\sum_gw_{gp}u_g^{n+1}
$$

并计算局部 post-grid 信息：

$$
\nabla u_p^{n+1}=
\sum_gw_{gp}\nabla u_g^{n+1}
$$

$$
\rho_p^{n+1}=
\sum_gw_{gp}\rho_g^{n+1}
$$

定义网格速度变化：

$$
\Delta \bar u_p^n= v_{p,\mathrm{PIC}}^{n+1} - \bar u_p^n
$$

它描述当前步网格演化给粒子带来的局部速度变化。

### 10.2 G2P 网络输入

构造 post-grid CNN 输入：

$$
q_g^{\mathrm{post}}=
\left[
\frac{u_g^{n+1}}{u_0},\;
\frac{u_g^{n+1}-\hat u_g^n}{u_0},\;
\frac{\rho_g^{n+1}-\rho_0}{\rho_0},\;
z_g
\right]
$$

通过周期 CNN：

$$
c_g^{\mathrm{post}}=
G_{\mathrm{post}}
\left(
q_g^{\mathrm{post}}
\right)
$$

再 gather 到粒子：

$$
c_p^{\mathrm{post}}=
\sum_gw_{gp}c_g^{\mathrm{post}}
$$

G2P head 的 particle 输入为：

$$
g_p^n=
\left[
r_p,\;
\frac{v_{p,\mathrm{PIC}}^{n+1}-\bar u_p^n}{u_0},\;
\frac{\Delta x}{u_0}\nabla u_p^{n+1},\;
\frac{\rho_p^{n+1}-\rho_0}{\rho_0},\;
c_p^{\mathrm{post}}
\right]
$$

其中不直接输入绝对速度，而使用相对速度变化。

### 10.3 G2P head 输出

$$
\widetilde{\delta v}_p^{n+1}=
H_{\mathrm{G2P}}
\left(
g_p^n
\right)
$$

限制幅度：

$$
\delta v_p^{n+1}=
u_0\alpha_v
\tanh
\left(
\widetilde{\delta v}_p^{n+1}
\right)
$$

其中 $\alpha_v$ 初始可取 $0.05$。

------

## 11. G2P 动量约束

直接修正粒子速度会注入额外总动量，因此先移除质量加权均值：

$$
\delta v_p
\leftarrow
\delta v_p-
\frac{
\sum_pm_p\delta v_p
}{
\sum_pm_p
}
$$

最后：

$$
v_p^{n+1}=
v_{p,\mathrm{PIC}}^{n+1}
+
\delta v_p^{n+1}
$$

再更新位置：

$$
x_p^{n+1}=
x_p^n+
\Delta t\,v_p^{n+1}
$$

然后执行周期 wrap。

------

## 12. 网络结构

### 12.1 P2G / G2P CNN

两个 CNN 使用 circular padding，不使用 pooling、stride 或 U-Net。

```text
CircularConv(in_channels,32,3)
SiLU
ResidualBlock(32)
ResidualBlock(32)
ResidualBlock(32)
ResidualBlock(32)
CircularConv(32,context_dim,3)
```

其中：

- `context_dim=16`；
- 所有卷积 `padding_mode="circular"`；
- 不使用 BatchNorm；
- 最后一层初始化为较小权重。

可以先使用独立的 `G_pre` 与 `G_post`。

后续若证明二者学习到的空间特征接近，再尝试共享 CNN backbone。

### 12.2 P2G head

```text
Input:[s_p,c_p_pre]
Linear → 32 → 32 → 4
activation:SiLU
```

输出 reshape 为：

$$
A_p\in\mathbb R^{2\times2}
$$

### 12.3 G2P head

```text
Input:g_p
Linear → 32 → 32 → 2
activation:SiLU
```

输出：

$$
\delta v_p\in\mathbb R^2
$$

------

## 13. 是否同时训练两个网络

最终必须联合训练，因为：

$$
\theta_{\mathrm{P2G}}
\rightarrow
u_g^{n+1}
\rightarrow
\theta_{\mathrm{G2P}}
\rightarrow
v_p^{n+1}
\rightarrow
\text{next P2G}
$$

但不建议从头只使用最终 rollout loss 同时训练。

建议分四阶段。

### Stage A：单独训练 P2G

关闭 G2P correction：

$$
\delta v_p=0
$$

目标使用同网格 APIC、无 IDP 的 P2G 输出：

$$
\mathcal L_{\mathrm{P2G}}=
\left\| u_{g,\mathrm{learned\ P2G}} - u_{g,\mathrm{APIC\ P2G}} \right\|_2^2
$$

目的：验证 P2G head 是否真的恢复了 APIC transfer 中的一阶局部动量信息。

### Stage B：训练 G2P

冻结或低学习率更新 P2G head。

使用 P2G 输出后的 student grid state，训练 G2P 对齐 teacher 的下一步粒子速度：

$$
\mathcal L_{\mathrm{G2P}}=
\frac1{N_p} \sum_p \left\| v_{p,S}^{n+1} - v_{p,T}^{n+1} \right\|_2^2
$$

目的：确认 G2P head 不是单纯抵消 P2G 的错误。

### Stage C：联合 one-step 训练

P2G、G2P、encoder、CNN 全部训练：

$$
\mathcal L_{\mathrm{one-step}}=
\lambda_v\mathcal L_v+
\lambda_x\mathcal L_x+
\lambda_\rho\mathcal L_\rho
$$

### Stage D：联合短 rollout 训练

从 $K=4$ 步开始，再增加到 $K=8,16$：

$$
\mathcal L_{\mathrm{roll}}=
\sum_{k=1}^K
w_k
\mathcal L_{\mathrm{state}}^{n+k}
$$

这一步才真正检验两个 transfer 是否在闭环中稳定。

------

## 14. 最终损失

### 14.1 速度损失

$$
\mathcal L_v= \frac1{N_p} \sum_p \left\| \frac{ v_{p,S}^{n+1} - v_{p,T}^{n+1} }{ u_0 } \right\|^2
$$

### 14.2 周期位置损失

$$
\mathcal L_x=
\frac1{N_p}
\sum_p
\left\|
\frac{
d_{\mathrm{per}}
(
x_{p,S}^{n+1},
x_{p,T}^{n+1}
)
}{
\Delta x
}
\right\|^2
$$

其中：

$$
d_{\mathrm{per}}(x,\bar x)=
\min_{k\in\mathbb Z^2}
|x-\bar x+kL|
$$

### 14.3 密度损失

$$
\mathcal L_\rho= \frac1{N_g} \sum_g \left( \frac{ \rho_{g,S}^{n+1} - \rho_{g,T}^{n+1} }{ \rho_0 } \right)^2
$$

### 14.4 总损失

$$
\mathcal L=
\lambda_v\mathcal L_v+
\lambda_x\mathcal L_x+
\lambda_\rho\mathcal L_\rho+
\lambda_{\mathrm{roll}}\mathcal L_{\mathrm{roll}}
$$

初期建议：

$$
\lambda_v>\lambda_x,\lambda_\rho
$$

因为第一版主要验证 transfer 是否恢复速度场中的局部结构。

------

## 15. 必须做的 Baseline 与 Ablation

| 方法                    | 作用                         |
| ----------------------- | ---------------------------- |
| PIC                     | 原始低阶基线                 |
| PIC + learned P2G only  | 判断 P2G correction 是否有效 |
| PIC + learned G2P only  | 判断 G2P correction 是否有效 |
| PIC + learned P2G + G2P | 完整 student                 |
| APIC                    | transfer 高阶基线            |
| APIC + IDP              | 最终 teacher/reference       |

还应比较：

| 消融                        | 目的                                  |
| --------------------------- | ------------------------------------- |
| 去掉 $v_p-\bar u_p$         | 验证 PIC round-trip residual 是否关键 |
| 去掉 $r_p$                  | 验证 cell 内子网格位置是否关键        |
| 去掉 $\nabla u_p$           | 验证局部一阶流场结构是否关键          |
| 去掉 density feature        | 验证粒子覆盖/密度信息是否关键         |
| 不用 CNN，只用 particle MLP | 验证邻域网格上下文是否必要            |
| 不做动量约束                | 检查网络是否依赖非物理总动量漂移      |

------

## 16. 重要限制

Teacher 是 `APIC + IDP`，但 student 没有 IDP。

因此 student 的 learned transfer 可以学习到部分与密度误差相关的局部补偿，但不能保证复现 IDP 的全局压力/密度校正。

原因是 IDP 包含全局椭圆型压力求解，而当前网络主要是局部 particle-grid closure。

因此应分开报告：

1. Student 是否接近 `APIC`：主要衡量 learned transfer 是否有效；
2. Student 是否接近 `APIC + IDP`：衡量 transfer correction 能否部分弥补更高精度 reference；
3. 若无法逼近 IDP 的长波密度行为，不应直接解释为 P2G/G2P 网络失败。

------

## 17. 第一版最小可运行配置

```text
Domain:periodic 2D
Student:PIC + learned P2G/G2P
Teacher:APIC + IDP

Particle feature dimension:9
Particle latent dimension:16
CNN channels:32
CNN residual blocks:4
P2G output:2×2 affine-like matrix A_p
G2P output:2D velocity residual δv_p

Training:
1. P2G pretrain
2. G2P pretrain
3. joint one-step
4. joint 4-step rollout
```

第一版的核心验证问题是：

> 仅使用当前 PIC 粒子状态、PIC round-trip residual 与局部网格上下文，learned P2G/G2P 是否能显著减少 PIC 相对 APIC 的数值耗散，并在多步 rollout 中保持稳定。
