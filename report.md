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
- Student 的二维速度保存在网格中心，不使用 staggered grid；
- Teacher APIC 保留原有 staggered grid；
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
- P2G→G2P 的粒子 round-trip residual；
- G2P→P2G 的网格 round-trip residual；
- 局部速度梯度；
- 局部密度误差；
- 周围粒子与网格状态；

学习更好的 P2G 与 G2P transfer。

------

## 3. 总体结构

```text
Current particles (x_p^n,v_p^n)
        │
        ├── Diagnostic P2G→G2P round-trip
        │       └── particle feature s_p^n
        │
        ├── P2G branch
        │       ├── ParticleEncoder:s_p^n → z_p
        │       ├── scatter:z_p → z_g
        │       ├── ParticleCNN:z_g → h_g^P
        │       ├── gather:h_g^P → h_p^P
        │       └── P2GParticleDecoder:[z_p,h_p^P] → A_p^n∈R^{2×2}
        │
        ├── Learned P2G
        │       └── u_g^n
        │
        ├── Original PIC grid solver
        │       └── u_g^{n+1}
        │
        ├── Diagnostic G2P→P2G round-trip
        │       └── grid residual e_g^{n+1}
        │
        ├── G2P branch
        │       ├── GridEncoder:grid feature t_g^{n+1} → y_g
        │       ├── GridCNN:y_g → h_g^G
        │       └── GridDecoder:h_g^G → (δu_g^{n+1},B_g^{n+1})∈R^2×R^{2×2}
        │
        └── Learned G2P
                ├── scatter:u_g^{n+1}+δu_g^{n+1}+B_g^{n+1}(x_p-x_g) → v_{p,grid}^{n+1}
                ├── G2PParticleDecoder:[v_{p,grid}^{n+1},z_p] → δv_p^{n+1}
                ├── remove mean δv_p^{n+1}
                └── (x_p^{n+1},v_p^{n+1})
```

其中：

- `ParticleCNN` 服务于 P2G 分支，在粒子 latent scatter 后建模粒子邻域关系；
- `GridCNN` 服务于 G2P 分支，在网格特征编码后建模网格邻域关系；
- 两个 CNN 的输入语义、输出目标和参数均不同，不能共享 backbone 或任何参数。
- P2G 和 G2P 使用两个不同的 Particle decoder，二者也不共享参数。

------

## 4. 两类诊断性 PIC round-trip

两类 round-trip 都只用于构造网络输入，不推进粒子位置，不读取 teacher 状态。

- P2G→G2P round-trip 在 learned P2G 前执行，用于构造粒子特征；
- G2P→P2G round-trip 在 grid solver 后执行，用于构造网格特征。

### 4.1 中心网格 PIC P2G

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

其中 $\hat u_g^n\in\mathbb R^2$ 是普通 PIC P2G 得到的网格中心速度。Student 的两个速度分量使用同一组中心权重，不构造面心速度。

### 4.2 立即标准 PIC G2P

$$
\bar u_p^n=
\sum_gw_{gp}\hat u_g^n
$$

得到 PIC round-trip residual：

$$
e_p^n=v_p^n-\bar u_p^n
$$

### 4.3 粒子局部网格量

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

### 4.4 G2P→P2G 网格 round-trip

对 grid solver 输出的速度 $u_g^{n+1}$，先做一次不推进位置的标准 PIC G2P：

$$
v_{p,\mathrm{rt}}^{n+1}=
\sum_gw_{gp}u_g^{n+1}
$$

再立即将该粒子速度用标准 PIC P2G scatter 回网格：

$$
\bar u_{g,\mathrm{rt}}^{n+1}=
\frac{
\sum_pw_{gp}m_pv_{p,\mathrm{rt}}^{n+1}
}{
m_g^n+\varepsilon
}
$$

定义网格 round-trip residual：

$$
e_g^{n+1}=u_g^{n+1}-\bar u_{g,\mathrm{rt}}^{n+1}
$$

$e_g^{n+1}$ 表示网格速度经过 G2P→P2G 往返后被粒子采样与重新混合所丢失的局部结构。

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

## 6. Particle Encoder

对每个粒子使用同一个逐粒子 MLP：

$$
z_p=E_{\mathrm P}(s_p)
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

## 7. Particle Latent Scatter

将 particle latent 按普通 P2G 核 scatter 到网格：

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
- 它是 `ParticleCNN` 的输入；
- 它将不规则粒子上的 latent 转换为规则网格特征，使周期 CNN 能处理粒子邻域信息。

------

## 8. Learned P2G

P2G 分支严格按照以下顺序执行：

```text
particle feature s_p
→ ParticleEncoder
→ particle latent z_p
→ scatter to grid
→ z_g
→ ParticleCNN
→ grid context h_g^P
→ gather to particles
→ particle context h_p^P
→ P2GParticleDecoder
→ particle affine matrix A_p
```

### 8.1 Particle CNN

`ParticleCNN` 只处理由粒子 latent scatter 得到的 $z_g$：

$$
h_g^{\mathrm P}=\mathcal C_{\mathrm P}(z_g)
$$

其中 $\mathcal C_{\mathrm P}$ 是带 circular padding 的周期 CNN。它的职责是让一个粒子的编码信息与周围粒子的编码信息在规则网格上交互。

将 CNN 输出 gather 回粒子：

$$
h_p^{\mathrm P}=\sum_gw_{gp}h_g^{\mathrm P}
$$

### 8.2 P2G Particle Decoder

`P2GParticleDecoder` 结合粒子自身 latent 和邻域 context：

$$
\widetilde A_p^n=
D_{\mathrm P}
\left(
[z_p,h_p^{\mathrm P}]
\right)
$$

输出 reshape 为粒子附近的 $2\times2$ 仿射矩阵，并限制尺度：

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

### 8.3 P2G Transfer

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

$u_g^n\in\mathbb R^2$ 直接保存在 $x_g$ 对应的网格中心；learned-PIC 不为两个速度分量建立 staggered face。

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
- 使用网格中心二维速度，不使用 staggered grid；
- 保留 PIC 求解器的基础力、边界、投影等操作；
- 不读取 teacher 的压力或速度；
- 不让网络直接替代网格 PDE 更新。

Teacher 中：

$$
\text{APIC + IDP}
$$

用于生成监督目标与最终评估 reference。

Teacher 的 APIC 可以继续使用 staggered grid。训练时若需要比较 student 与 teacher 的网格速度，应先把 teacher 的两个面心速度插值到网格中心，再计算同位置损失。

------

## 10. Learned G2P

G2P 分支严格按照以下顺序执行：

```text
grid density error + grid velocity + z_g + G2P→P2G round-trip residual
→ GridEncoder
→ grid latent y_g
→ GridCNN
→ grid context h_g^G
→ GridDecoder
→ grid delta velocity δu_g + grid affine matrix B_g
→ scatter both terms to particles
→ new grid-scattered velocity v_{p,grid}
→ G2PParticleDecoder:[v_{p,grid},z_p]
→ bounded particle delta velocity δv_p
→ remove mean δv_p
```

### 10.1 Grid Encoder 输入

GridEncoder 的输入定义为：

$$
t_g^{n+1}=
\left[
\frac{\rho_g^n-\rho_0}{\rho_0},\;
\frac{u_g^{n+1}}{u_0},\;
z_g,\;
\frac{e_g^{n+1}}{u_0}
\right]
$$

四部分分别是：

1. 网格密度误差；
2. grid solver 输出的网格速度；
3. P2G 阶段由粒子 latent scatter 得到的 $z_g$；
4. G2P→P2G round-trip 返回的网格速度误差 $e_g^{n+1}$。

当 $z_g\in\mathbb R^{16}$ 时，输入通道数为：

$$
1+2+16+2=21
$$

GridEncoder 对每个网格点做逐点编码：

$$
y_g=E_{\mathrm G}(t_g^{n+1})
$$

GridEncoder 只负责融合当前网格点的不同物理量，不负责空间邻域传播。

### 10.2 Grid CNN

GridCNN 在规则周期网格上处理 $y_g$：

$$
h_g^{\mathrm G}=\mathcal C_{\mathrm G}(y_g)
$$

它负责结合周围网格点的密度、速度、粒子 latent 和 round-trip residual。

### 10.3 Grid Decoder

GridDecoder 在每个网格点输出 6 维：二维网格速度修正和一个 $2\times2$ 仿射矩阵：

$$
\left[
\widetilde{\delta u}_g^{n+1},
\widetilde B_g^{n+1}
\right]
=D_{\mathrm G}(h_g^{\mathrm G})
$$

经过尺度限制：

$$
\delta u_g^{n+1}=
u_0\alpha_u
\tanh(\widetilde{\delta u}_g^{n+1})
$$

$$
B_g^{n+1}=
\frac{u_0}{\Delta x}
\alpha_B
\tanh(\widetilde B_g^{n+1})
$$

其中 $\delta u_g^{n+1}$ 修正网格中心的平移速度，$B_g^{n+1}$ 描述网格点附近用于 G2P 的局部仿射速度结构。二者都不作为 persistent state 保存。

### 10.4 Grid-to-Particle Scatter

GridDecoder 输出的 $\delta u_g$ 和 $B_g$ 同时 scatter 到粒子：

$$
v_{p,\mathrm{grid}}^{n+1}=
\sum_gw_{gp}
\left[
u_g^{n+1}
+\delta u_g^{n+1}
+B_g^{n+1}(x_p^n-x_g)
\right]
$$

随后使用第二个、独立的 Particle decoder。它读取新得到的 grid-scattered velocity 和 P2G 阶段保留的 particle latent：

$$
\widetilde{\delta v}_p^{n+1}=
D_{\mathrm{P,G2P}}
\left(
[v_{p,\mathrm{grid}}^{n+1},z_p]
\right)
$$

输出通过 `tanh` 和系数 $\alpha_v$ 限幅：

$$
\delta v_p^{n+1}=
u_0\alpha_v
\tanh(\widetilde{\delta v}_p^{n+1})
$$

P2G 的 `P2GParticleDecoder` 与这里的 `G2PParticleDecoder` 是两个独立网络，不共享权重。

------

## 11. G2P Correction 与动量约束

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
v_{p,\mathrm{grid}}^{n+1}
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

### 12.1 Particle Encoder

```text
ParticleEncoder:
9 → 32 → 32 → 16
activation:SiLU
```

输出每个粒子的 $z_p\in\mathbb R^{16}$。

### 12.2 Particle CNN

```text
CircularConv(16,32,3)
SiLU
ResidualBlock(32) × 4
CircularConv(32,16,3)
```

ParticleCNN 的输入是 scatter 后的 $z_g$，输出 $h_g^{\mathrm P}\in\mathbb R^{16}$。

### 12.3 P2G Particle Decoder

```text
Input:[z_p,h_p^P]
Linear 32 → 32 → 32 → 4
activation:SiLU
```

输出 reshape 为：

$$
A_p\in\mathbb R^{2\times2}
$$

该 decoder 只用于 P2G。

### 12.4 Grid Encoder

GridEncoder 是逐网格点的 pointwise encoder：

```text
GridEncoder:
21 → 32 → 16
activation:SiLU
```

输入的 21 个通道必须包含密度误差、网格速度、$z_g$ 和网格 round-trip residual。

### 12.5 Grid CNN

两个 CNN 使用 circular padding，不使用 pooling、stride 或 U-Net。

```text
CircularConv(16,32,3)
SiLU
ResidualBlock(32) × 4
CircularConv(32,16,3)
```

GridCNN 的输入是 GridEncoder 输出的 $y_g$，输出 $h_g^{\mathrm G}\in\mathbb R^{16}$。

### 12.6 Grid Decoder

```text
Input:h_g^G
PointwiseLinear 16 → 32 → 32 → 6
activation:SiLU
```

其中最后一层为 6 维，即：

$$
(\delta u_g,B_g)\in\mathbb R^2\times\mathbb R^{2\times2}
$$

ParticleCNN 与 GridCNN 即使采用相同的层数和通道数，也必须使用完全独立的参数。二者不能共享 backbone、ResidualBlock 或输出层。

### 12.7 G2P Particle Decoder

```text
Input:[v_{p,grid},z_p]
Linear 18 → 32 → 32 → 2
activation:SiLU
output:tanh(raw) × u0 × alpha_v
```

输出粒子上的 $\delta v_p\in\mathbb R^2$。该 decoder 只用于 G2P，与 `P2GParticleDecoder` 完全独立。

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

目标使用 APIC、无 IDP 的 P2G 输出。由于 APIC teacher 使用 staggered grid，先将其面心速度插值到 student 的网格中心：

$$
\mathcal L_{\mathrm{P2G}}=
\left\| u_{g,\mathrm{learned\ P2G}} - \mathcal I_{\mathrm{center}}(u_{g,\mathrm{APIC\ P2G}}) \right\|_2^2
$$

目的：验证 ParticleEncoder、ParticleCNN 和 P2GParticleDecoder 是否真的恢复了 APIC transfer 中的一阶局部动量信息。

### Stage B：训练 G2P

冻结或低学习率更新整个 P2G 分支。

使用 P2G 输出后的 student grid state，训练 G2P 对齐 teacher 的下一步粒子速度：

$$
\mathcal L_{\mathrm{G2P}}=
\frac1{N_p} \sum_p \left\| v_{p,S}^{n+1} - v_{p,T}^{n+1} \right\|_2^2
$$

目的：确认 GridEncoder、GridCNN、GridDecoder 和 G2PParticleDecoder 不是单纯抵消 P2G 的错误。

### Stage C：联合 one-step 训练

ParticleEncoder、ParticleCNN、P2GParticleDecoder、GridEncoder、GridCNN、GridDecoder 和 G2PParticleDecoder 全部训练：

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
| 去掉 $v_p-\bar u_p$             | 验证粒子 P2G→G2P residual 是否关键        |
| 去掉 $e_g$                      | 验证网格 G2P→P2G residual 是否关键        |
| 去掉 $r_p$                      | 验证 cell 内子网格位置是否关键            |
| 去掉 $\nabla u_p$               | 验证局部一阶流场结构是否关键              |
| GridEncoder 去掉 density error  | 验证网格密度信息是否关键                  |
| GridEncoder 去掉 $z_g$          | 验证 G2P 是否需要复用 P2G 粒子 latent     |
| 去掉 ParticleCNN                | 验证 P2G 分支的粒子邻域上下文是否必要     |
| 去掉 GridCNN                    | 验证 G2P 分支的网格邻域上下文是否必要     |
| GridDecoder 去掉 $\delta u_g$    | 验证网格平移速度修正是否必要              |
| GridDecoder 去掉 $B_g$           | 验证网格局部仿射项是否必要                |
| 去掉 G2PParticleDecoder          | 验证粒子级 $\delta v_p$ 是否必要          |
| 不做动量约束                    | 检查网络是否依赖非物理总动量漂移          |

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
Student grid velocity:cell-centered 2D vector
Teacher grid velocity:staggered APIC

Particle feature dimension:9
Particle latent dimension:16
ParticleCNN channels:32
ParticleCNN residual blocks:4
P2GParticleDecoder output:2×2 affine matrix A_p
GridEncoder input dimension:21
Grid latent dimension:16
GridCNN channels:32
GridCNN residual blocks:4
GridDecoder output:2D delta velocity δu_g + 2×2 affine matrix B_g
G2PParticleDecoder input:[v_{p,grid},z_p]
G2PParticleDecoder output:bounded 2D delta velocity δv_p
P2GParticleDecoder and G2PParticleDecoder:independent parameters,no sharing
ParticleCNN and GridCNN:independent parameters,no sharing

Training:
1. P2G pretrain
2. G2P pretrain
3. joint one-step
4. joint 4-step rollout
```

第一版的核心验证问题是：

> 通过独立的粒子分支和网格分支，同时利用 P2G→G2P 粒子 residual 与 G2P→P2G 网格 residual，learned affine P2G/G2P 是否能显著减少 PIC 相对 APIC 的数值耗散，并在多步 rollout 中保持稳定。
