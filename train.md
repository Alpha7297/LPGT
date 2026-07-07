# Pure Attention Roundtrip 训练设计

## 1. 训练目标

本阶段直接训练 `model.md` 中的 pure attention staggered-grid transfer，不再拆成独立 P2G 或 G2P 单步训练。

每个训练样本从解析速度场和随机粒子点集构造初始粒子状态与初始 staggered grid 状态：

* 粒子速度使用理论解；
* staggered grid face 速度使用同一个理论解；
* grid density 使用 kernel function 从粒子质量统计得到。

训练时执行一次 roundtrip：

$$
\left(
x_p,
v_p^0,
m_p,
u_g^0,
\rho_g^0
\right)
\xrightarrow{\mathrm{G2P}}
\hat v_p
\xrightarrow{\mathrm{P2G}}
\left(
\hat u_g,
\hat\rho_g
\right).
$$

loss 同时约束：

* 粒子速度 $\hat v_p$ 回到理论粒子速度；
* grid face 速度 $\hat u_g$ 回到理论 staggered grid 速度；
* grid density $\hat\rho_g$ 回到 kernel density target。

这是 roundtrip 训练，不使用 PIC/APIC 作为 base transfer，也不在 decoder 输出残差。

---

## 2. 周期域、网格与随机点

计算域为二维单位周期域：

$$
\Omega=[0,1)^2.
$$

训练网格分辨率为：

$$
\mathcal N_{\mathrm{train}}
=
\{40,48,56,64,72\}.
$$

这些分辨率均使用 `random_points/outputs/` 中已经生成的周期抖动点集。每个 $N\times N$ 网格使用：

$$
N_p=4N^2
$$

个粒子，即平均每个 cell 有 4 个粒子。

每个样本随机选择一个已有点集，并施加整体周期平移：

$$
x_p=(\tilde x_p+\tau)\bmod1,
\qquad
\tau\sim U([0,1)^2).
$$

网格间距为：

$$
h=\frac1N.
$$

所有距离都使用周期最短距离。

---

## 3. Staggered Grid 采样

速度采样在每条边的中心。

对 cell $i=(a,b)$：

$$
c_i=\left((a+\tfrac12)h,(b+\tfrac12)h\right).
$$

左、右、下、上四个 face center 分别为：

$$
x^L_i=(ah,(b+\tfrac12)h),
\quad
x^R_i=((a+1)h,(b+\tfrac12)h),
$$

$$
x^D_i=((a+\tfrac12)h,bh),
\quad
x^U_i=((a+\tfrac12)h,(b+1)h).
$$

Grid Encoder 输入使用四个 face 的理论速度分量：

$$
f_i^g=
\left[
u_x(x^L_i),
u_x(x^R_i),
u_y(x^D_i),
u_y(x^U_i),
\rho_i
\right].
$$

P2G 的 grid target 与 `model.md` 保持一致，每个 cell 只监督自己拥有的右侧 $x$-face、上侧 $y$-face 和 cell density：

$$
y_i^{g,T}
=
\left[
u_x(x^R_i),
u_y(x^U_i),
\rho_i
\right].
$$

---

## 4. 粒子质量随机化

训练时粒子质量不再固定为同一个值。先采样相对质量因子：

$$
\eta_p\sim\operatorname{TruncNormal}(\mu_\eta,\sigma_\eta;1,2),
$$

其中第一版取：

$$
\mu_\eta=1.5,
\qquad
\sigma_\eta=\frac16.
$$

截断区间为 $[1,2]$。这对应“粒子质量在 1 到 2 之间的正态随机变化”。

为了避免不同样本的总质量尺度漂移，第一版将相对质量归一化为总质量 $M=1$：

$$
m_p=
\frac{\eta_p}
{\sum_q\eta_q}.
$$

因此：

$$
\sum_pm_p=1.
$$

Particle Encoder 中的质量输入使用相对质量：

$$
\bar m_p=
\frac{m_p}{1/N_p}.
$$

这样 $\bar m_p$ 的典型范围仍在 $[1,2]$ 附近，且不同分辨率的输入尺度一致。

---

## 5. Grid Density Target

grid density 使用局部 compact kernel function 从粒子质量统计得到。`exp/kernel_rho` 的密度实验说明，不能把随机质量粒子的 ground truth density 设为常数 $\rho_0=1$；更合理的 reference 是全局支撑的周期 Gaussian density。但 Gaussian 计算需要全局支撑，训练时成本过高，因此训练阶段不直接使用 Gaussian。

根据 `exp/kernel_rho/report.md`，相对 Gaussian ground truth 误差最小的局部组合集中在较大支撑半径。第一版训练时从以下候选中随机选择一个 kernel：

| kernel | $R/h$ | Gaussian reference rel RMS |
| --- | ---: | ---: |
| biweight | 2.5 | $2.505442\times10^{-3}$ |
| tent | 2.5 | $3.229852\times10^{-3}$ |
| quadratic B-spline | 2.5 | $4.215942\times10^{-3}$ |
| Epanechnikov | 2.0 | $5.132775\times10^{-3}$ |
| tent | 2.0 | $5.472689\times10^{-3}$ |

这相当于对 density 输入做 kernel randomization：模型训练时不绑定到单一 density kernel，同时避免每次 update 都计算全局 Gaussian。

一维 kernel 统一写为 $K_\kappa(r;R)$，其中 $\kappa$ 表示当前随机选择的 kernel 类型，$R$ 为支撑半径。二维权重为：


$$
w_{ip}
=
K_\kappa\left(\frac{x_{p,x}-c_{i,x}}h;R/h\right)
K_\kappa\left(\frac{x_{p,y}-c_{i,y}}h;R/h\right).
$$

为了让不同 kernel 只改变密度平滑形状，而不改变粒子总质量，每个粒子的 stencil 权重先做离散归一化：

$$
\widetilde w_{ip}
=
\frac{w_{ip}}
{\sum_jw_{jp}+\epsilon}.
$$

cell 质量和密度为：

$$
M_i=
\sum_pm_p\widetilde w_{ip},
$$

$$
\rho_i=
\frac{M_i}{h^2}.
$$

这里的 kernel 只用于构造 density target 和初始 grid density 输入，不作为 attention 权重，也不作为 PIC/APIC base transfer。每个训练样本的 grid density target 和 Grid Encoder 的 density 输入必须使用同一个随机选中的 kernel。

---

## 6. 解析速度场

速度场与 Phase 1、Phase 2 类似，仍由周期流函数产生：

$$
u_x=\frac{\partial\psi}{\partial y},
\qquad
u_y=-\frac{\partial\psi}{\partial x}.
$$

每个样本采样 8 个 Fourier mode：

* 从 $1\le |k|\le4$ 中无放回采样 4 个低频 mode；
* 从 $5\le |k|\le16$ 中无放回采样 4 个高频 mode。

与 Phase 1、Phase 2 不同，mode 振幅从原来的正比 $1/|k|^2$ 改为正比 $1/|k|$：

$$
a_l=
\frac{\xi_l}{2\pi |k_l|},
\qquad
\xi_l\sim U[0.5,1].
$$

相位为：

$$
\phi_l\sim U[0,2\pi).
$$

解析流函数为：

$$
\psi(x)=
\sum_l
a_l
\cos(2\pi k_l\cdot x+\phi_l).
$$

速度为：

$$
u_x(x)=
\sum_l
-2\pi a_l k_{l,y}
\sin(2\pi k_l\cdot x+\phi_l),
$$

$$
u_y(x)=
\sum_l
2\pi a_l k_{l,x}
\sin(2\pi k_l\cdot x+\phi_l).
$$

同时加入一个空间常值的 uniform velocity 分量：

$$
u^{uni}=
\left(
u_x^{uni},
u_y^{uni}
\right),
\qquad
u_x^{uni},u_y^{uni}\sim U[-A_{uni},A_{uni}].
$$

完整速度为：

$$
u(x)=u^{Fourier}(x)+u^{uni}.
$$

$A_{uni}$ 是 uniform 分量的幅度超参数，第一版先记录为待调参数，不和 Fourier mode 的 $\xi_l$ 混在一起。

之后使用固定解析采样网格估计完整速度的 RMS，并将速度归一化到：

$$
u_0=1.
$$

归一化后的理论速度同时用于粒子和 staggered grid：

$$
v_p^T=u(x_p),
$$

$$
u_{i,R}^{x,T}=u_x(x_i^R),
\qquad
u_{i,U}^{y,T}=u_y(x_i^U).
$$

---

## 7. Roundtrip 前向路径

每个样本先构造初始粒子 token：

$$
\left[
\frac{x_p-c(p)}h,
v_p^T,
\bar m_p
\right],
$$

以及初始 grid token：

$$
\left[
u_x(x_i^L),
u_x(x_i^R),
u_y(x_i^D),
u_y(x_i^U),
\rho_i
\right].
$$

随后执行：

### 7.1 G2P

用 `Grid-to-Particle Cross Attention` 从理论 grid 状态预测粒子速度：

$$
\hat v_p
=
\operatorname{G2P}_\theta
\left(
x_p,
m_p,
u_g^T,
\rho_g
\right).
$$

### 7.2 P2G

再用预测粒子速度和同一组粒子质量执行 `Particle-to-Grid Cross Attention`：

$$
\left(
\hat u_g,
\hat\rho_g
\right)
=
\operatorname{P2G}_\theta
\left(
x_p,
\hat v_p,
m_p,
u_g^T,
\rho_g
\right).
$$

其中 $\hat u_g$ 表示每个 cell 拥有的两个 staggered face 速度：

$$
\hat u_g=
\left(
\hat u^x_{i,R},
\hat u^y_{i,U}
\right).
$$

P2G 中的 Particle Encoder 使用 $\hat v_p$ 作为当前粒子速度输入，而不是初始理论速度 $v_p^T$。这样 roundtrip loss 会约束 G2P 输出在后续 P2G 中的实际用途。

---

## 8. Loss

训练 loss 包含三项：

### 8.1 Particle Velocity L2

$$
\mathcal L_p
=
\frac1{u_0^2}
\frac{\sum_pm_p\|\hat v_p-v_p^T\|_2^2}
{\sum_pm_p}.
$$

### 8.2 Grid Velocity L2

grid velocity loss 只监督每个 cell 拥有的右侧 $x$-face 和上侧 $y$-face：

$$
\mathcal L_u
=
\frac1{u_0^2}
\frac1{N^2}
\sum_i
\left[
\left(\hat u^x_{i,R}-u_x(x_i^R)\right)^2
+
\left(\hat u^y_{i,U}-u_y(x_i^U)\right)^2
\right].
$$

### 8.3 Grid Density L2

density 使用相对误差：

$$
\mathcal L_\rho
=
\frac1{N^2}
\sum_i
\left(
\frac{\hat\rho_i-\rho_i}{\rho_0}
\right)^2.
$$

其中：

$$
\rho_0=\frac1{|\Omega|}=1.
$$

总 loss 为：

$$
\mathcal L
=
\lambda_p\mathcal L_p
+
\lambda_u\mathcal L_u
+
\lambda_\rho\mathcal L_\rho.
$$

三项权重第一版先不固定数值，训练初期记录三项原始量级后再调整：

$$
\lambda_p,\lambda_u,\lambda_\rho
\quad
\text{待实验确定}.
$$

---

## 9. 训练流程

每次 update：

1. 从 $\{40,48,56,64,72\}$ 中随机选择一个训练分辨率 $N$；
2. 从 `random_points/outputs/` 选择一个已生成点集；
3. 对点集施加随机周期平移；
4. 为每个粒子采样截断正态相对质量 $\eta_p$，并归一化得到 $m_p$；
5. 按新的 Fourier 分布采样理论速度场，振幅正比 $1/|k|$，并加入 uniform velocity 分量；
6. 在粒子位置、staggered face center 处评价理论速度；
7. 从候选 compact density kernel 中随机选择一个，用该 kernel 统计 grid density target $\rho_i$；
8. 执行 G2P attention 得到 $\hat v_p$；
9. 用 $\hat v_p$ 执行 P2G attention 得到 $\hat u_g,\hat\rho_g$；
10. 计算 particle velocity、grid velocity、grid density 三项 L2 loss；
11. 反向传播并更新参数。

默认训练配置先与已有阶段保持相近：

```text
batch_size=4
max_updates=10000
learning_rate=0.001
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

checkpoint 建议写入独立目录：

```text
outputs/attention_roundtrip/checkpoints/
```

---

## 10. 需要记录的诊断量

除了训练 loss，还应记录：

* $\mathcal L_p,\mathcal L_u,\mathcal L_\rho$ 的未加权原始值；
* $\sum_i\hat\rho_ih^2$ 与 $\sum_pm_p$ 的质量误差；
* 每个分辨率的 density RMS 与最大误差；
* 每个分辨率的 grid velocity RMS 误差；
* 每个分辨率的 particle velocity RMS 误差；
* attention 邻域最大长度 $L_{\max}$ 和平均有效邻居数；
* G2P 后再 P2G 的 roundtrip 是否出现速度或密度发散。

第一版先不把质量守恒误差加入 loss，只作为诊断；若 $\hat\rho$ 明显漂移，再考虑给 density 分支增加显式质量守恒约束。
