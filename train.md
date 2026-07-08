# Attention+CG Rollout 训练设计

## 1. 训练目标

本阶段训练 `model.md` 中的 pure attention staggered-grid transfer，但训练路径不再是单次 roundtrip，而是带 pressure projection 的 5 步 rollout。

Student 模型使用低分辨率粒子和低分辨率 staggered grid。每个训练样本先从解析速度场构造初始 grid 状态：

* 初始 grid face 速度使用解析速度；
* 初始 grid density 使用 kernel function 从 student 粒子质量统计得到；
* 初始粒子速度不直接使用解析速度，而是由初始 grid face 速度通过 kernel function 插值得到。

随后执行 5 步：

$$
\mathrm{G2P}_\theta
\rightarrow
\mathrm{P2G}_\theta
\rightarrow
\mathrm{CG\ pressure\ projection}
$$

每一步先由 G2P 更新粒子速度，再由 P2G 写回 staggered grid，之后用 CG 求解 Poisson equation 并投影到无散速度场。下一步继续从投影后的 grid velocity 出发。

Ground truth 使用一个高分辨率 teacher：APIC+staggered grid。Teacher 的粒子密度和网格密度都扩大 $5\times5$ 倍，即 student 为 $N\times N$ 时，teacher 使用 $5N\times5N$ staggered grid 和 $25$ 倍粒子数。Teacher 和 student 的初始粒子位置不要求相同。

训练监督不直接使用解析粒子速度。每个 rollout step 的 particle velocity target 由 teacher 的 staggered grid velocity 通过同一个 kernel function 插值到 student 粒子位置得到。Grid velocity 和 density target 由 teacher 的高分辨率结果限制到 student grid 上得到。

默认先训练：

```text
max_epochs=30000
rollout_steps=5
device=cuda:0
```

---

## 2. 周期域、网格与随机点

计算域为二维单位周期域：

$$
\Omega=[0,1)^2.
$$

Student 训练网格分辨率为：

$$
\mathcal N_{\mathrm{train}}
=
\{40,48,56,64,72\}.
$$

Student 粒子使用 `random_points/outputs/` 中已经生成的周期抖动点集。每个 $N\times N$ student grid 使用：

$$
N_p=4N^2
$$

个粒子，即平均每个 student cell 有 4 个粒子。

Teacher 使用同一个物理周期域，但分辨率扩大 5 倍：

$$
N_T=5N,
\qquad
N_{p,T}=4N_T^2=25N_p.
$$

Teacher 也使用已有随机点集，选择 $N_T$ 对应的点集。Teacher 和 student 的 set id、随机平移可以独立采样，因此二者初始粒子位置不要求一致。

每个样本对 student 和 teacher 点集分别施加整体周期平移：

$$
x_p=(\tilde x_p+\tau_s)\bmod1,
$$

$$
x^T_q=(\tilde x^T_q+\tau_T)\bmod1.
$$

网格间距为：

$$
h=\frac1N,
\qquad
h_T=\frac1{N_T}.
$$

所有距离都使用周期最短距离。

---

## 3. Staggered Grid 采样

速度采样在每条边的中心。

对 student cell $i=(a,b)$：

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

初始 student grid face velocity 由解析速度场采样：

$$
u^{s,0}_{i,L}=u_x(x_i^L),
\qquad
u^{s,0}_{i,R}=u_x(x_i^R),
$$

$$
v^{s,0}_{i,D}=u_y(x_i^D),
\qquad
v^{s,0}_{i,U}=u_y(x_i^U).
$$

Teacher 初始 staggered grid face velocity 也由同一个解析速度场在 $5N\times5N$ grid 的 face center 上采样。

P2G 的 grid output 与 `model.md` 保持一致，每个 cell 输出自己拥有的右侧 $x$-face、上侧 $y$-face 和 cell density：

$$
y_i^g=
\left[
u^x_{i,R},
u^y_{i,U},
\rho_i
\right].
$$

---

## 4. 粒子质量随机化

Student 和 teacher 均使用随机粒子质量。先采样相对质量因子：

$$
\eta_p\sim\operatorname{TruncNormal}(\mu_\eta,\sigma_\eta;1,2),
$$

其中第一版取：

$$
\mu_\eta=1.5,
\qquad
\sigma_\eta=\frac16.
$$

截断区间为 $[1,2]$。

为了避免不同样本的总质量尺度漂移，student 质量归一化为总质量 $M=1$：

$$
m_p=
\frac{\eta_p}
{\sum_q\eta_q}.
$$

Teacher 也归一化到同一个总质量：

$$
\sum_qm^T_q=1.
$$

因此 teacher 的粒子数量是 student 的 $25$ 倍，但总质量不变，单个 teacher 粒子的平均质量约为 student 的 $1/25$。

Particle Encoder 中的质量输入使用相对质量：

$$
\bar m_p=
\frac{m_p}{1/N_p}.
$$

这样不同 student 分辨率下输入尺度保持一致。

---

## 5. Kernel Density 与 Kernel Velocity Interpolation

训练阶段从以下 compact kernel 中随机选择一个：

| kernel | $R/h$ | 用途 |
| --- | ---: | --- |
| biweight | 2.5 | density 与 velocity interpolation |
| tent | 2.5 | density 与 velocity interpolation |
| quadratic B-spline | 2.5 | density 与 velocity interpolation |
| Epanechnikov | 2.0 | density 与 velocity interpolation |
| tent | 2.0 | density 与 velocity interpolation |

同一个训练样本内，student density、teacher density、初始 particle velocity 插值、以及 teacher-to-student target 插值使用同一个 kernel 类型和相同的无量纲支撑半径 $R/h$。Teacher 上使用相同物理半径：

$$
R_{\mathrm{phys}}=Rh,
$$

因此 teacher 的无量纲支撑半径为：

$$
R_T/h_T=5R.
$$

这样 teacher 只是更高分辨率 reference，而不是使用更窄的物理 kernel。

一维 kernel 记为 $K_\kappa(r;R)$，二维权重为：

$$
w_{ip}
=
K_\kappa\left(\frac{x_{p,x}-c_{i,x}}h;R\right)
K_\kappa\left(\frac{x_{p,y}-c_{i,y}}h;R\right).
$$

Density scatter 对每个粒子的 stencil 权重做离散归一化：

$$
\widetilde w_{ip}
=
\frac{w_{ip}}
{\sum_jw_{jp}+\epsilon}.
$$

Cell 质量和密度为：

$$
M_i=
\sum_pm_p\widetilde w_{ip},
$$

$$
\rho_i=
\frac{M_i}{h^2}.
$$

初始 student 粒子速度由解析 grid face velocity 通过同一 kernel 插值得到：

$$
v_p^{s,0}
=
\operatorname{Interp}_\kappa
\left(
x_p,
u_g^{s,0}
\right).
$$

这一步是固定 kernel interpolation，不是 attention，不参与学习。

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

Mode 振幅正比 $1/|k|$：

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

同时加入空间常值的 uniform velocity 分量：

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

之后使用固定解析采样网格估计完整速度的 RMS，并将速度归一化到：

$$
u_0=1.
$$

---

## 7. Teacher: 5 倍分辨率 APIC+Staggered

Teacher 使用 $5N\times5N$ staggered grid 和 $25$ 倍粒子数。Teacher 初始 grid velocity 来自解析速度场，teacher 初始粒子速度也由 teacher grid 通过 kernel interpolation 得到：

$$
v_q^{T,0}
=
\operatorname{Interp}_\kappa
\left(
x_q^T,
u_g^{T,0}
\right).
$$

Teacher 每一步使用 APIC+staggered transfer：

1. 从当前 teacher grid velocity 插值得到 teacher 粒子速度和 affine matrix；
2. 更新 teacher 粒子速度；
3. 使用 APIC P2G 写回 teacher staggered face velocity；
4. 用 teacher density 构造 Poisson equation；
5. 用 CG 求解 pressure；
6. 投影 teacher staggered velocity；
7. 对粒子位置做周期 advection。

Teacher rollout 记为：

$$
\left(
x_q^{T,t},
v_q^{T,t},
u_g^{T,t},
\rho_g^{T,t}
\right),
\qquad
t=0,\dots,5.
$$

Teacher 和 student 初始粒子位置不要求对应。监督 student particle velocity 时，不使用 teacher 粒子速度的最近邻匹配，而是从 teacher staggered grid velocity 插值到 student 粒子位置：

$$
v_{p,\mathrm{target}}^t
=
\operatorname{Interp}_\kappa
\left(
x_p^t,
u_g^{T,t}
\right).
$$

Student grid velocity target 由 teacher staggered grid 限制到 student grid 的 face center：

$$
u_{g,\mathrm{target}}^t
=
\operatorname{Restrict}_{5\rightarrow1}
\left(
u_g^{T,t}
\right).
$$

Student density target 由 teacher density 限制到 student cell：

$$
\rho_{g,\mathrm{target}}^t
=
\operatorname{Restrict}_{5\rightarrow1}
\left(
\rho_g^{T,t}
\right).
$$

第一版限制算子使用 $5\times5$ block average。对 staggered face velocity，使用覆盖同一物理 face neighborhood 的 teacher faces 做平均；对 cell density，直接平均对应 $5\times5$ teacher cells。

---

## 8. Student Rollout 前向路径

Student 初始状态为：

$$
u_g^{s,0}=u_g^{analytic},
\qquad
\rho_g^{s,0}=\rho_\kappa(x_p,m_p),
$$

$$
v_p^{s,0}
=
\operatorname{Interp}_\kappa
\left(
x_p^0,
u_g^{s,0}
\right).
$$

每个 student step 执行：

### 8.1 G2P

用当前 grid 状态和当前粒子状态执行 attention G2P：

$$
\hat v_p^t
=
\operatorname{G2P}_\theta
\left(
x_p^t,
v_p^{s,t},
m_p,
u_g^{s,t},
\rho_g^{s,t}
\right).
$$

G2P 输出直接更新粒子速度：

$$
v_p^{s,t+1/2}=\hat v_p^t.
$$

### 8.2 P2G

用更新后的粒子速度执行 attention P2G：

$$
\left(
\tilde u_g^{s,t+1},
\tilde\rho_g^{s,t+1}
\right)
=
\operatorname{P2G}_\theta
\left(
x_p^t,
v_p^{s,t+1/2},
m_p,
u_g^{s,t},
\rho_g^{s,t}
\right).
$$

### 8.3 CG Pressure Projection

P2G 后对 staggered grid velocity 做压力投影。离散 Poisson equation 写成：

$$
A(\rho)\,p=b(u,\rho),
$$

其中 $A$ 是周期边界下的压力 Laplacian，$p$ 是 cell pressure，$b$ 由 staggered velocity divergence 构造。CG 求得 pressure 后：

$$
u_g^{s,t+1}
=
\tilde u_g^{s,t+1}
-
\Delta t
\frac1{\rho_g^{s,t+1}}
\nabla_h p.
$$

Density 更新为：

$$
\rho_g^{s,t+1}=\tilde\rho_g^{s,t+1}.
$$

### 8.4 Particle Advection

用更新后的粒子速度推进位置：

$$
x_p^{t+1}
=
\left(
x_p^t+\Delta t\,v_p^{s,t+1/2}
\right)\bmod1.
$$

之后重建 attention 邻域表，进入下一步。

完整 rollout 为：

$$
\left[
\mathrm{G2P}
\rightarrow
\mathrm{P2G}
\rightarrow
\mathrm{CG}
\rightarrow
\mathrm{advect}
\right]
\times5.
$$

---

## 9. CG 反向传播

压力投影中的 CG 线性系统写为：

$$
A(\lambda)x=b(\lambda),
$$

其中 $x$ 表示 pressure 解，$\lambda$ 表示任意会影响 $A$ 或 $b$ 的上游变量，例如 velocity、density 或网络参数的输出。

对两边求导：

$$
A\frac{\partial x}{\partial\lambda}
=
\frac{\partial b}{\partial\lambda}
-
\frac{\partial A}{\partial\lambda}x.
$$

因此：

$$
\frac{\partial x}{\partial\lambda}
=
A^{-1}
\left(
\frac{\partial b}{\partial\lambda}
-
\frac{\partial A}{\partial\lambda}x
\right).
$$

实现反向传播时不展开 CG 的每一步迭代，而是把 CG solve 视为隐式层：

1. 前向用 CG 求解 $Ax=b$；
2. 反向给定上游梯度 $\bar x=\partial\mathcal L/\partial x$；
3. 再解一次伴随系统：

$$
A^T y=\bar x.
$$

4. 对参数或输入累积梯度：

$$
\bar b += y,
$$

$$
\bar\lambda +=
y^T
\left(
\frac{\partial b}{\partial\lambda}
-
\frac{\partial A}{\partial\lambda}x
\right).
$$

当前 Poisson 系统使用对称离散 Laplacian，第一版可取 $A^T=A$，因此 backward 仍用同一个 CG solver。这样一次 pressure projection 的训练代价约为两次 CG solve：一次 forward，一次 backward。

---

## 10. Loss

5 步 rollout 的每一步都与 teacher 对齐。第 $t$ 步监督：

* student particle velocity $v_p^{s,t}$ 对齐 teacher grid 插值得到的 $v_{p,\mathrm{target}}^t$；
* student grid face velocity $u_g^{s,t}$ 对齐 teacher 限制到 student grid 的 $u_{g,\mathrm{target}}^t$；
* student grid density $\rho_g^{s,t}$ 对齐 teacher 限制到 student grid 的 $\rho_{g,\mathrm{target}}^t$。

Particle velocity loss：

$$
\mathcal L_p^t
=
\frac{\sum_pm_p
\left\|
v_p^{s,t}-v_{p,\mathrm{target}}^t
\right\|_2^2}
{\sum_pm_p}.
$$

Grid velocity loss：

$$
\mathcal L_u^t
=
\frac1{N^2}
\sum_i
\left[
\left(
u_{i,R}^{s,t}-u_{i,R,\mathrm{target}}^t
\right)^2
+
\left(
u_{i,U}^{s,t}-u_{i,U,\mathrm{target}}^t
\right)^2
\right].
$$

Grid density loss：

$$
\mathcal L_\rho^t
=
\frac1{N^2}
\sum_i
\left(
\rho_i^{s,t}-\rho_{i,\mathrm{target}}^t
\right)^2.
$$

总 loss 为：

$$
\mathcal L
=
\sum_{t=1}^5
\left(
\lambda_p\mathcal L_p^t
+
\lambda_u\mathcal L_u^t
+
\lambda_\rho\mathcal L_\rho^t
\right).
$$

第一版先记录三项未加权量级，再调整：

$$
\lambda_p,\lambda_u,\lambda_\rho
\quad
\text{待实验确定}.
$$

---

## 11. 训练流程

每次 update：

1. 从 $\{40,48,56,64,72\}$ 中随机选择 student 分辨率 $N$；
2. 设置 teacher 分辨率 $N_T=5N$；
3. 分别为 student 和 teacher 读取已有随机点集；
4. 分别施加随机周期平移；
5. 为 student 和 teacher 粒子采样随机质量，并分别归一化为总质量 1；
6. 采样解析速度场，并在 student、teacher staggered face center 处评价初始速度；
7. 从候选 compact kernel 中随机选择一个 kernel；
8. 用该 kernel 计算 student 和 teacher 的初始 grid density；
9. 用该 kernel 从初始 grid velocity 插值得到 student 和 teacher 初始粒子速度；
10. 用 teacher 执行 5 步 APIC+staggered+CG rollout；
11. 用 student attention 模型执行 5 步 G2P、P2G、CG rollout；
12. 每一步用 teacher grid 插值得到 student particle velocity target；
13. 每一步把 teacher grid velocity 和 density 限制到 student grid，得到 grid target；
14. 累积 5 步 particle velocity、grid velocity、grid density loss；
15. 通过隐式 CG backward 反向传播并更新 attention 参数。

默认训练配置：

```text
rollout_steps=5
max_epochs=30000
learning_rate=1e-4
learning_rate_after_switch=1e-5
lr_switch_epoch=10000
checkpoint_interval=500
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

checkpoint 写入：

```text
outputs/model/checkpoints/
```

---

## 12. 需要记录的诊断量

除了训练 loss，还应记录：

* 每一步的 $\mathcal L_p^t,\mathcal L_u^t,\mathcal L_\rho^t$ 未加权原始值；
* 5 步累计 loss；
* CG forward 的残差、迭代次数和是否收敛；
* CG backward 伴随 solve 的残差、迭代次数和是否收敛；
* 每一步投影前后的 divergence RMS；
* $\sum_i\rho_i h^2$ 与 $\sum_pm_p$ 的质量误差；
* 每个分辨率的 grid velocity RMS 误差；
* 每个分辨率的 particle velocity RMS 误差；
* attention 邻域最大长度 $L_{\max}$ 和平均有效邻居数；
* 5 步 rollout 中速度、密度和 CG 残差是否发散。

第一版先不把质量守恒误差加入 loss，只作为诊断；若 $\hat\rho$ 明显漂移，再考虑给 density 分支增加显式质量守恒约束。
