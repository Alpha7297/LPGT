# Attention One-step Transfer 训练设计

## 1. 训练目标

本阶段训练 `model.md` 中的 kernel-baseline attention residual transfer。训练入口是 `model/train.py` 的 `train()`，不是 5 步 rollout，也不解 CG。

每个 epoch 固定使用 1 个样本，不使用 minibatch。每个样本同时构造一次 P2G 监督和一次 G2P 监督：

$$
\mathcal L
=
\lambda_p\mathcal L_p
+
\lambda_u\mathcal L_u
+
\lambda_\rho\mathcal L_\rho.
$$

第一版权重取：

```text
LOSS_WEIGHTS=(1.0,1.0,1.0)
```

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

粒子使用 `random_points/outputs/` 中已经生成的周期抖动点集。每个 $N\times N$ grid 使用：

$$
N_p=4N^2.
$$

每个样本从对应分辨率的点集中随机选择一个 set，并施加整体周期平移：

$$
x_p=(\tilde x_p+\tau)\bmod1.
$$

网格间距为：

$$
h=\frac1N.
$$

所有距离都使用周期最短距离。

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

解析 staggered grid face velocity 为：

$$
u^{*,x}_{i,L}=u_x(x_i^L),
\qquad
u^{*,x}_{i,R}=u_x(x_i^R),
$$

$$
u^{*,y}_{i,D}=u_y(x_i^D),
\qquad
u^{*,y}_{i,U}=u_y(x_i^U).
$$

每个 cell 的 grid output 使用自己拥有的右侧 $x$-face、上侧 $y$-face 和 cell density：

$$
y_i^g=
\left[
u^x_{i,R},
u^y_{i,U},
\rho_i
\right].
$$

## 4. 粒子质量

训练时每个粒子采样随机相对质量：

$$
\eta_p\sim\operatorname{TruncNormal}(1.5,1/6;1,2).
$$

Particle Encoder 的质量输入就是 $\eta_p$。用于 kernel P2G 和密度统计的物理质量归一化到总质量 1：

$$
m_p=\frac{\eta_p}{\sum_q\eta_q}.
$$

eval 时不随机质量，取：

$$
\eta_p=1,
\qquad
m_p=\frac1{N_p}.
$$

## 5. Kernel 与 Attention 邻域

训练阶段从以下 compact kernel 中随机选择一个：

| kernel | $R/h$ | 用途 |
| --- | ---: | --- |
| biweight | 1.5 | density、P2G baseline、G2P baseline |
| tent | 1.5 | density、P2G baseline、G2P baseline |
| quadratic B-spline | 1.5 | density、P2G baseline、G2P baseline |
| Epanechnikov | 1.5 | density、P2G baseline、G2P baseline |

支撑半径固定为：

$$
R=1.5h.
$$

attention 寻找 token 邻域也使用同一个支撑半径 $R=1.5h$，不再额外定义独立 attention radius。整数 cell offset 的搜索范围为：

$$
\{-2,-1,0,1,2\}^2.
$$

最终是否进入邻域仍由周期距离判定：

$$
\|r\|<1.5h.
$$

Kernel 只用于构造 baseline transfer 和密度输入；cross attention 本身不乘 kernel 权重，也不做质量加权 softmax。

## 6. 解析速度场

速度场由周期流函数产生：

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

同时加入空间常值 uniform velocity：

$$
u^{uni}=
\left(
u_x^{uni},
u_y^{uni}
\right),
\qquad
u_x^{uni},u_y^{uni}\sim U[-A_{uni},A_{uni}].
$$

之后用固定解析采样网格估计完整速度的 RMS，并归一化到 $u_0=1$。

## 7. One-step P2G 监督

P2G 训练路径：

1. 粒子速度使用解析速度：

$$
v_p^*=u(x_p).
$$

2. 使用当前 kernel 和粒子质量做 P2G，得到 staggered grid velocity baseline：

$$
u_g^{K}
=
\operatorname{KernelP2G}(x_p,m_p,v_p^*).
$$

3. 使用同一个 kernel 统计 clean grid density：

$$
\rho_g^{K}
=
\operatorname{KernelDensity}(x_p,m_p).
$$

4. P2G 分支输入的 grid density 加 Gaussian 噪声：

$$
\rho_g^{in}
=
\rho_g^{K}
+
\epsilon,
\qquad
\epsilon\sim\mathcal N(0,0.1^2).
$$

5. attention P2G 使用粒子 token 与 grid baseline token 编码：

$$
\hat y_g
=
\operatorname{P2G}_\theta
\left(
x_p,
v_p^*,
\eta_p,
u_g^{K},
\rho_g^{in}
\right).
$$

6. decoder 输出 residual，并直接加到输入 baseline/state 上：

$$
\hat u_g=u_g^{K}+\Delta u_g,
\qquad
\hat\rho_g=\rho_g^{in}+\Delta\rho_g.
$$

P2G loss 包含 grid velocity 和 grid density：

$$
\mathcal L_u
=
\frac1{N^2}
\sum_i
\left[
(\hat u^x_{i,R}-u^{*,x}_{i,R})^2
+
(\hat u^y_{i,U}-u^{*,y}_{i,U})^2
\right],
$$

$$
\mathcal L_\rho
=
\frac1{N^2}
\sum_i
\left(
\hat\rho_i-\rho_i^{K}
\right)^2.
$$

这里 density target 是 clean kernel density，不包含噪声。

## 8. One-step G2P 监督

G2P 训练路径：

1. grid velocity 使用解析 staggered grid velocity $u_g^*$；
2. grid density 使用 clean kernel density $\rho_g^K$，不加噪声；
3. 用同一个 kernel 从解析 grid velocity 插值得到粒子 velocity baseline：

$$
v_p^{K}
=
\operatorname{KernelG2P}(x_p,u_g^*).
$$

4. attention G2P 使用粒子 baseline token 与 grid token 编码：

$$
\hat v_p
=
\operatorname{G2P}_\theta
\left(
x_p,
v_p^{K},
\eta_p,
u_g^*,
\rho_g^K
\right).
$$

5. decoder 输出 residual，并直接加到 baseline 上：

$$
\hat v_p=v_p^K+\Delta v_p.
$$

Particle velocity loss 为：

$$
\mathcal L_p
=
\sum_pm_p
\left\|
\hat v_p-v_p^*
\right\|_2^2.
$$

由于 $\sum_pm_p=1$，这等价于质量加权均值误差。

## 9. 训练配置

默认训练配置：

```text
max_epochs=10000
learning_rate=3e-4
learning_rate_after_switch=5e-5
lr_switch_epoch=5000
checkpoint_interval=500
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

checkpoint 写入：

```text
outputs/model/checkpoints/
```

## 10. 需要记录的诊断量

训练日志至少记录：

* $\mathcal L_p$；
* $\mathcal L_u$；
* $\mathcal L_\rho$；
* total loss；
* 分辨率 $N$；
* 随机点 set id；
* 当前 kernel 类型和支撑半径；
* elapsed time。

评估路径与训练的两个分支不同，使用串行 transfer 诊断：

* grid 初始速度为解析 staggered grid velocity；
* grid density 为 clean kernel density，不加 Gaussian noise；
* 先用 kernel G2P baseline 构造 particle velocity，再经过 G2P attention 得到修正后的 particle velocity，并计算 $L_p$；
* 再用修正后的 particle velocity 做 kernel P2G baseline，之后经过 P2G attention 得到修正后的 grid velocity，并计算 $L_u$；
* eval 的 total loss 使用 $L_p+L_u$，density 误差只作为诊断；
* eval 粒子相对质量固定为 1。
