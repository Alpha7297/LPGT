# Phase 4：局部速度梯度增强的 Learned P2G

## 1. 目标

Phase 4在Phase 1 learned P2G基础上加入由邻域粒子重建的$2\times2$速度梯度。模型仍然只执行一次learned P2G，不加入pressure solve、粒子推进或多步rollout。

当前保留两个网格端decoder模型：

- Model1：particle feature由7维增加到11维，新增4维为局部速度梯度；edge encoder仍使用原7维输入；
- Model2：保留Model1的11维particle feature，同时把edge encoder输入从7维增加到11维，在$\zeta_{pq}$中加入中心粒子与邻居粒子的局部速度梯度差；
- 两个模型的particle latent和edge latent输出维度都保持16，scatter到grid后的35维grid feature和grid decoder结构保持不变。

由于particle encoder第一层由$7\times32$变为$11\times32$，Phase 1 checkpoint不能直接加载。Phase 4从头训练，并使用独立输出目录。

---

## 2. 训练数据与teacher

Phase 4完全沿用Phase 1的数据与teacher定义：

- 二维单位周期域$[0,1)^2$；
- 训练分辨率$\{32,40,48,56,64,72\}$；
- 每个$i\times i$网格使用$4i^2$个周期抖动粒子；
- 每个样本包含4个低频和4个高频Fourier mode；
- 解析速度RMS归一化到$u_0=1$；
- 在粒子位置评价解析输入速度$u_p$；
- 在center grid位置评价解析teacher速度$u_g^T$。

训练teacher不执行P2G。普通PIC P2G/G2P roundtrip只用于构造网络输入特征。

---

## 3. 原7维particle feature

Phase 1的particle feature保持不变：

$$
f_p^{base}=
\left[
\frac{r_p-r_{cell}}{h},
\frac{u_p}{u_0},
\frac{u_p-v_p^{PIC\ roundtrip}}{u_0},
\frac{\rho_p-\rho_0}{\rho_0}
\right]\in\mathbb R^7.
$$

---

## 4. 邻域粒子速度梯度

### 4.1 邻域

对每个中心粒子$p$，使用其二次B-spline支持域内的邻粒子$q$。该支持域对应粒子附近$3\times3$个coarse-grid区域。

周期抖动点集基于$2i\times2i$子格，整体周期平移不改变子格拓扑。因此实现检查以$p$为中心的$7\times7$周期子格候选，并用二次B-spline核过滤：

$$
w_{pq}=N(\eta_{pq,x})N(\eta_{pq,y}),
\qquad
\eta_{pq}=\frac{r_q-r_p}{h}.
$$

只有$|\eta_x|<1.5$且$|\eta_y|<1.5$的邻粒子具有非零权重。

### 4.2 加权最小二乘

定义无量纲速度差：

$$
\Delta \widehat u_{pq}=\frac{u_q-u_p}{u_0}.
$$

对每个粒子构造$2\times2$位置矩矩阵和速度-位置协方差：

$$
D_p=\sum_qw_{pq}\eta_{pq}\eta_{pq}^T,
$$

$$
B_p=\sum_qw_{pq}\Delta\widehat u_{pq}\eta_{pq}^T.
$$

局部无量纲速度梯度为：

$$
G_p=B_pD_p^{-1}.
$$

$G_p$近似$(h/u_0)\nabla u(r_p)$，因此跨网格分辨率保持无量纲。若

$$
\det(D_p)\leq10^{-6}\max(D_{xx}D_{yy},1),
$$

则该粒子的4个梯度分量置零，避免病态逆矩阵产生异常输入。

### 4.3 11维particle encoder输入

最终particle feature为：

$$
f_p=
\left[
f_p^{base},
G_{xx},G_{xy},G_{yx},G_{yy}
\right]\in\mathbb R^{11}.
$$

particle encoder变为：

```text
11 -> 32 -> 16
```

Model1的edge encoder仍使用原始7维相对特征：

```text
7 -> 32 -> 16
```

---

## 5. Model1与Model2

### 5.1 Model1

Model1中，particle latent与edge context仍按二次B-spline质量权重scatter到grid，并与粒子速度和密度误差组成35维grid feature：

```text
16 particle latent + 16 edge context + 2 velocity + 1 density = 35
```

grid decoder保持Phase 1结构：

```text
35 -> 32 -> 32 -> 2
```

decoder输出以$tanh$限幅的grid速度残差，并执行质量加权零均值投影，保证correction不改变每个样本的总线性动量。

### 5.2 Model2

Model2不在particle上解码，也不输出affine矩阵。它仍然先把$z_p$、$\zeta_p$、粒子速度和密度误差scatter到grid，再在grid上用decoder输出网格速度增量。

Model2与Model1的区别只在edge encoder输入。对每个邻居$q$，在原7维edge feature后追加4维局部速度梯度差：

$$
\Delta G_{pq}=
\left[
G_{p,xx}-G_{q,xx},
G_{p,xy}-G_{q,xy},
G_{p,yx}-G_{q,yx},
G_{p,yy}-G_{q,yy}
\right].
$$

因此Model2的edge encoder为：

```text
11 -> 32 -> 16
```

$\zeta_{pq}$和聚合后的$\zeta_p$仍为16维。Model2后续的grid feature仍为35维，grid decoder仍为：

```text
35 -> 32 -> 32 -> 2
```

---

## 6. Loss与优化

训练loss保持Phase 1的质量加权网格速度误差：

$$
\mathcal L=
\frac1B\sum_{b=1}^B
\frac{\sum_gm_g\left\|(u_g^{model}-u_g^T)/u_0\right\|^2}
{\sum_gm_g+\epsilon}.
$$

默认训练配置：

```text
model=model2
batch_size=4
max_updates=30000
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

学习率与Phase 1完全一致：

| update | learning rate |
| ---: | ---: |
| $1\ldots3000$ | $10^{-3}$ |
| $3001\ldots4500$ | $3\times10^{-4}$ |
| $4501\ldots30000$ | $10^{-4}$ |

checkpoint每100 updates保存到：

```text
outputs/phase4/checkpoints/model2_<update>.npz
```

---

## 7. 测试

当前`train.py`默认训练Model2。既有`test.py`是上一轮Phase4 Model1@32500与Phase2 Learned G2P@8000的roundtrip评估脚本，不会自动加载Model2 checkpoint。

Model2训练完成后，单模块P2G测试应使用与Phase 1相同的测试口径：

- IID与Fourier OOD各128个确定性样本；
- 测试分辨率$\{44,52,60,72\}$；
- $44,52,60$为训练未见分辨率；
- Fourier OOD高频范围为$17\leq|k|\leq20$；
- 主指标为质量加权grid速度误差；
- 同时报告无权速度、散度、涡量、能量和总动量误差。

若要比较Model2，应在训练得到`outputs/phase4/checkpoints/model2_30000.npz`后显式切换测试脚本的模型与checkpoint基准。
