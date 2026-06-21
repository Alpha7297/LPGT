# Phase 1：多分辨率局部 Learned P2G

## 1. 目标

本阶段比较两个不使用CNN的 learned P2G 模型。两个模型共享 particle encoder 和 edge encoder，但采用不同的解码位置：

- Model1在grid上解码速度增量；
- Model2在particle上解码额外速度和affine矩阵。

训练只执行一次 learned P2G，不执行pressure solve、粒子位置推进或多步rollout。teacher直接使用解析Fourier速度场，不使用APIC+IDP，也不维护独立的teacher粒子状态。

---

## 2. 周期域与多分辨率网格

计算域为二维单位周期域：

$$
\Omega=[0,1)^2.
$$

训练网格分辨率只从以下集合选择：

$$
\mathcal N_{\mathrm{train}}=\{32,40,48,56,64,72\}.
$$

测试网格分辨率固定为：

$$
\mathcal N_{\mathrm{test}}=\{44,52,60,72\}.
$$

训练集和测试集只有$72$这一种分辨率重合。$44$、$52$和$60$在训练中从未出现，用于测试模型对未见网格分辨率的泛化能力。每次optimizer update只会随机选择一个$i\in\mathcal N_{\mathrm{train}}$，不会使用$44$、$52$或$60$。当前update的4个batch样本使用相同分辨率，以便粒子和网格状态在一个Warp batch中并行执行。

网格大小为

$$
h=\frac{1}{i},
$$

网格中心为

$$
r_g=\left((g_x+\tfrac12)h,(g_y+\tfrac12)h\right).
$$

所有距离都使用周期最短距离。

---

## 3. 粒子点集

每个$i\times i$网格固定使用

$$
N_p=4i^2
$$

个粒子，即平均每个grid cell有4个粒子。训练和测试所需分辨率的点数为：

| grid | particles | usage |
| ---: | ---: | :--- |
| $32^2$ | $4096$ | train |
| $40^2$ | $6400$ | train |
| $44^2$ | $7744$ | test，训练未见 |
| $48^2$ | $9216$ | train |
| $52^2$ | $10816$ | test，训练未见 |
| $56^2$ | $12544$ | train |
| $60^2$ | $14400$ | test，训练未见 |
| $64^2$ | $16384$ | train |
| $72^2$ | $20736$ | train和test |

`random_points/generate.py`为每个分辨率生成16个周期抖动点集。点集基于$2i\times2i$子格，每个student cell在随机平移前恰好包含4个粒子。

每个样本随机选择一个点集，并采样整体周期平移：

$$
r_p=(\widetilde r_p+\tau)\bmod1,
\qquad \tau\sim U([0,1)^2).
$$

整体平移不改变粒子在$2i\times2i$子格中的拓扑顺序，因此edge encoder可以直接检查每个粒子的$7\times7$周期子格候选，不需要显式邻接表或HashGrid。

参考密度为$\rho_0=1$，粒子质量为

$$
m_p=\frac{\rho_0}{4i^2}.
$$

每个样本的总质量恒为1。

---

## 4. Fourier训练集与测试集

Fourier数据分布保持不变。

速度由周期流函数产生：

$$
u_x=\frac{\partial\psi}{\partial y},\qquad
u_y=-\frac{\partial\psi}{\partial x}.
$$

每个样本包含8个mode：

- 从$1\leq|k|\leq4$中无放回采样4个低频mode；
- 训练和IID测试从$5\leq|k|\leq16$中无放回采样4个高频mode；
- Fourier OOD测试将高频集合替换为$17\leq|k|\leq20$。

mode振幅和相位保持原定义：

$$
a_l=\frac{\xi_l}{2\pi|k_l|^2},\qquad
\xi_l\sim U[0.5,1],\qquad
\phi_l\sim U[0,2\pi).
$$

速度RMS仍使用固定$256\times256$解析网格归一化到$u_0=1$。该网格只用于CPU上评价解析Fourier函数，不包含APIC粒子或模拟状态。

对每个样本，直接在粒子位置评价解析速度：

$$
u_p=u^{exact}(r_p).
$$

解析teacher target直接在当前student网格中心评价：

$$
u_g^T=u^{exact}(r_g).
$$

因此teacher不做P2G，不保存$256^2\times4$个teacher粒子，也不需要解析affine矩阵。

---

## 5. PIC roundtrip特征

解析速度$u_p$初始化后，先在Tape外执行一次普通center-grid PIC P2G：

$$
m_g=\sum_pm_pw_{gp},
$$

$$
q_g^{PIC}=\sum_pm_pw_{gp}u_p,
$$

$$
v_g^{PIC}=\frac{q_g^{PIC}}{m_g+\epsilon}.
$$

再将$v_g^{PIC}$和网格密度gather回粒子，但不更新粒子状态：

$$
v_p=\frac{\sum_gw_{gp}v_g^{PIC}}{\sum_gw_{gp}},
$$

$$
\rho_p=\frac{\sum_gw_{gp}\rho_g}{\sum_gw_{gp}},
\qquad
\rho_g=\frac{m_g}{h^2}.
$$

roundtrip误差为

$$
e_p=\frac{u_p-v_p}{u_0}.
$$

该过程只构造网络输入，不是learned G2P，也不会覆盖解析粒子速度$u_p$。

---

## 6. Particle encoder

particle encoder输入7维无量纲特征：

$$
x_p=\left[
\frac{r_p-r_{cell(p)}}{h},
\frac{u_p}{u_0},
e_p,
\frac{\rho_p-\rho_0}{\rho_0}
\right]\in\mathbb R^7.
$$

网络结构为：

$$
7\rightarrow32\rightarrow16.
$$

隐藏层使用SiLU，输出记为

$$
z_p\in\mathbb R^{16}.
$$

---

## 7. Edge encoder

对于粒子$p$，检查其周期$2i\times2i$子格上的$7\times7$候选粒子$q$，再使用二次spline权重筛选实际邻居：

$$
w_{pq}=B\left(\frac{r_{p,x}-r_{q,x}}{h}\right)
B\left(\frac{r_{p,y}-r_{q,y}}{h}\right),
$$

其中上式实现为两个一维核的乘积：

$$
w_{pq}=B_xB_y,
$$

且$B(r)=0$当$|r|\geq1.5$。

edge encoder输入7维：

$$
x_{pq}=\left[
\frac{r_p-r_q}{h},
\frac{u_p-u_q}{u_0},
e_p-e_q,
\frac{\rho_p-\rho_q}{\rho_0}
\right]\in\mathbb R^7.
$$

网络结构为：

$$
7\rightarrow32\rightarrow16.
$$

得到$\zeta_{pq}$后，直接在同一个Warp kernel中完成加权gather：

$$
\zeta_p=
\frac{\sum_qw_{pq}\zeta_{pq}}
{\sum_qw_{pq}+\epsilon}.
$$

实现不物化每条edge的隐藏激活，因此显存复杂度不随edge数量乘以latent维度增长。

---

## 8. Model1：grid velocity correction

每个粒子组成35维payload：

$$
s_p=\left[
z_p,\zeta_p,\frac{u_p}{u_0},
\frac{\rho_p-\rho_0}{\rho_0}
\right].
$$

使用与PIC相同的spline核scatter并按网格质量归一化：

$$
s_g=\frac{\sum_pm_pw_{gp}s_p}{m_g+\epsilon}.
$$

grid decoder为：

$$
35\rightarrow32\rightarrow32\rightarrow2.
$$

最后一层零初始化，输出有界速度增量：

$$
\delta v_g^{raw}=u_0\tanh(D_g(s_g)).
$$

为保持总线性动量，减去质量加权平均值：

$$
\overline{\delta v}=
\frac{\sum_gm_g\delta v_g^{raw}}
{\sum_gm_g+\epsilon},
$$

$$
\delta v_g=\delta v_g^{raw}-\overline{\delta v}.
$$

Model1输出：

$$
v_g^{M1}=v_g^{PIC}+\delta v_g.
$$

---

## 9. Model2：particle velocity and affine correction

particle decoder输入：

$$
h_p=[z_p,\zeta_p]\in\mathbb R^{32}.
$$

网络结构为：

$$
32\rightarrow32\rightarrow32\rightarrow6.
$$

最后一层零初始化。前2维给出粒子额外速度，后4维构成$2\times2$ affine矩阵：

$$
\delta u_p^{raw}=u_0\tanh(D_p(h_p)_{0:2}),
$$

$$
A_p=2\frac{u_0}{h}
\begin{bmatrix}
\tanh(D_p(h_p)_2)&\tanh(D_p(h_p)_3)\\
\tanh(D_p(h_p)_4)&\tanh(D_p(h_p)_5)
\end{bmatrix}.
$$

先移除粒子额外速度的质量加权平均值：

$$
\delta u_p=\delta u_p^{raw}
-\frac{\sum_qm_q\delta u_q^{raw}}
{\sum_qm_q+\epsilon}.
$$

随后只执行一次learned affine P2G：

$$
q_g^{M2}=\sum_pm_pw_{gp}
\left[u_p+\delta u_p+A_p(r_g-r_p)\right],
$$

$$
v_g^{M2}=\frac{q_g^{M2}}{m_g+\epsilon}.
$$

单个$A_p(r_g-r_p)$关于位移只包含一阶信息，但不同粒子的$A_p$由非线性encoder预测，再经spline叠加后，最终网格速度不是全局一阶函数。本阶段不加入二阶张量。

---

## 10. Loss

训练loss只使用质量加权网格速度误差：

$$
\mathcal L_b^M=
\frac{1}{M_bu_0^2}
\sum_gm_g
\left\|v_g^M-u_g^T\right\|_2^2,
$$

其中

$$
M_b=\sum_gm_g=1.
$$

batch loss为4个样本的平均：

$$
\mathcal L^M=\frac14\sum_{b=1}^4\mathcal L_b^M.
$$

训练loss不包含teacher affine监督、APIC target、无权空网格误差或多步rollout误差。

---

## 11. 训练流程

每次update：

1. 使用独立resolution RNG从$\mathcal N_{\mathrm{train}}$选择一个网格分辨率；
2. 为4个样本分别选择点集并施加随机周期平移；
3. 按原Fourier训练分布生成4个解析速度场；
4. 直接评价解析粒子速度$u_p$和解析网格target $u_g^T$；
5. 在Tape外执行普通PIC P2G/G2P gather，构造roundtrip和密度特征；
6. 在Tape内执行particle encoder、edge encoder和所选模型的一次learned P2G；
7. 计算质量加权网格速度loss并反向传播；
8. 执行一次AdamW update。

默认配置：

```text
batch_size=4
max_updates=10000
learning_rate=0.001
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

新架构checkpoint写入：

```text
outputs/phase1_new/checkpoints/
```

该目录与旧phase1 checkpoint隔离，避免旧参数形状被误加载。

---

## 12. 测试

`test.py`只测试Model1和Model2。IID和Fourier OOD各使用128个确定性样本，分辨率按$44,52,60,72$循环覆盖，每种分辨率各有32个样本。其中只有$72$在训练中出现过，$44$、$52$和$60$在训练中均未出现。

这里的网格分辨率泛化与Fourier分布泛化是两个独立维度：IID测试沿用训练的Fourier mode范围，Fourier OOD测试使用$17\leq|k|\leq20$，但两者都使用同一组$\mathcal N_{\mathrm{test}}$网格分辨率。

主误差与训练一致，为质量加权网格速度误差。测试还报告以下诊断量，但不把它们加入当前训练loss：

- 无权网格速度误差；
- PIC roundtrip粒子误差；
- divergence误差；
- vorticity误差；
- 动能相对误差；
- 总线性动量误差；
- 每种分辨率的最小网格质量。

这些诊断用于识别“速度误差较小但原流场结构维持较差”的模型。若Model1再次出现该现象，应优先选择Model2，或者在下一阶段加入短rollout/结构loss，而不是把这些额外目标混入当前单步phase1定义。
