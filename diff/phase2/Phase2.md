# Phase 2：局部 Learned G2P

## 1. 目标

本阶段比较两个不使用CNN的learned G2P模型。两个模型共享grid encoder和grid neighbour encoder，但在不同位置解码：

- Model1先将grid latent分散到粒子，再在particle上解码速度残差；
- Model2直接在grid上解码$2\times2$ affine矩阵，并将一阶速度残差分散到粒子。

两个模型都以原始PIC G2P速度为residual connection的基线，网络只预测PIC丢失的局部速度信息。训练每个样本只执行一次learned G2P，不执行learned P2G、pressure solve、粒子位置推进或多步rollout。

---

## 2. 周期域、网格与粒子点集

计算域与Phase 1保持一致：

$$
\Omega=[0,1)^2.
$$

训练和测试网格分辨率分别为

$$
\mathcal N_{\mathrm{train}}=\{32,40,48,56,64,72\},
$$

$$
\mathcal N_{\mathrm{test}}=\{44,52,60,72\}.
$$

对于$i\times i$网格，网格尺寸和中心坐标为

$$
h=\frac1i,
$$

$$
r_g=\left((g_x+\tfrac12)h,(g_y+\tfrac12)h\right).
$$

每个样本使用

$$
N_p=4i^2
$$

个粒子，参考密度为$\rho_0=1$，单粒子质量为

$$
m_p=\frac{\rho_0}{4i^2}.
$$

粒子点集、周期整体平移和4样本batch的生成方式与Phase 1一致。所有位移均使用周期最短距离。

---

## 3. Fourier训练数据与teacher target

Fourier mode范围、振幅、相位以及$u_0=1$的RMS归一化方式与Phase 1完全一致。

对每个样本，直接在当前student网格中心评价解析Fourier速度，作为Phase 2的当前网格速度：

$$
u_g=u^{\mathrm{exact}}(r_g).
$$

在粒子位置评价同一个解析速度场，作为G2P teacher target：

$$
v_p^T=u^{\mathrm{exact}}(r_p).
$$

这样的数据方向是Phase 1的对偶：Phase 1从解析粒子速度学习网格速度，Phase 2从解析网格速度学习粒子速度。Phase 2不读取Phase 1 checkpoint，避免将Phase 1的模型误差混入当前的G2P比较。

---

## 4. PIC G2P→P2G roundtrip特征

首先由粒子位置构造网格质量和密度：

$$
m_g=\sum_pm_pw_{gp},
$$

$$
\rho_g=\frac{m_g}{h^2}.
$$

对当前网格速度$u_g$执行一次标准center-grid PIC G2P：

$$
v_p^{PIC}=
\frac{\sum_gw_{gp}u_g}
{\sum_gw_{gp}+\epsilon}.
$$

随后立即将$v_p^{PIC}$以标准PIC P2G scatter回网格：

$$
q_g^{rt}=\sum_pm_pw_{gp}v_p^{PIC},
$$

$$
u_g^{rt}=\frac{q_g^{rt}}{m_g+\epsilon}.
$$

定义无量纲roundtrip速度误差

$$
e_g=\frac{u_g-u_g^{rt}}{u_0}\in\mathbb R^2.
$$

$e_g$表示当前网格速度经过粒子采样和重新混合后丢失的局部结构。这个roundtrip只用于构造网络输入，不覆盖$u_g$，也不使用$v_p^{PIC}$更新粒子状态。

---

## 5. Grid encoder

网格速度的一阶梯度直接由当前center-grid速度使用周期中心差分计算：

$$
\partial_xu_g=\frac{u_{g+(1,0)}-u_{g-(1,0)}}{2h},
$$

$$
\partial_yu_g=\frac{u_{g+(0,1)}-u_{g-(0,1)}}{2h}.
$$

这样训练和未来模拟推理使用完全相同的可观测量，不向网络额外提供解析Fourier导数。

grid encoder的9维无量纲输入为

$$
x_g=\left[
\frac{u_g}{u_0},
e_g,
\frac{\rho_g-\rho_0}{\rho_0},
\frac{h}{u_0}\nabla u_g
\right]\in\mathbb R^9.
$$

| 特征 | 维度 | 含义 |
| --- | ---: | --- |
| $u_g/u_0$ | 2 | 当前网格速度 |
| $e_g$ | 2 | G2P→P2G roundtrip速度误差 |
| $(\rho_g-\rho_0)/\rho_0$ | 1 | 局部相对密度误差 |
| $(h/u_0)\nabla u_g$ | 4 | 归一化速度一阶梯度 |

速度梯度在特征向量中按
$[\partial_xu_x,\partial_yu_x,\partial_xu_y,\partial_yu_y]$的顺序展平。

网络结构为

$$
9\rightarrow32\rightarrow16.
$$

隐藏层使用SiLU，输出记为

$$
z_g\in\mathbb R^{16}.
$$

---

## 6. Grid neighbour encoder

对每个网格$g$，只考虑Moore neighbourhood中除自身以外的8个周期近邻：

$$
\mathcal N_8(g)=
\{g+(d_x,d_y)\mid d_x,d_y\in\{-1,0,1\},(d_x,d_y)\neq(0,0)\}.
$$

对每条有向边$(g,j)$，grid neighbour encoder输入7维无量纲特征：

$$
x_{gj}=\left[
\frac{r_g-r_j}{h},
\frac{u_g-u_j}{u_0},
\frac{\rho_g-\rho_j}{\rho_0},
e_g-e_j
\right]\in\mathbb R^7.
$$

各项维度为$2+2+1+2=7$。其中最后一项是相对roundtrip速度误差，而不是额外的标量密度特征。

网络结构为

$$
7\rightarrow32\rightarrow16,
$$

得到

$$
\zeta_{gj}\in\mathbb R^{16}.
$$

根据二次spline核对固定8个近邻加权：

$$
w_{gj}=B\left(\frac{r_{g,x}-r_{j,x}}h\right)
\cdot B\left(\frac{r_{g,y}-r_{j,y}}h\right),
$$

$$
\zeta_g=
\frac{\sum_{j\in\mathcal N_8(g)}w_{gj}\zeta_{gj}}
{\sum_{j\in\mathcal N_8(g)}w_{gj}+\epsilon}.
$$

其中$B$与PIC G2P/P2G使用同一个一维二次spline核。因此水平和竖直近邻的权重大于对角近邻，不使用等权平均。实现时在同一个Warp kernel中完成8个近邻的encoder forward和spline加权gather，不物化$8N_g\times16$的edge latent数组。

---

## 7. 公共G2P基线

两个模型共享第4节定义的原始PIC粒子速度

$$
v_p^{PIC}=
\frac{\sum_gw_{gp}u_g}
{\sum_gw_{gp}+\epsilon}.
$$

下文的“grid-to-particle分散”表示对每个粒子使用与PIC G2P相同的二次spline权重聚合邻近网格量。两个模型均只向$v_p^{PIC}$添加网络预测的残差，不直接重写PIC速度。

---

## 8. Model1：particle velocity correction

将两个16维grid latent分别分散到粒子：

$$
z_p^G=
\frac{\sum_gw_{gp}z_g}
{\sum_gw_{gp}+\epsilon},
$$

$$
\zeta_p^G=
\frac{\sum_gw_{gp}\zeta_g}
{\sum_gw_{gp}+\epsilon}.
$$

particle decoder输入为

$$
h_p=[z_p^G,\zeta_p^G]\in\mathbb R^{32}.
$$

网络结构为

$$
32\rightarrow32\rightarrow32\rightarrow2.
$$

最后一层零初始化，并输出有界的原始速度残差：

$$
\delta v_p^{raw}=u_0\tanh(D_p(h_p)).
$$

为保持总线性动量，移除原始速度残差的质量加权平均值：

$$
\overline{\delta v}=
\frac{\sum_pm_p\delta v_p^{raw}}
{\sum_pm_p+\epsilon},
$$

$$
\delta v_p=\delta v_p^{raw}-\overline{\delta v}.
$$

Model1输出为

$$
v_p^{M1}=v_p^{PIC}+\delta v_p.
$$

因为原始PIC G2P在使用同一组$m_g$和$w_{gp}$时保持总线性动量，而$\sum_pm_p\delta v_p=0$，所以Model1不改变网格传递给粒子的总动量。

---

## 9. Model2：grid affine correction

每个网格组成32维decoder输入：

$$
h_g=[z_g,\zeta_g]\in\mathbb R^{32}.
$$

grid decoder结构为

$$
32\rightarrow32\rightarrow32\rightarrow4.
$$

最后一层零初始化，4维输出构成$2\times2$ affine矩阵：

$$
B_g=2\frac{u_0}{h}
\begin{bmatrix}
\tanh(D_g(h_g)_0)&\tanh(D_g(h_g)_1)\\
\tanh(D_g(h_g)_2)&\tanh(D_g(h_g)_3)
\end{bmatrix}.
$$

将affine产生的一阶速度残差分散到粒子：

$$
\delta v_p^{raw}=
\frac{
\sum_gw_{gp}B_g(r_p-r_g)
}{
\sum_gw_{gp}+\epsilon
}.
$$

$r_p-r_g$使用周期最短位移。不规则粒子分布下，上式的affine残差不会自动满足全局零动量，因此使用与Model1相同的投影：

$$
\delta v_p=\delta v_p^{raw}
-\frac{\sum_qm_q\delta v_q^{raw}}
{\sum_qm_q+\epsilon}.
$$

Model2通过residual connection得到

$$
v_p^{M2}=v_p^{PIC}+\delta v_p.
$$

Model2只使用网格上的一阶affine矩阵，不再使用particle decoder，也不另外预测grid velocity correction。因此Model1和Model2分别直接比较“粒子层速度残差”与“网格层一阶affine残差”两种解码位置。

---

## 10. Loss

训练loss只使用质量加权粒子速度误差：

$$
\mathcal L_b^M=
\frac{1}{M_bu_0^2}
\sum_pm_p
\left\|v_p^M-v_p^T\right\|_2^2,
$$

其中

$$
M_b=\sum_pm_p=1.
$$

batch loss为4个样本的平均：

$$
\mathcal L^M=\frac14\sum_{b=1}^4\mathcal L_b^M.
$$

训练loss不包含affine teacher监督、网格速度误差、多步rollout loss或Phase 1模型误差。

---

## 11. 训练流程

每次update：

1. 使用独立resolution RNG从$\mathcal N_{\mathrm{train}}$选择一个网格分辨率；
2. 为4个样本分别选择粒子点集并施加随机周期平移；
3. 按Phase 1的Fourier训练分布生成4个解析速度场；
4. 直接评价当前网格速度$u_g$和粒子teacher target $v_p^T$；
5. 在Tape外计算网格质量、密度、PIC G2P→P2G roundtrip、速度梯度和所有网络输入；
6. 在Tape内执行grid encoder、grid neighbour encoder和所选模型的一次learned G2P；
7. 计算质量加权粒子速度loss并反向传播；
8. 执行一次AdamW update。

默认配置与Phase 1对齐：

```text
batch_size=4
max_updates=10000
learning_rate=0.001
weight_decay=1e-5
gradient_clip=1.0
device=cuda:0
```

Phase 2 checkpoint写入独立目录：

```text
outputs/phase2/checkpoints/
```

Model1和Model2各自使用独立参数与checkpoint，不在两个模型之间共享encoder权重。“共享encoder”只表示两个模型采用相同的encoder结构和输入定义。

---

## 12. 测试

测试数据数量、确定性随机种子、IID/Fourier OOD划分和$44,52,60,72$的分辨率循环与Phase 1一致。其中$44$、$52$和$60$在训练中从未出现。

主误差与训练一致，为质量加权粒子速度误差。同时报告以下诊断量，但不将它们加入当前训练loss：

- 原始PIC G2P粒子速度误差；
- learned G2P相对PIC的误差改善率；
- 总线性动量误差；
- 粒子速度均方根和最大值误差；
- 将预测粒子速度再P2G后的grid reconstruction error；
- 每种分辨率的最小网格质量。

这些诊断量用于区分“粒子速度误差下降”和“局部速度结构真正恢复”。当Phase 2单步对比完成后，再将选定的G2P模型与Phase 1的P2G模型组合进入后续rollout阶段；当前Phase 2不在训练中组合两者。
