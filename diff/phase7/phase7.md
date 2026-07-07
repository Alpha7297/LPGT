# Phase 7：短期rollout下的Phase1/Phase2 checkpoint训练

## 1. 目标

Phase 7的目标是在短期闭环rollout中继续训练并选择Phase 1和Phase 2的最优checkpoint，而不是重新定义Phase 1或Phase 2的单步任务。

当前起点固定为：

| transfer | 模型 | 初始checkpoint | 作用 |
| --- | --- | --- | --- |
| Learned P2G | Phase 1 Model1 | `outputs/phase1_new/checkpoints/model1_19400.npz` | 从粒子状态生成center-grid速度 |
| Learned G2P | Phase 2 Model1 | `outputs/phase2/checkpoints/model1_8000.npz` | 从center-grid速度生成粒子速度 |

Phase 1和Phase 2原始训练只监督一次P2G或一次G2P，因此它们在Phase 6的长期rollout中可能只学到单步roundtrip修正，而没有学到误差反复进入自身输入后的稳定性。Phase 7专门处理这个问题：把Learned P2G和Learned G2P串成短时间闭环，在$K$步内反向传播，优化二者在真实模拟循环中的组合行为。

---

## 2. 不改变的边界

Phase 7不改变以下约束：

- 使用center-grid速度，不切换到staggered grid；
- 保留Phase 1 Model1和Phase 2 Model1的网络结构；
- 保留二次B-spline transfer核和周期边界；
- 保留每个$i\times i$网格$4i^2$个粒子的点集约定；
- Phase 1/Phase 2的原始文档仍表示单步监督任务，Phase 7只在新目录中定义rollout微调。

Phase 7可以改变的是训练目标和数据来源：不再只用解析Fourier场的一次transfer误差选checkpoint，而是用teacher轨迹和守恒诊断选择能在短期rollout中稳定工作的checkpoint。

---

## 3. Teacher数据

训练teacher应使用细网格APIC模拟，而不是只使用解析Green-Taylor场。

令student网格分辨率为$n$，细网格teacher分辨率为$n_T$。Phase 7固定使用

$$
s=5,\qquad n_T=5n.
$$

teacher在细网格上执行APIC加pressure solve和粘性更新，得到每一步细网格速度、密度和粒子状态：

$$
\mathcal T_k=
\left(
x_{p,k}^{T},
v_{p,k}^{T},
u_{g_T,k}^{T},
\rho_{g_T,k}^{T}
\right).
$$

student只读取从teacher轨迹下采样后的粗网格目标。若粗网格cell $g$覆盖的细网格集合为$\mathcal C(g)$，则粗网格质量、动量、速度和密度目标定义为：

$$
m_{g,k}^{T,c}
=
\sum_{j\in\mathcal C(g)}m_{j,k}^{T},
$$

$$
q_{g,k}^{T,c}
=
\sum_{j\in\mathcal C(g)}m_{j,k}^{T}u_{j,k}^{T},
$$

$$
u_{g,k}^{T,c}
=
\frac{q_{g,k}^{T,c}}
{m_{g,k}^{T,c}+\epsilon},
$$

$$
\rho_{g,k}^{T,c}
=
\frac{m_{g,k}^{T,c}}{h^2}.
$$

粒子速度target使用teacher速度场在student粒子位置插值：

$$
v_{p,k}^{T,c}
=
\frac{\sum_{j}w_{jp}^{T}u_{j,k}^{T}}
{\sum_{j}w_{jp}^{T}+\epsilon},
$$

其中$w_{jp}^{T}$是细网格APIC/PIC插值使用的同一类B-spline权重。

Green-Taylor场只作为解析benchmark保留，用于检查振幅衰减、残差和密度误差；它不应作为Phase 7的主要训练teacher。

---

## 4. Student rollout

设Phase 1参数为$\theta_P$，Phase 2参数为$\theta_G$。在第$k$步，student状态为

$$
S_k=
\left(
x_{p,k},
v_{p,k},
u_{g,k},
\rho_{g,k}
\right).
$$

一次Learned P2G写为

$$
\widehat u_{g,k}
=
\mathrm{P2G}_{\theta_P}
\left(x_{p,k},v_{p,k}\right).
$$

随后执行与Phase 6一致的grid物理更新，包括粘性和pressure projection：

$$
u_{g,k+1}
=
\Phi_{\Delta t}
\left(\widehat u_{g,k},\rho_{g,k}\right).
$$

一次Learned G2P写为

$$
v_{p,k+1}
=
\mathrm{G2P}_{\theta_G}
\left(x_{p,k},u_{g,k+1}\right).
$$

粒子位置推进为

$$
x_{p,k+1}
=
\left(x_{p,k}+\Delta t\,v_{p,k+1}\right)\bmod1.
$$

连续展开$K$步得到短期rollout：

$$
S_0
\xrightarrow{\theta_P,\theta_G}
S_1
\xrightarrow{\theta_P,\theta_G}
\cdots
\xrightarrow{\theta_P,\theta_G}
S_K.
$$

Phase 7训练的关键是损失函数对$S_1,\ldots,S_K$同时约束，而不是只约束$S_1$。

---

## 5. Pressure solve的隐式反向传播

Phase 7不把CG迭代展开进`wp.Tape`。压力方程在前向中仍使用CG求解，但反向使用隐式求导。

一般线性系统写为

$$
A(\lambda)x(\lambda)=b(\lambda).
$$

两边对参数$\lambda$求导：

$$
\frac{\partial A}{\partial\lambda}x
+A\frac{\partial x}{\partial\lambda}
=
\frac{\partial b}{\partial\lambda}.
$$

因此

$$
A\frac{\partial x}{\partial\lambda}
=
\frac{\partial b}{\partial\lambda}
-\frac{\partial A}{\partial\lambda}x.
$$

若只需要反向传播梯度，令

$$
g_x=\frac{\partial\mathcal L}{\partial x},
$$

先解伴随方程

$$
A^Ty=g_x.
$$

则参数梯度为

$$
\frac{\partial\mathcal L}{\partial\lambda}
=
y^T
\left(
\frac{\partial b}{\partial\lambda}
-\frac{\partial A}{\partial\lambda}x
\right).
$$

对于本阶段的周期Poisson压力方程，$A$由固定center-grid Laplacian和pressure anchor决定，不依赖网络参数，因此

$$
\frac{\partial A}{\partial\lambda}=0.
$$

前向解一次

$$
Ap=r,
$$

反向再解一次

$$
A^Ty=g_p.
$$

周期Poisson矩阵对称，所以实际实现中为

$$
Ay=g_p.
$$

这意味着每个pressure projection只需要一次前向CG和一次反向CG，不需要保存Jacobi或CG每一步迭代状态，显存不随pressure迭代数线性增长。

在速度投影

$$
u'=u-\frac{\Delta t}{\rho_0}\nabla p
$$

中，若loss给出$g_{u'}=\partial\mathcal L/\partial u'$，则压力变量的伴随右端为

$$
g_p
=
\frac{\Delta t}{\rho_0}\nabla\cdot g_{u'}.
$$

解出$y$后，投影前速度的梯度为

$$
g_u
=
g_{u'}
+\frac{h^2\rho_0}{\Delta t}\nabla y.
$$

显式粘性更新

$$
u^{vis}=u+\Delta t\,\mu\nabla^2u
$$

使用同一个对称Laplacian反传：

$$
g_u^{before}
=
g_u^{vis}
+\Delta t\,\mu\nabla^2g_u^{vis}.
$$

因此Phase 7的训练路径为：P2G网络在Tape中生成投影前速度，pressure forward不进入Tape，loss对投影后速度求梯度，再通过一次adjoint CG和粘性adjoint把梯度手动传回P2G输出。

---

## 6. 短期rollout损失

当前前期训练只使用速度L2项，密度误差和散度误差只写入日志诊断，不参与loss和反向传播。这样先验证Learned P2G/G2P在短rollout中能否维持速度场的主模态和振幅，再考虑逐步加入结构约束。

$$
\mathcal L
=
\sum_{k=1}^{K}
\left(
\lambda_u\mathcal L_{u,k}
+\lambda_v\mathcal L_{v,k}
+\lambda_\rho\mathcal L_{\rho,k}
+\lambda_{\nabla\cdot u}\mathcal L_{\nabla\cdot u,k}
\right).
$$

当前代码设置为

$$
\lambda_u=1,\qquad
\lambda_v=1,\qquad
\lambda_\rho=0,\qquad
\lambda_{\nabla\cdot u}=0.
$$

网格速度误差为

$$
\mathcal L_{u,k}
=
\frac{
\sum_g m_{g,k}^{T,c}
\left\|u_{g,k}-u_{g,k}^{T,c}\right\|_2^2
}{
\sum_g m_{g,k}^{T,c}
\left\|u_{g,k}^{T,c}\right\|_2^2+\epsilon
}.
$$

粒子速度误差为

$$
\mathcal L_{v,k}
=
\frac{
\sum_p m_p
\left\|v_{p,k}-v_{p,k}^{T,c}\right\|_2^2
}{
\sum_p m_p
\left\|v_{p,k}^{T,c}\right\|_2^2+\epsilon
}.
$$

密度误差为

$$
\mathcal L_{\rho,k}
=
\frac{
\sum_g
\left(\rho_{g,k}-\rho_{g,k}^{T,c}\right)^2
}{
\sum_g
\left(\rho_{g,k}^{T,c}-\rho_0\right)^2+\epsilon
}.
$$

散度惩罚为

$$
\mathcal L_{\nabla\cdot u,k}
=
h^2\sum_g
\left(\nabla\cdot u_{g,k}\right)^2.
$$

其中$\mathcal L_u$和$\mathcal L_v$是当前训练监督项。$\mathcal L_\rho$和$\mathcal L_{\nabla\cdot u}$暂时只作为诊断项记录；若速度主模态已经稳定，再重新评估是否以较小权重加入。总动量和动能只作为评估诊断记录，不进入训练loss。

---

## 7. 训练策略

Phase 7采用短rollout curriculum：

$$
K\in\{2,4,8,16\}.
$$

训练从$K=2$开始，只有当验证集上的短期rollout误差不再恶化时，才增加到更长的$K$。每个$K$阶段保存独立checkpoint，避免长rollout一开始就把Phase 1/Phase 2已经学到的单步精度冲掉。

参数更新分三段：

1. 固定$\theta_G$，只微调$\theta_P$，让P2G先适应rollout中的粒子速度分布；
2. 固定$\theta_P$，只微调$\theta_G$，让G2P适应更新后的grid速度分布；
3. 同时训练$\theta_P$和$\theta_G$，用完整短rollout损失选择最终checkpoint对。

第1段和第2段用于定位误差主要来自P2G还是G2P；第3段才是最终模型。若任一单独微调阶段使验证rollout显著恶化，应回退到该阶段开始时的checkpoint。

---

## 8. 数据划分

训练分辨率沿用Phase 1/Phase 2的集合：

$$
\mathcal N_{\mathrm{train}}
=
\{32,40,48,56,64,72\}.
$$

验证和测试必须包含未见分辨率：

$$
\mathcal N_{\mathrm{test}}
=
\{44,52,60,72\}.
$$

teacher初始条件应覆盖多种Fourier流场，而不是只覆盖单一Green-Taylor模态。设流函数为

$$
\psi(r)
=
\gamma\sum_{l=1}^{M}
a_l\cos(2\pi k_l\cdot r+\phi_l),
$$

则初始速度为

$$
u(r,0)
=
\left(
\frac{\partial\psi}{\partial y},
-\frac{\partial\psi}{\partial x}
\right).
$$

Fourier IID和Fourier OOD的mode范围可以沿用Phase 1/Phase 2设置。Green-Taylor初始场作为单独测试集：

$$
u(r,0)
=
u_0
\left(
\sin(2\pi x)\cos(2\pi y),
-\cos(2\pi x)\sin(2\pi y)
\right).
$$

---

## 9. 评估指标

### 9.1 Teacher rollout误差

对每个验证样本记录所有时间步的

$$
\mathcal L_{u,k},\quad
\mathcal L_{v,k},\quad
\mathcal L_{\rho,k},\quad
\mathcal L_{\nabla\cdot u,k}.
$$

同时记录但不加入loss的诊断量为总动量和动能：

$$
P_k=\sum_gm_{g,k}u_{g,k},
$$

$$
E_k=\frac12\sum_gm_{g,k}\left\|u_{g,k}\right\|_2^2.
$$

checkpoint选择使用加权验证分数：

$$
\mathcal S(\theta_P,\theta_G)
=
\frac1{|\mathcal D_{\mathrm{val}}|}
\sum_{d\in\mathcal D_{\mathrm{val}}}
\sum_{k=1}^{K_{\mathrm{val}}}
\alpha_k
\left(
\mathcal L_{u,k}
+\mathcal L_{v,k}
+\eta_\rho\mathcal L_{\rho,k}
+\eta_{\nabla\cdot u}\mathcal L_{\nabla\cdot u,k}
\right),
$$

其中$\alpha_k$可以随时间增加，使后几步误差在选择checkpoint时权重更高。

### 9.2 Green-Taylor解析指标

对Green-Taylor benchmark，解析速度写为

$$
u^{exact}(r,t)
=
A^{exact}(t)v_0(r),
$$

$$
A^{exact}(t)
=
u_0\exp(-8\pi^2\mu t),
$$

$$
v_0(r)
=
\left(
\sin(2\pi x)\cos(2\pi y),
-\cos(2\pi x)\sin(2\pi y)
\right).
$$

实验振幅为

$$
A^{sim}(t)
=
\frac{\sum_g v_0(r_g)\cdot u_g(t)}
{\sum_g v_0(r_g)\cdot v_0(r_g)+\epsilon}.
$$

振幅L2误差为

$$
E_A(t)
=
\left|A^{sim}(t)-A^{exact}(t)\right|.
$$

速度L2误差为

$$
E_u(t)
=
\sqrt{
\frac{
\sum_g\left\|u_g(t)-u^{exact}(r_g,t)\right\|_2^2
}{
\sum_g\left\|u^{exact}(r_g,t)\right\|_2^2+\epsilon
}
}.
$$

密度L2误差为

$$
E_\rho(t)
=
\sqrt{
\frac1{N_g}
\sum_g
\left(
\frac{\rho_g(t)-\rho_0}{\rho_0}
\right)^2
}.
$$

残差表示实验流场中除解析模态外混入的其他流场成分：

$$
R(t)
=
\sqrt{
\frac{
\sum_g
\left\|u_g(t)-A^{sim}(t)v_0(r_g)\right\|_2^2
}{
\sum_g
\left\|A^{sim}(t)v_0(r_g)\right\|_2^2+\epsilon
}
}.
$$

---

## 10. 输出文件

Phase 7应输出：

| 文件或目录 | 内容 |
| --- | --- |
| `outputs/phase7/checkpoints/` | rollout微调后的Phase 1和Phase 2 checkpoint |
| `outputs/phase7/eval_results.json` | validation和test的逐分辨率、逐时间步指标 |
| `outputs/phase7/rollout_metrics.csv` | 空格分割的主指标曲线 |
| `outputs/phase7/teacher/` | 可复用的细网格APIC teacher轨迹缓存 |
| `diff/phase7/eval.md` | 最终checkpoint选择和失败案例分析 |

checkpoint命名应明确区分原始单步checkpoint和Phase 7微调checkpoint，例如：

```text
phase1_model1_19400_rollout_K8_update_1200.npz
phase2_model1_8000_rollout_K8_update_1200.npz
```

---

## 11. 成功标准

Phase 7的最低成功标准是：

1. 在$K_{\mathrm{val}}$步teacher validation上，Learned PG的速度误差和密度误差低于原始Phase 1 Model1@19400加Phase 2 Model1@8000组合；
2. 在未见分辨率$44,52,60$上不出现明显更差的rollout漂移；
3. Green-Taylor benchmark中振幅误差$E_A$和残差$R$相对Phase 6 Learned PG结果下降；
4. 散度和密度指标没有通过牺牲物理结构来换取短期速度拟合，并额外报告总动量与动能诊断曲线；
5. 如果短rollout训练仍然无法稳定超过若干步，应在`eval.md`中明确记录失败模式，再考虑recurrent latent或attention模型。

因此，Phase 7的判断标准不是单步L2误差是否最低，而是短时间闭环后模型是否仍保持速度、密度和基本守恒量的合理结构。
