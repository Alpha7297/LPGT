# Phase 3：已训练Transfer模型的Roundtrip评估

## 1. 目标

Phase 3只评估已经训练完成的Learned P2G和Learned G2P，不再训练网络，也不修改Phase 1或Phase 2参数。

本阶段在IID和Fourier OOD数据上比较以下四种transfer方法：

- PIC；
- APIC；
- 二阶PolyPIC；
- Learned PG：固定使用Phase 1 Model1作为Learned P2G，使用Phase 2 Model1作为Learned G2P。

Phase 3文件与方法的固定映射为：

| 文件 | 方法 | kernel接口 |
| --- | --- | --- |
| `model1.py` | PIC | `P2G`、`normalize_P2G`、`G2P` |
| `model2.py` | APIC | `P2G`、`normalize_P2G`、`G2P` |
| `model3.py` | 二阶PolyPIC | `P2G`、`normalize_P2G`、`G2P` |
| `model4.py` | Learned PG | `P2G`、`G2P`及P2G/G2P correction kernel |

`model4.py`不复制神经网络encoder或MLP。Phase 1 Model1和Phase 2 Model1负责生成冻结decoder的raw correction，`model4.py`只负责PIC基线transfer、tanh缩放、质量加权零均值投影和最终速度写回。

每个样本只在初始grid center上给定解析精确速度。所有方法从完全相同的grid速度、粒子位置和粒子质量出发，统一执行

$$
u_g^0
\xrightarrow{\mathrm{G2P}}
v_p^1
\xrightarrow{\mathrm{P2G}}
u_g^1
\xrightarrow{\mathrm{G2P}}
v_p^2.
$$

分别在第一次G2P、P2G和第二次G2P之后计算三个误差指标。粒子位置在整个测试中保持不变，不执行时间推进、受力、pressure solve、碰撞或其他grid solver。

Phase 3是纯推理评估：不创建`wp.Tape`，不调用`backward()`，不更新参数，也不跨样本或跨transfer积累梯度。

---

## 2. 固定Learned PG模型

Learned PG只使用以下一组模型，不测试其他Phase 1/Phase 2组合：

| transfer | 模型 | checkpoint | 作用 |
| --- | --- | --- | --- |
| Learned P2G | Phase 1 Model1 | `outputs/phase1_new/checkpoints/model1_10000.npz` | 由粒子状态生成grid center速度 |
| Learned G2P | Phase 2 Model1 | `outputs/phase2/checkpoints/model1_8000.npz` | 由grid center速度生成粒子速度 |

两个checkpoint在Phase 3中全部冻结。Phase 1与Phase 2各自的encoder和decoder都从对应checkpoint恢复，不能只加载decoder，也不能在Phase 3中继续优化。

为了避免计数歧义，Learned P2G和Learned G2P内部用于构造feature的普通PIC diagnostic roundtrip不计入第1节的三次外部transfer。三个指标只记录模型最终输出的$v_p^1$、$u_g^1$和$v_p^2$。

---

## 3. IID与OOD测试数据

### 3.1 公共设置

计算域为二维单位周期域

$$
\Omega=[0,1)^2.
$$

测试分辨率为

$$
\mathcal N_{test}=\{32,40,44,48,52,56,60,64,72\}.
$$

每个$i\times i$网格使用

$$
N_p=4i^2
$$

个粒子。每个样本从对应分辨率的16个周期抖动点集中选择一个，并施加整体周期平移

$$
r_p=(\widetilde r_p+\tau)\bmod1,
\qquad\tau\sim U([0,1)^2).
$$

参考密度为$\rho_0=1$，粒子质量为

$$
m_p=\frac{\rho_0}{4i^2}.
$$

IID和Fourier OOD各使用288个确定性样本，`TEST_SEED=2`，九种分辨率循环出现，每种分辨率各32个样本。

### 3.2 Fourier速度场

每个样本包含8个Fourier mode。流函数与解析速度为

$$
\psi(r)=\gamma\sum_{l=1}^{8}a_l
\cos(2\pi k_l\cdot r+\phi_l),
$$

$$
u^{exact}(r)=
\left(\frac{\partial\psi}{\partial y},
-\frac{\partial\psi}{\partial x}\right).
$$

振幅和相位为

$$
a_l=\frac{\xi_l}{2\pi|k_l|^2},\qquad
\xi_l\sim U[0.5,1],\qquad
\phi_l\sim U[0,2\pi).
$$

$\gamma$通过固定$256\times256$解析网格将速度RMS归一化到$u_0=1$。

| 数据集 | 低频mode | 高频mode | grid | 样本数 |
| --- | --- | --- | --- | ---: |
| IID | 从$1\leq|k|\leq4$无放回采样4个 | 从$5\leq|k|\leq16$无放回采样4个 | $32,40,44,48,52,56,60,64,72$ | 288 |
| Fourier OOD | 从$1\leq|k|\leq4$无放回采样4个 | 从$17\leq|k|\leq20$无放回采样4个 | $32,40,44,48,52,56,60,64,72$ | 288 |

`IID`只表示Fourier mode分布与训练一致。$\{32,40,48,56,64,72\}$是训练中出现过的grid分辨率，$\{44,52,60\}$是训练中未见的grid分辨率。IID和Fourier OOD都同时覆盖已见分辨率与未见分辨率，结果必须保留逐分辨率数据，不能只用九种分辨率的总平均掩盖两组差异。

### 3.3 精确初始grid状态与reference

每个样本只初始化grid center速度

$$
u_g^0=u^{exact}(r_g).
$$

初始状态不向任何方法提供解析粒子速度、APIC affine矩阵或PolyPIC多项式系数。各方法必须通过自己的第一次G2P从$u_g^0$生成完整粒子状态。

解析粒子速度

$$
v_p^T=u^{exact}(r_p)
$$

只作为指标1和指标3的reference，不能作为transfer输入。由于粒子位置和解析场都不推进，第二次G2P仍与同一个$v_p^T$比较。指标2始终与初始精确grid速度$u_g^0$比较。

---

## 4. 公共Transfer约束

为了只比较transfer方法，PIC、APIC、二阶PolyPIC和Learned PG必须共享：

- 相同的center-grid位置$r_g$；
- 相同的粒子位置$r_p$、粒子质量$m_p$和grid质量$m_g$；
- 相同的周期最短位移；
- 相同的二次B-spline插值核与$3\times3$支持域；
- 相同的float32 transfer状态；
- 相同的解析reference和样本顺序。

误差统计在CPU上使用float64累加。所有方法都不得在两次G2P之间推进粒子位置，也不得插入速度更新或物理求解器。

APIC和PolyPIC也使用center grid。不能直接把staggered-grid APIC结果与center-grid PIC、PolyPIC或Learned PG比较，否则误差会同时包含grid布局差异。

---

## 5. 四种方法的Transfer定义

### 5.1 PIC

第一次G2P使用标准PIC插值：

$$
v_p^1=
\frac{\sum_gw_{gp}u_g^0}
{\sum_gw_{gp}+\epsilon}.
$$

随后执行标准PIC P2G：

$$
q_g^1=\sum_pm_pw_{gp}v_p^1,
$$

$$
u_g^1=\frac{q_g^1}{m_g+\epsilon}.
$$

最后对$u_g^1$再次执行标准PIC G2P得到$v_p^2$。

### 5.2 APIC

第一次G2P同时从$u_g^0$得到粒子平移速度$v_p^1$和一阶affine矩阵$C_p^1$。令$d_{gp}=r_g-r_p$为周期最短位移，

$$
D_p=\sum_gw_{gp}d_{gp}d_{gp}^T,
$$

$$
C_p^1=
\left(\sum_gw_{gp}(u_g^0-v_p^1)d_{gp}^T\right)
(D_p+\epsilon I)^{-1}.
$$

APIC P2G使用自己的affine状态：

$$
q_g^1=\sum_pm_pw_{gp}
\left(v_p^1+C_p^1d_{gp}\right),
$$

$$
u_g^1=\frac{q_g^1}{m_g+\epsilon}.
$$

第二次APIC G2P从$u_g^1$重新计算$v_p^2$和$C_p^2$。指标只比较$v_p^1$、$u_g^1$和$v_p^2$的速度误差，不为affine矩阵设置额外监督指标。

### 5.3 二阶PolyPIC

二阶PolyPIC在每个粒子附近使用归一化局部坐标

$$
\eta_{gp}=\frac{r_g-r_p}{h}
$$

和完整二阶基

$$
\Phi(\eta)=
[1,\eta_x,\eta_y,\eta_x^2,\eta_x\eta_y,\eta_y^2]^T.
$$

第一次G2P使用二次B-spline权重，对两个速度分量分别执行局部加权投影。定义局部矩矩阵和右端项

$$
M_p=\sum_gw_{gp}\Phi(\eta_{gp})\Phi(\eta_{gp})^T,
$$

$$
R_p=\sum_gw_{gp}u_g^0\Phi(\eta_{gp})^T.
$$

二阶多项式系数通过完整$6\times6$矩矩阵求解：

$$
A_p^1=R_pM_p^{+},
$$

其中$M_p^{+}$表示使用稳定对称求解或带相对奇异值截断的伪逆，不能把$M_p$近似成对角矩阵。粒子位置处的多项式值作为$v_p^1$：

$$
v_p^1=A_p^1\Phi(0).
$$

P2G在每个grid位置评价粒子多项式：

$$
q_g^1=\sum_pm_pw_{gp}A_p^1\Phi(\eta_{gp}),
$$

$$
u_g^1=\frac{q_g^1}{m_g+\epsilon}.
$$

第二次PolyPIC G2P从$u_g^1$重新计算$A_p^2$和$v_p^2$。G2P与P2G必须使用完全相同的局部坐标、基顺序、矩矩阵求解规则和周期位移。

#### 二次B-spline能否重建二阶PolyPIC

结论是：可以支持二阶PolyPIC，但二次B-spline核本身不自动保证二阶精确重建。

二维完整二阶基有6项，而二次B-spline的张量积支持域通常包含$3\times3=9$个grid采样点。当$M_p$满秩时，这9个采样点足以通过完整加权投影恢复6个二阶系数。若输入速度场本身是局部二阶多项式，并且使用未被固定正则项扰动的满秩求解，则G2P可以恢复其二阶系数；随后所有粒子在grid位置评价同一个二阶多项式，归一化P2G也能重建对应grid速度。

但以下两点必须区分：

1. 普通B-spline加权平均只满足partition of unity和一阶矩条件，不能仅因为核是“二次”就宣称它会自动重建二次速度场；二阶重建来自$M_p$的完整局部投影；
2. 当粒子接近特殊半格偏移时，$3\times3$支持域边缘的一些权重可能为零或非常小，$M_p$可能退化或病态。此时必须使用有秩判定的稳定伪逆，并记录退化情况，不能静默使用不稳定的直接逆。

因此Phase 3保留二次B-spline作为四种方法的公共核，但在正式Fourier测试前，二阶PolyPIC必须先通过常数、一次和二次解析多项式重建检查。检查应覆盖随机subcell offset以及整数格、半格附近的特殊offset，并记录$M_p$的最小奇异值、条件数、数值秩和最大重建误差。只有二次mode在非退化位置达到float32数值精度，结果表中才能将该方法标记为`PolyPIC-2`。

### 5.4 Learned PG

Learned PG固定执行：

1. 使用Phase 2 Model1@8000对精确grid速度$u_g^0$执行Learned G2P，得到$v_p^1$；
2. 使用Phase 1 Model1@10000对$v_p^1$执行Learned P2G，得到$u_g^1$；
3. 再次使用同一个Phase 2 Model1@8000对$u_g^1$执行Learned G2P，得到$v_p^2$。

即

$$
u_g^0
\xrightarrow{\mathrm{Phase\ 2\ Model1}}
v_p^1
\xrightarrow{\mathrm{Phase\ 1\ Model1}}
u_g^1
\xrightarrow{\mathrm{Phase\ 2\ Model1}}
v_p^2.
$$

第二次Learned G2P复用同一组冻结参数，但必须根据$u_g^1$重新构造grid density、roundtrip error、速度梯度和encoder输入，不能复用第一次G2P的latent或中间数组。

---

## 6. 三个主要指标

### 6.1 指标1：第一次G2P粒子误差

在第一次G2P后计算

$$
E_{G2P}^{(1)}=
\frac1{N_p}\sum_p
\left\|\frac{v_p^1-v_p^T}{u_0}\right\|^2.
$$

该指标只衡量每种方法从精确grid速度恢复粒子速度的单次G2P能力。

### 6.2 指标2：P2G后的grid roundtrip误差

在P2G后计算质量加权grid误差

$$
E_{P2G}^{(2)}=
\frac{
\sum_gm_g
\left\|\frac{u_g^1-u_g^0}{u_0}\right\|^2
}{
\sum_gm_g+\epsilon
}.
$$

该指标衡量$G2P\rightarrow P2G$后对初始精确grid速度的恢复能力。空质量grid不参与主要误差。

### 6.3 指标3：第二次G2P粒子误差

在第二次G2P后计算

$$
E_{G2P}^{(3)}=
\frac1{N_p}\sum_p
\left\|\frac{v_p^2-v_p^T}{u_0}\right\|^2.
$$

该指标衡量完整$G2P\rightarrow P2G\rightarrow G2P$链条后的累计transfer误差。它与指标1使用相同的解析粒子reference，因此可以直接观察额外一次P2G和G2P造成的误差变化。

三个指标均为越低越好。本阶段不增加加权总分，也不使用一个指标替代另一个指标。

---

## 7. Learned Roundtrip测试

Learned PG分别在IID和Fourier OOD上执行第5.4节的完整链条，并报告三个指标：

| dataset | grid | $E_{G2P}^{(1)}$ | $E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |
| --- | ---: | ---: | ---: | ---: |
| IID | 32 | - | - | - |
| IID | 40 | - | - | - |
| IID | 44 | - | - | - |
| IID | 48 | - | - | - |
| IID | 52 | - | - | - |
| IID | 56 | - | - | - |
| IID | 60 | - | - | - |
| IID | 64 | - | - | - |
| IID | 72 | - | - | - |
| Fourier OOD | 32 | - | - | - |
| Fourier OOD | 40 | - | - | - |
| Fourier OOD | 44 | - | - | - |
| Fourier OOD | 48 | - | - | - |
| Fourier OOD | 52 | - | - | - |
| Fourier OOD | 56 | - | - | - |
| Fourier OOD | 60 | - | - | - |
| Fourier OOD | 64 | - | - | - |
| Fourier OOD | 72 | - | - | - |

除逐分辨率结果外，还应分别报告IID和Fourier OOD的九分辨率算术平均，并分别报告已见分辨率$\{32,40,48,56,64,72\}$和未见分辨率$\{44,52,60\}$的组内平均。IID和OOD使用完全相同的transfer顺序，不能为OOD更换模型或重新拟合参数。

---

## 8. PIC/APIC/二阶PolyPIC/Learned PG对比

四种方法在同一个样本上共享初始精确grid速度$u_g^0$，并分别维护自己的粒子辅助状态。每种方法完整执行自己的G2P、P2G和G2P，禁止混用不同方法的中间状态。例如APIC必须将$C_p^1$用于自己的P2G，PolyPIC必须将$A_p^1$用于自己的P2G，Learned PG必须使用Phase 1 Model1完成自己的P2G。

主结果表为：

| dataset | grid | method | $E_{G2P}^{(1)}$ | $E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |
| --- | ---: | --- | ---: | ---: | ---: |
| IID | 32/40/44/48/52/56/60/64/72 | PIC | - | - | - |
| IID | 32/40/44/48/52/56/60/64/72 | APIC | - | - | - |
| IID | 32/40/44/48/52/56/60/64/72 | PolyPIC-2 | - | - | - |
| IID | 32/40/44/48/52/56/60/64/72 | Learned PG | - | - | - |
| Fourier OOD | 32/40/44/48/52/56/60/64/72 | PIC | - | - | - |
| Fourier OOD | 32/40/44/48/52/56/60/64/72 | APIC | - | - | - |
| Fourier OOD | 32/40/44/48/52/56/60/64/72 | PolyPIC-2 | - | - | - |
| Fourier OOD | 32/40/44/48/52/56/60/64/72 | Learned PG | - | - | - |

实际报告必须展开为每个分辨率一行，并在每个dataset末尾增加九分辨率平均、已见分辨率平均和未见分辨率平均。不能只报告相对PIC改善率而省略三个绝对误差。

---

## 9. 推理与状态管理约束

Phase 3实现必须满足：

1. 只加载冻结checkpoint，不创建optimizer；
2. 不创建`wp.Tape`，不调用任何反向传播；
3. 不读取或累积parameter gradient；
4. 每个样本开始前清空grid momentum、grid velocity和方法专属辅助数组；
5. PIC、APIC、PolyPIC和Learned PG的状态彼此隔离；
6. 第一次和第二次G2P之间不更新粒子位置；
7. 每次P2G前清空grid累加数组，避免残留上一个方法或样本的数据；
8. IID和OOD都使用固定种子生成确定性样本；
9. 所有Warp kernel完成后再读取结果，统计使用float64累加；
10. Phase 3不保存新checkpoint，只输出评估日志和结果表；
11. 正式评估前先完成PolyPIC-2的常数、一次和二次多项式重建检查，不能用Fourier结果代替这个实现正确性检查。

本阶段不积累梯度并不只是“不调用optimizer.step()`”。实现中必须完全省略Tape和backward路径，使三次transfer都是独立的前向推理操作。
