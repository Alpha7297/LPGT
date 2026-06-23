# Learned Particle-Grid Transfer 项目汇报

**结论概述：** 当前的 Learned P2G Model1 和 Learned G2P Model1 均能显著降低 PIC 的单次传递误差。两者冻结并串联后，在 IID、Fourier OOD 和训练未见网格分辨率上都优于 PIC 与 APIC，说明局部 roundtrip residual 可以有效恢复粒子-网格传递中被平滑的速度结构。现阶段结论仅针对固定粒子位置下的 transfer 精度，完整流体模拟的长期稳定性仍需通过多步动力学 rollout 验证。

## 一、核心思路

### 1. 研究目标

传统粒子-网格流体仿真的一个时间步通常为：

$$
\mathrm{P2G}\rightarrow\mathrm{grid\ solver}\rightarrow\mathrm{G2P}
\rightarrow\mathrm{update\ particles}.
$$

其中，PIC 的 P2G 和 G2P 都是局部加权平均，计算稳定，但反复传递会平滑高频速度结构并产生明显数值耗散；APIC 和 PolyPIC 通过保存一阶或高阶局部信息提高精度，但需要额外状态或局部矩阵求解。

本项目不替换网格上的物理求解器，而是学习 PIC 在 P2G 和 G2P 过程中丢失的局部速度信息。当前实现分为三个阶段：

1. Phase 1：训练 Learned P2G，将粒子速度传递到网格；
2. Phase 2：训练 Learned G2P，将网格速度传递到粒子；
3. Phase 3：冻结两个网络，测试
   $\mathrm{G2P}\rightarrow\mathrm{P2G}\rightarrow\mathrm{G2P}$
   完整传递链。

整个项目使用 NVIDIA Warp 实现，粒子和网格状态均在 GPU 上以 batch 形式并行计算。Student 统一采用二维周期域上的 cell-centered grid，P2G 和 G2P 使用相同的二次 B-spline 核与 $3\times3$ 支持域。

### 2. 基本设计

项目采用“PIC 基线 + 神经网络残差”的形式：

$$
u_g^{\mathrm{learned}}=u_g^{\mathrm{PIC}}+\delta u_g,
$$

$$
v_p^{\mathrm{learned}}=v_p^{\mathrm{PIC}}+\delta v_p.
$$

这样设计有三个目的：

- PIC 提供稳定、明确的基础传递结果，网络只学习 PIC 丢失的部分；
- 网络输入由局部相对量和无量纲量组成，不依赖固定绝对坐标；
- 对预测残差执行质量加权零均值投影，避免网络注入额外总线性动量。

网络的关键输入是 diagnostic roundtrip residual。它由一次不推进粒子位置的 PIC 往返传递得到，用于描述当前粒子分布和网格分辨率下被 PIC 平滑掉的局部速度信息。该过程只构造特征，不参与时间推进。

### 3. Learned P2G：Phase 1 Model1

P2G 的输入是粒子位置 $r_p$ 和解析粒子速度 $u_p$。首先执行一次普通 PIC P2G，再立即将 PIC 网格速度 gather 回粒子，得到 roundtrip residual

$$
e_p=\frac{u_p-v_p^{\mathrm{PIC\ roundtrip}}}{u_0}.
$$

Particle encoder 的输入为

$$
x_p=\left[
\frac{r_p-r_{\mathrm{cell}(p)}}{h},
\frac{u_p}{u_0},
e_p,
\frac{\rho_p-\rho_0}{\rho_0}
\right]\in\mathbb R^7,
$$

网络结构为 $7\rightarrow32\rightarrow16$。同时，edge encoder 编码粒子与局部邻居之间的位置、速度、roundtrip residual 和密度差，结构同样为 $7\rightarrow32\rightarrow16$。邻居特征在 Warp kernel 内直接按 B-spline 权重聚合，不显式保存完整 edge latent 数组。

每个粒子最终形成 35 维 payload

$$
s_p=\left[z_p,\zeta_p,\frac{u_p}{u_0},
\frac{\rho_p-\rho_0}{\rho_0}\right],
$$

再使用 PIC 权重 scatter 到网格。Model1 的 grid decoder 为

$$
35\rightarrow32\rightarrow32\rightarrow2,
$$

输出有界网格速度残差

$$
\delta u_g^{raw}=u_0\tanh(D_g(s_g)).
$$

为保持总线性动量，残差减去网格质量加权均值：

$$
\delta u_g=\delta u_g^{raw}
-\frac{\sum_gm_g\delta u_g^{raw}}{\sum_gm_g+\epsilon}.
$$

最终输出为

$$
u_g^{M1}=u_g^{PIC}+\delta u_g.
$$

### 4. Learned G2P：Phase 2 Model1

G2P 的输入是解析网格中心速度 $u_g$。首先执行标准 PIC G2P，再将得到的粒子速度 P2G 回网格，构造网格 roundtrip residual

$$
e_g=\frac{u_g-u_g^{\mathrm{PIC\ roundtrip}}}{u_0}.
$$

Grid encoder 使用当前网格速度、roundtrip residual、相对密度误差和周期中心差分速度梯度，共 9 维输入：

$$
x_g=\left[
\frac{u_g}{u_0},e_g,
\frac{\rho_g-\rho_0}{\rho_0},
\frac{h}{u_0}\nabla u_g
\right]\in\mathbb R^9,
$$

网络结构为 $9\rightarrow32\rightarrow16$。另一个 grid neighbour encoder 对每个网格的 8 个周期近邻编码相对位置、速度、密度和 roundtrip residual，结构为 $7\rightarrow32\rightarrow16$。

两个 16 维网格 latent 使用与 PIC 相同的 B-spline 权重 gather 到粒子，组成 32 维 particle decoder 输入。Model1 的 particle decoder 为

$$
32\rightarrow32\rightarrow32\rightarrow2,
$$

输出有界粒子速度残差

$$
\delta v_p^{raw}=u_0\tanh(D_p(h_p)).
$$

同样移除粒子质量加权平均值：

$$
\delta v_p=\delta v_p^{raw}
-\frac{\sum_pm_p\delta v_p^{raw}}{\sum_pm_p+\epsilon},
$$

最终输出为

$$
v_p^{M1}=v_p^{PIC}+\delta v_p.
$$

P2G Model1 和 G2P Model1 是两个独立网络，分别训练、分别保存参数，不共享 encoder 或 decoder。

## 二、训练

### 1. 数据与公共设置

训练域为二维单位周期域

$$
\Omega=[0,1)^2.
$$

训练分辨率为

$$
\mathcal N_{train}=\{32,40,48,56,64,72\}.
$$

对于 $i\times i$ 网格，网格尺寸为 $h=1/i$，粒子数为

$$
N_p=4i^2,
$$

即平均每个网格单元 4 个粒子。每种分辨率预生成 16 组周期抖动点集，每个训练样本再施加随机整体周期平移。

训练速度场由周期流函数生成：

$$
\psi(r)=\gamma\sum_{l=1}^{8}a_l
\cos(2\pi k_l\cdot r+\phi_l),
$$

$$
u=\left(\frac{\partial\psi}{\partial y},
-\frac{\partial\psi}{\partial x}\right).
$$

每个样本包含 4 个低频 mode（$1\leq|k|\leq4$）和 4 个高频 mode（$5\leq|k|\leq16$），并通过固定 $256\times256$ 解析网格将速度 RMS 归一化到 $u_0=1$。解析表达式可以在任意粒子位置和网格中心直接求值，因此监督目标不包含数值 teacher 自身的离散误差。

两个阶段均使用 batch size 4、AdamW、权重衰减 $10^{-5}$ 和梯度范数裁剪 1.0。学习率在前 3000 updates 为 $10^{-3}$，3001 至 4500 updates 为 $3\times10^{-4}$，之后为 $10^{-4}$。

### 2. P2G 训练

对同一个解析 Fourier 场，粒子位置上的速度作为模型输入，网格中心上的速度作为监督目标：

$$
u_p=u^{exact}(r_p),\qquad
u_g^T=u^{exact}(r_g).
$$

每个样本只执行一次 Learned P2G，不执行 pressure solve、粒子位置推进或多步 rollout。训练损失为质量加权无量纲网格速度误差：

$$
\mathcal L_{P2G}=
\frac{\sum_gm_g\left\|(u_g^{M1}-u_g^T)/u_0\right\|^2}
{\sum_gm_g+\epsilon}.
$$

默认训练长度为 20000 updates。正式单模块评估选择的 checkpoint 为
`outputs/phase1_new/checkpoints/model1_19400.npz`。

### 3. G2P 训练

对同一个解析 Fourier 场，网格中心速度作为模型输入，粒子位置上的速度作为监督目标：

$$
u_g=u^{exact}(r_g),\qquad
v_p^T=u^{exact}(r_p).
$$

每个样本只执行一次 Learned G2P，不读取 P2G checkpoint，不执行 pressure solve、粒子位置推进或多步 rollout。训练损失为无量纲粒子速度均方误差：

$$
\mathcal L_{G2P}=
\frac1{N_p}\sum_p
\left\|\frac{v_p^{M1}-v_p^T}{u_0}\right\|^2.
$$

默认训练长度为 10000 updates。正式评估与完整传递链使用的 checkpoint 为
`outputs/phase2/checkpoints/model1_8000.npz`。

## 三、测试

### 1. 单模块测试

P2G 和 G2P 的正式单模块测试均使用 128 个 IID 样本和 128 个 Fourier OOD 样本，随机种子为 2。测试分辨率为

$$
\mathcal N_{test}=\{44,52,60,72\}.
$$

其中 $44$、$52$、$60$ 在训练中未出现，$72$ 在训练中出现。IID 使用与训练一致的 Fourier mode 范围；Fourier OOD 将 4 个高频 mode 改为 $17\leq|k|\leq20$。因此测试同时覆盖网格分辨率泛化和频谱分布泛化。

P2G Model1 的质量加权网格速度误差为：

| 数据集 | PIC | P2G Model1 | 相对 PIC 改善 |
| --- | ---: | ---: | ---: |
| IID | $1.84067895\times10^{-3}$ | $1.49449594\times10^{-5}$ | $99.08\%$ |
| Fourier OOD | $3.30127211\times10^{-3}$ | $1.13961556\times10^{-4}$ | $97.65\%$ |

G2P Model1 的粒子速度误差为：

| 数据集 | PIC | G2P Model1 | 相对 PIC 改善 |
| --- | ---: | ---: | ---: |
| IID | $1.83149056\times10^{-3}$ | $4.37463364\times10^{-5}$ | $98.02\%$ |
| Fourier OOD | $3.34559437\times10^{-3}$ | $3.82794592\times10^{-4}$ | $91.97\%$ |

结果表明，两个 Model1 在训练未见分辨率和 Fourier OOD 上仍显著优于 PIC；OOD 下改善幅度下降，说明更高频、低分辨率场景仍是主要误差来源。

### 2. 完整传递链测试

Phase 3 不再训练网络，而是固定使用：

- Learned P2G：Phase 1 Model1@19400；
- Learned G2P：Phase 2 Model1@8000。

所有方法从同一个解析网格速度和同一组粒子位置出发，执行

$$
u_g^0\xrightarrow{\mathrm{G2P}}v_p^1
\xrightarrow{\mathrm{P2G}}u_g^1
\xrightarrow{\mathrm{G2P}}v_p^2.
$$

测试过程中不推进粒子位置，不执行受力、碰撞、pressure solve 或其他 grid solver，只比较 transfer 本身。三个指标分别为：

$$
E_{G2P}^{(1)}=\frac1{N_p}\sum_p
\left\|\frac{v_p^1-v_p^T}{u_0}\right\|^2,
$$

$$
E_{P2G}^{(2)}=
\frac{\sum_gm_g\left\|(u_g^1-u_g^0)/u_0\right\|^2}
{\sum_gm_g+\epsilon},
$$

$$
E_{G2P}^{(3)}=\frac1{N_p}\sum_p
\left\|\frac{v_p^2-v_p^T}{u_0}\right\|^2.
$$

IID 和 Fourier OOD 各使用 288 个样本，覆盖
$\{32,40,44,48,52,56,60,64,72\}$ 九种分辨率。九种分辨率平均结果如下：

| 数据集 | 方法 | 第一次 G2P | P2G roundtrip | 第二次 G2P |
| --- | --- | ---: | ---: | ---: |
| IID | PIC | $3.16455971\times10^{-3}$ | $8.62092254\times10^{-3}$ | $1.45734791\times10^{-2}$ |
| IID | APIC | $3.16455971\times10^{-3}$ | $7.73411566\times10^{-4}$ | $4.96364043\times10^{-3}$ |
| IID | Learned PG | $2.28439713\times10^{-4}$ | $1.65910401\times10^{-4}$ | $4.57923123\times10^{-4}$ |
| Fourier OOD | PIC | $5.23832223\times10^{-3}$ | $1.00999891\times10^{-2}$ | $1.45529936\times10^{-2}$ |
| Fourier OOD | APIC | $5.23832223\times10^{-3}$ | $2.05000346\times10^{-3}$ | $7.71899827\times10^{-3}$ |
| Fourier OOD | Learned PG | $1.82763838\times10^{-3}$ | $8.58505304\times10^{-4}$ | $2.51927280\times10^{-3}$ |

在全部 IID 样本上，Learned PG 相对 PIC 将三个指标分别降低 $92.78\%$、$98.08\%$ 和 $96.86\%$；相对 APIC 分别降低 $92.78\%$、$78.55\%$ 和 $90.77\%$。

在全部 Fourier OOD 样本上，Learned PG 相对 PIC 将三个指标分别降低 $65.11\%$、$91.50\%$ 和 $82.69\%$；相对 APIC 分别降低 $65.11\%$、$58.12\%$ 和 $67.36\%$。

Phase 3 还测试了二阶 PolyPIC。该方法在局部矩阵非病态时具有最低的 P2G roundtrip 误差，但在每个数据集的 288 个样本中有 136 个样本无法安全求解，跳过率为 $47.22\%$。在相同的 152 个有效样本上，Learned PG 的 P2G roundtrip 误差约为 PolyPIC-2 的 4.51 倍（IID）和 4.70 倍（OOD），但第二次 G2P 粒子误差分别低 $42.58\%$ 和 $10.84\%$，并且 Learned PG 对全部样本都可用。

### 3. 测试结论

1. 单独训练的 P2G Model1 和 G2P Model1 均能显著恢复 PIC 在粒子-网格传递中丢失的速度信息；
2. 两个模型串联后，完整 transfer 链在 IID 和 Fourier OOD 上均明显优于 PIC 和 APIC；
3. 模型在 $44$、$52$、$60$ 三种训练未见分辨率上仍保持优势，说明网络学到的不是单一网格尺寸上的固定修正；
4. OOD 误差主要集中在低分辨率高频场景，后续需要重点验证更宽频谱和真实动力学 rollout 下的稳定性；
5. 当前 Phase 3 只测试固定粒子位置下的 transfer roundtrip，尚未包含 pressure solve、粒子推进和多步流体演化，因此现有结果证明的是 transfer 精度，而不是完整流体模拟的长期稳定性。

### 4.核心成果与发展方向

- 核心成果

1. 泛化性很好，测试集选取训练时未见过的网格，测试集的OOD输入包括训练时未见极高频频谱，在这两个维度learned GP方法仍然取得了相当优秀的成果。
2. learned G2P性能很强，相比传统模型误差降低显著
3. learned P2G性能较弱，在训练时也明显发现，G2P的模型训练8000epoch可以收敛，而P2G一直训练都难以得到显著改进(10k->20kIID仅提升3%，OOD提升10%)。

- 下一步计划

1. 尝试更多的P2G模型，输入可以加入近邻还原的一阶梯度
2. 用高精度网格+APIC当teacher，在多个步骤在低精度网格联合训练P2G和G2P，注意无法超过Nyquist极限

- 可能发展方向

1. 如果尝试其他模型，P2G没有显著改善，可以尝试只做G2P，G2P直接输出affine matrix和附加速度，甚至可以输出二阶Hessian
2. 结合RNN，用一个LSTM处理时序累计，初始记忆使用当前速度直接encode，之后每次迭代使用residual Update