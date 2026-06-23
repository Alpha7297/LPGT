# Phase 5 Oracle Particle State P2G测试

## 1. 结论

粒子平移速度和APIC affine矩阵均由生成样本的解析Fourier场直接给出，不使用任何learned模型或checkpoint。

每个数据集测试288个样本，其中Hessian有效样本152个，排除136个，排除率为47.22%。

| 数据集 | 统计范围 | 样本数 | $E_{P2G}^{oracle}$ |
| --- | --- | ---: | ---: |
| IID | 全样本 | 288 | 1.37304618e-03 |
| IID | Hessian有效 | 152 | 1.34200838e-03 |
| Fourier OOD | 全样本 | 288 | 9.67746316e-04 |
| Fourier OOD | Hessian有效 | 152 | 9.41209892e-04 |

Hessian有效子集相对全样本的误差变化为：IID `-2.26%`，Fourier OOD `-2.74%`。
Fourier OOD相对IID的误差变化为：全样本 `-29.52%`，Hessian有效子集 `-29.87%`。
逐分辨率并非统一趋势：全样本中OOD在`60,64,72`分辨率误差更高，在`32,40,44,48,52,56`分辨率误差更低。因此九分辨率平均后的OOD误差更低，不能解释为OOD连续场整体更容易；该指标还受到离散grid分辨率与Fourier波数关系的影响。

即使粒子速度和一阶梯度完全准确，单次APIC P2G对一般Fourier场也不会严格零误差：APIC只在粒子附近使用一阶Taylor形式，仍存在场曲率截断和粒子到grid离散投影误差。

聚合值先在每个grid分辨率内求样本均值，再对九个grid分辨率做算术平均，与Phase 3口径一致。

## 2. 测试流程

$$
v_p^{oracle}=u^{exact}(r_p),\qquad
C_p^{oracle}=\nabla u^{exact}(r_p),
$$

$$
(v_p^{oracle},C_p^{oracle})\xrightarrow{APIC\ P2G}u_g^{oracle}.
$$

解析速度与梯度均对生成样本的Fourier表达式逐mode直接求值，不使用grid插值、有限差分或局部拟合。粒子位置保持不动。

Hessian有效子集沿用Phase 3二阶局部基判定：每个粒子的$6\times6$矩矩阵数值秩均为6，且最小/最大特征值比不低于$1e-05$。该判定只筛选统计子集，不参与oracle APIC P2G。

解析梯度在全部测试粒子上的最大离散散度残差为`0.00000000e+00`。

误差定义为：

$$
E_{P2G}^{oracle}=\frac{\sum_gm_g\left\|\frac{u_g^{oracle}-u_g^{exact}}{u_0}\right\|_2^2}{\sum_gm_g+\epsilon}.
$$

## 3. 逐分辨率结果

| 数据集 | 统计范围 | grid | 样本数 | $E_{P2G}^{oracle}$ |
| --- | --- | ---: | ---: | ---: |
| IID | 全样本 | 32 | 32 | 2.72197532e-03 |
| IID | 全样本 | 40 | 32 | 2.20823646e-03 |
| IID | 全样本 | 44 | 32 | 1.68773344e-03 |
| IID | 全样本 | 48 | 32 | 1.46144648e-03 |
| IID | 全样本 | 52 | 32 | 1.10478251e-03 |
| IID | 全样本 | 56 | 32 | 9.43017416e-04 |
| IID | 全样本 | 60 | 32 | 8.96011884e-04 |
| IID | 全样本 | 64 | 32 | 8.08493106e-04 |
| IID | 全样本 | 72 | 32 | 5.25719036e-04 |
| IID | Hessian有效 | 32 | 19 | 2.91030311e-03 |
| IID | Hessian有效 | 40 | 14 | 2.27983297e-03 |
| IID | Hessian有效 | 44 | 15 | 1.50047053e-03 |
| IID | Hessian有效 | 48 | 22 | 1.46701381e-03 |
| IID | Hessian有效 | 52 | 18 | 8.61476264e-04 |
| IID | Hessian有效 | 56 | 15 | 8.56681164e-04 |
| IID | Hessian有效 | 60 | 18 | 9.01252621e-04 |
| IID | Hessian有效 | 64 | 16 | 8.90676476e-04 |
| IID | Hessian有效 | 72 | 15 | 4.10368520e-04 |
| Fourier OOD | 全样本 | 32 | 32 | 1.67951623e-03 |
| Fourier OOD | 全样本 | 40 | 32 | 7.44810128e-04 |
| Fourier OOD | 全样本 | 44 | 32 | 7.73415273e-04 |
| Fourier OOD | 全样本 | 48 | 32 | 9.05967379e-04 |
| Fourier OOD | 全样本 | 52 | 32 | 8.82711984e-04 |
| Fourier OOD | 全样本 | 56 | 32 | 9.09270795e-04 |
| Fourier OOD | 全样本 | 60 | 32 | 1.03630195e-03 |
| Fourier OOD | 全样本 | 64 | 32 | 1.01277751e-03 |
| Fourier OOD | 全样本 | 72 | 32 | 7.64945592e-04 |
| Fourier OOD | Hessian有效 | 32 | 19 | 1.82288543e-03 |
| Fourier OOD | Hessian有效 | 40 | 14 | 7.75291148e-04 |
| Fourier OOD | Hessian有效 | 44 | 15 | 6.68046216e-04 |
| Fourier OOD | Hessian有效 | 48 | 22 | 9.09434377e-04 |
| Fourier OOD | Hessian有效 | 52 | 18 | 6.98776251e-04 |
| Fourier OOD | Hessian有效 | 56 | 15 | 8.34666327e-04 |
| Fourier OOD | Hessian有效 | 60 | 18 | 9.71896409e-04 |
| Fourier OOD | Hessian有效 | 64 | 16 | 1.12102599e-03 |
| Fourier OOD | Hessian有效 | 72 | 15 | 6.68866871e-04 |

## 4. 固定设置

- device：`cuda:0`
- seed：`2`
- 每个数据集样本数：`288`
- grid分辨率：`32,40,44,48,52,56,60,64,72`
- IID高频范围：$5\leq|k|\leq16$
- Fourier OOD高频范围：$17\leq|k|\leq20$
- Hessian condition ratio下限：`1e-05`
