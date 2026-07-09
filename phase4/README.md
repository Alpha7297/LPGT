# Phase4: GreenVortex Long Rollout Archive

## 结论

Phase4 归档当前长期 rollout 实验。实验使用 Phase2 的 face-centered attention checkpoint，在 GreenVortex 64x64、100 steps 中与 PIC/APIC/PolyPIC 对比。

核心结论是：当前 attention transfer 不能直接进入长 rollout 训练。它在长期闭环里明显注入能量并发散；APIC 和 PolyPIC 保持稳定。下一步应继续解决 P2G，但不是继续堆同一个 oracle P2G 训练，而是把 P2G 改成带局部一阶信息和守恒约束的 transfer，再用短 rollout 做诊断。

## 归档内容

```text
phase4/
  model/                         GreenVortex rollout 所需的最小模型代码
  checkpoints/model_latest.npz    Phase2 attention checkpoint,epoch 90000
  random_points/                  32x32 与 64x64 复现实验所需粒子点集
  outputs/green_vortex/           smoke 与 100-step 结果
```

两张对比图：

```text
phase4/outputs/green_vortex/green_vortex_errors_32_2.png
phase4/outputs/green_vortex/green_vortex_errors_64_100.png
```

主要结果文件：

```text
phase4/outputs/green_vortex/summary_64_100.csv
phase4/outputs/green_vortex/report_64_100.md
phase4/outputs/green_vortex/*_64_100.csv
phase4/outputs/green_vortex/*_64_100.npz
```

## 实验设置

GreenVortex 解析速度场：

```text
u = u0 * exp(-8*pi^2*mu*t) * [sin(2*pi*x)cos(2*pi*y),-cos(2*pi*x)sin(2*pi*y)]
```

推进顺序沿用 LPGT phase6：

```text
P2G -> grid viscosity/pressure -> G2P -> particle advection
```

传统方法：

```text
PIC
APIC
PolyPIC
```

attention 方法：

```text
center-grid velocity
-> convert to MAC faces
-> attention G2P
-> attention P2G right/up MAC faces
-> average back to center grid
-> grid physics
```

attention checkpoint：

```text
phase4/checkpoints/model_latest.npz
checkpoint_epoch = 90000
```

## 64x64,100 Steps 结果

| method | velocity_l2 | density_l2 | amp_l2 | residual |
|---|---:|---:|---:|---:|
| PIC | 3.868647e-01 | 1.260103e-01 | 3.866899e-01 | 1.895584e-02 |
| APIC | 3.145280e-02 | 1.357523e-01 | 2.119651e-02 | 2.374083e-02 |
| PolyPIC | 3.796650e-02 | 1.121780e-01 | 3.050501e-02 | 2.331429e-02 |
| attention | 2.181258e+07 | 3.804114e+00 | 1.235564e+06 | 1.762559e+01 |

time-evolution 中，attention 在 step 25 已经达到：

```text
velocity_l2 = 1.150592e+01
amp_l2      = 5.068561e+00
residual    = 1.702113e+00
```

到 step 100：

```text
velocity_l2 = 2.181258e+07
amp_l2      = 1.235564e+06
residual    = 1.762559e+01
```

这说明问题不是长时间自然累积的小误差，而是 closed-loop transfer 本身存在强能量注入。

## 复现命令

在仓库根目录：

```text
cd phase4
conda run -n MPM-Diff python -m model.green_vortex
```

默认运行：

```text
grid_len = 64
steps = 100
methods = PIC,APIC,PolyPIC,attention
```

## 下一步判断

不建议现在做长 rollout training。

原因：

```text
1. 当前 P2G/G2P one-step residual 没有守恒约束，闭环后会直接注入能量。
2. 100-step 误差已经爆到 1e7 量级，长 rollout loss 的梯度会被爆炸轨迹主导。
3. 直接 rollout training 很可能学到数值阻尼或局部补丁，而不是正确的 transfer law。
4. Phase3 已证明当前 oracle P2G 不是完全学不动，但平台期仍落后 APIC/PolyPIC，说明瓶颈仍在 P2G 表达和约束。
```

建议继续 P2G，但要换目标：

```text
1. 在 P2G 输入中显式加入局部一阶信息：
   analytic affine C_p 或 APIC-style moment feature。

2. 对 P2G residual 加硬约束：
   至少约束线性动量；进一步约束局部能量不增加或做能量投影。

3. 训练目标先仍是 oracle P2G：
   Lu + momentum residual penalty + energy injection penalty。

4. 只用短 rollout 作为诊断/微调：
   2-step -> 4-step -> 8-step，每一步都有中间监督。
```

进入真正 rollout training 的门槛：

```text
1. oracle P2G 平均 Lu 接近或超过 APIC oracle。
2. GreenVortex 8-step 内 attention 不出现单调能量注入。
3. 2/4/8-step closed-loop 曲线至少与 PIC 同量级，并且不爆炸。
```

因此 Phase5 的合理方向不是“直接长 rollout 训练”，而是“守恒/能量受控的 P2G 训练 + 短 rollout 稳定性测试”。
