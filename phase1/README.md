# Phase1: Cell-centered Attention Transfer Archive

## 结论

Phase1 归档当前 `model/` 实现、训练 checkpoint 和评估报告。该阶段的模型验证了 pure attention residual transfer 可以学习到一部分修正，但主要瓶颈仍在 P2G：当前 P2G 用 cell-centered token 同时预测右侧 x-face、上侧 y-face 和 cell density，几何中心与 MAC staggered face 不一致。

下一阶段应拆分 P2G target：

```text
x-face branch: target/query 在 x-face center，输出 u-face residual
y-face branch: target/query 在 y-face center，输出 v-face residual
```

G2P 暂时保持 Phase1 结构，优先验证 face-centered P2G 能否接近 APIC/PolyPIC 的 P2G 误差。

## 归档内容

```text
phase1/
  model/                 Phase1 attention 模型与训练/评估代码快照
  checkpoints/           outputs/model/checkpoints/*.npz
  docs/                  model.md、train.md、attn_model.md、generate.py 等设计与生成脚本
  reports/model_eval/    正式 eval report/results
  reports/overfit/       overfit check report/results
  reports/rollout_*      rollout smoke reports
  reports/kernel_rho/    density kernel 实验
```

## Phase1 模型摘要

Phase1 使用 kernel transfer 给局部 baseline，再由 cross attention 学 residual。

P2G:

```text
target token: cell token
query source: grid encoder(cell 四个 face velocity + density)
context token: particle token
decoder output: [Delta u_R,Delta v_U,Delta rho]
```

G2P:

```text
target token: particle token
query source: particle encoder(kernel G2P baseline velocity + mass)
context token: grid cell token
decoder output: [Delta vx,Delta vy]
```

训练入口：

```text
model/train.py::train()
```

评估入口：

```text
model/eval.py::evaluate()
```

## 失败点

Phase1 的 P2G 不是完全无效：它能明显优于 PIC baseline。但相对 APIC/PolyPIC，P2G velocity 误差仍偏大，说明当前 attention residual 没有稳定学出高阶 face transfer。

正式 eval 中 best checkpoint 为 epoch 9500：

```text
Lp=1.449098e-01
Lu=1.870590e-01
total=3.319688e-01
```

在典型分辨率上，Phase1 P2G 与 APIC/PolyPIC 仍有明显差距。例如 `N=64`：

```text
IID:
  Phase1 attention Lu = 2.594897e-02
  APIC Lu             = 4.175527e-03
  PolyPIC Lu          = 3.824838e-03

OOD:
  Phase1 attention Lu = 2.163417e-01
  APIC Lu             = 1.299504e-01
  PolyPIC Lu          = 1.276413e-01
```

主要判断：

```text
cell-centered P2G attention 的 target 几何与 MAC face velocity 不一致。
一个 cell token 同时服务 u_R、v_U、rho，会把三个不同几何目标压进同一个 attention summary。
face 支撑域内的粒子可能不在 cell-center 支撑域内，mask 会造成信息不可达。
```

## 下一阶段方向

Phase2 先只改 P2G target 表示，不先加深网络，也不先引入 APIC affine baseline。

计划：

```text
1. P2G target 从 cell token 改成两个 MAC face token branch。
2. x-face query 使用 x-face center 和 x-face baseline velocity。
3. y-face query 使用 y-face center 和 y-face baseline velocity。
4. particle-to-face edge feature 使用 (x_p-face_center)/h。
5. face-centered neighbor mask 使用 ||x_p-face_center||<1.5h。
6. face decoder 只输出一个标量 residual。
7. pack 预测 face_u/face_v 回现有 grid output，density 暂时直接使用 clean/kernel density。
8. 先做 P2G-only 诊断，再接回完整串行 eval。
```

成功标准：P2G-only `Lu` 至少应接近 APIC baseline；如果仍明显落后，再考虑 APIC-style affine baseline 或显式 moment 特征。
