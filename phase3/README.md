# Phase3: Oracle P2G Attention Archive

## 结论

Phase3 归档当前 oracle P2G-only attention 实验。该阶段删除了 G2P branch 和 particle loss，只训练 P2G：

```text
analytic particle velocity
-> PIC P2G face velocity baseline + face density
-> x/y face cross attention
-> face velocity residual
-> staggered grid velocity prediction
-> grid L2 loss
```

Phase3 的核心结论是：模型不是完全训练不出来。它从随机初始化到 5000-6500 epoch 有明显提升，并显著优于 PIC oracle；但之后进入平台期，最终仍落后 APIC oracle 和 PolyPIC oracle，主要瓶颈来自 OOD 高频场。

下一阶段不建议继续延长 Phase3 训练，应显式加入局部一阶信息，例如 analytic affine / APIC-style moment feature。

## 归档内容

```text
phase3/
  model/                       当前 Phase3 模型、训练、评估、checkpoint scan 脚本快照
  docs/                        model.md、train.md、attn_model.md、survey 文档快照
  checkpoints/                 outputs/phase3/checkpoints/*.npz
  reports/eval/                outputs/phase3/eval/report.md 和 results.json
  reports/checkpoint_scan/     outputs/phase3/checkpoint_scan/report.md、json、csv
```

checkpoint 归档范围：

```text
model_epoch_00001.npz
model_epoch_00500.npz ... model_epoch_10000.npz
model_latest.npz
```

共 22 个 checkpoint 文件，其中 `model_latest.npz` 对应 epoch 10000。

## Phase3 模型摘要

Phase3 只建模 oracle P2G，不建模 G2P。

Particle encoder 输入：

```text
[dx_cell/h,dy_cell/h,vx,vy]
```

Particle encoder:

```text
4 -> 32 -> 32 -> 16
```

Face encoder 输入：

```text
x-face: [u_pic_baseline,density_u]
y-face: [v_pic_baseline,density_v]
```

Face encoder:

```text
2 -> 32 -> 16
```

P2G cross attention:

```text
query: face latent,16D
key/value: [particle latent 16D,particle-to-face offset 2D] = 18D
single-head
```

Face decoder:

```text
[face latent 16D,attention output 16D] = 32D
32 -> 32 -> 32 -> 1
```

输出为 face velocity residual：

```text
u_pred = u_pic_baseline + delta_u
v_pred = v_pic_baseline + delta_v
```

loss 只有 staggered grid velocity L2：

```text
Lu = mean_i ||u_pred_i - u*_i||^2
```

## Kernel 设置

训练和评估都覆盖四种 kernel：

```text
tent
epanechnikov
biweight
quadratic_bspline
```

统一支撑半径：

```text
R/h = 1.5
```

训练时每个 sample 随机选择一种 kernel。正式 eval 和 checkpoint scan 都对四种 kernel 全部测试后取平均。

## 正式 Eval 结论

正式 eval 文件：

```text
phase3/reports/eval/report.md
phase3/reports/eval/results.json
```

正式 eval 使用：

```text
checkpoint = outputs/phase3/checkpoints/model_latest.npz
checkpoint_epoch = 10000
resolutions = [40,44,48,52,56,60,64]
velocity_types = ["iid","ood"]
samples_per_resolution = 4
kernels = ["tent","epanechnikov","biweight","quadratic_bspline"]
```

Mean By Model:

```text
APIC oracle       Lu = 5.844479e-02
Phase3 attention  Lu = 1.161581e-01
PIC oracle        Lu = 2.015667e-01
PolyPIC oracle    Lu = 1.008107e-01
```

Phase3 attention 明显优于 PIC，但仍落后 APIC 和 PolyPIC。

## Checkpoint Scan 结论

checkpoint scan 文件：

```text
phase3/reports/checkpoint_scan/report.md
phase3/reports/checkpoint_scan/checkpoint_scan.json
phase3/reports/checkpoint_scan/checkpoint_scan.csv
```

固定验证集设置：

```text
4 kernels x 2 velocity types x 7 resolutions x 2 samples = 112 samples
```

同一验证集 baseline：

```text
PIC oracle       Lu = 1.960433e-01
APIC oracle      Lu = 7.027301e-02
PolyPIC oracle   Lu = 9.357020e-02
```

Attention checkpoint 曲线：

```text
epoch 1      Lu = 5.151932e-01
epoch 500    Lu = 1.703207e-01
epoch 1000   Lu = 1.545333e-01
epoch 3000   Lu = 1.249592e-01
epoch 5000   Lu = 1.195927e-01
epoch 6500   Lu = 1.184822e-01  best
epoch 10000  Lu = 1.189029e-01
```

相对 epoch 1，best checkpoint 提升约：

```text
77.0%
```

因此 Phase3 不是完全训练不出来，而是：

```text
1. 前期能快速学习到强于 PIC 的 residual。
2. 5000-6500 epoch 后基本平台化。
3. IID 已接近 APIC/PolyPIC。
4. OOD 高频场仍明显落后，是主要瓶颈。
```

固定验证集上 best checkpoint 的分解：

```text
Phase3 best IID Lu = 2.135453e-02
APIC IID Lu        = 1.814326e-02
PolyPIC IID Lu     = 1.654576e-02

Phase3 best OOD Lu = 2.156099e-01
APIC OOD Lu        = 1.224028e-01
PolyPIC OOD Lu     = 1.705946e-01
```

## 下一阶段建议

Phase4 应验证显式局部一阶信息是否是必要条件。

最直接的方案：

```text
PIC P2G baseline
-> particle encoder 加入 analytic affine C_p
-> face attention residual
-> grid L2 loss
```

也可以进一步测试：

```text
APIC P2G baseline
-> attention 只学 APIC 到 analytic grid 的 residual
```

判断标准：

```text
如果加入 affine 后 OOD Lu 明显接近 APIC/PolyPIC，
则说明 Phase3 的瓶颈不是优化，而是缺少显式 moment/gradient 信息。
```
