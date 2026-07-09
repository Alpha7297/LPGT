# Phase2: Face-centered Attention Transfer Archive

## 结论

Phase2 归档当前 `model/` 实现、`model.md` 说明、训练 checkpoint 和正式评估结果。该阶段已经完成 Phase1 之后的核心结构修改：P2G 不再用一个 cell token 同时预测两个 MAC face，而是拆成独立的 `x-face` 和 `y-face` branch。

Phase2 的主要结论是：face-centered P2G 明显修复了 Phase1 的几何错位问题，但当前训练目标已经接近停滞，继续按同一个 one-step objective 堆 epoch 收益很低。下一步不建议直接 rollout，应先做 P2G-only oracle 训练，再接 closed-loop one-step，最后做短 rollout fine-tune。

## 归档内容

```text
phase2/
  model/                 当前 Phase2 模型、训练和评估脚本快照
  docs/                  model.md、train.md、attn_model.md、survey 文档快照
  checkpoints/           outputs/phase2/checkpoints/*.npz
  reports/eval/          outputs/phase2/eval/report.md 和 results.json
  reports/p2g_oracle/    outputs/phase2/p2g_oracle/report.md 和 results.json
```

checkpoint 归档范围：

```text
model_epoch_00500.npz ... model_epoch_90000.npz
model_latest.npz
```

共 181 个 checkpoint 文件，其中 `model_latest.npz` 对应 epoch 90000。

## Phase2 模型摘要

Phase2 只建模 velocity transfer，网络输入、网络输出和训练目标都不包含 `rho` 或 `m`。

G2P branch:

```text
analytic staggered grid
-> PIC G2P particle velocity baseline
-> particle encoder + cell grid encoder
-> grid-to-particle cross attention
-> particle velocity residual
-> particle velocity prediction
```

P2G branch:

```text
particle velocity
-> PIC P2G face velocity baseline
-> x-face encoder / y-face encoder
-> particle-to-face cross attention
-> face velocity residual
-> staggered face velocity prediction
```

P2G 被拆成两个 face target：

```text
x-face branch: query 在 x-face center，输入 1D u-face baseline，输出 1D u residual
y-face branch: query 在 y-face center，输入 1D v-face baseline，输出 1D v residual
```

P2G attention 使用 single-head cross attention。attention 本身不使用 kernel 权重；kernel 只用于构造 PIC velocity baseline 和邻域 mask。

## 训练与评估状态

训练入口：

```text
model/train.py::train()
```

正式评估入口：

```text
model/eval.py::evaluate()
```

P2G oracle 评估入口：

```text
model/eval_p2g_oracle.py::evaluate()
```

正式 checkpoint：

```text
outputs/phase2/checkpoints/model_latest.npz
checkpoint_epoch = 90000
```

正式 eval 设置：

```text
resolutions = [40,44,48,52,56,60,64]
velocity_types = ["iid","ood"]
samples_per_resolution = 4
baselines = PIC,APIC,PolyPIC
loss = Lp + Lu
```

## 正式 eval 结论

`phase2/reports/eval/report.md` 中，Phase2 attention 在 IID 上显著优于 PIC，并且在较低到中等分辨率上优于 APIC/PolyPIC 的总误差；但在高分辨率 IID 的 `Lu` 上，APIC/PolyPIC 仍然更强。例如：

```text
IID,N=64:
  phase2_attention Lu = 6.055520e-03
  APIC Lu             = 1.713712e-03
  PolyPIC Lu          = 1.553786e-03
```

OOD 上，Phase2 attention 的整体误差常优于 PIC/APIC/PolyPIC，尤其较高分辨率时更明显；但这不能单独证明 P2G 已经解决，因为 G2P 与 P2G 误差耦合在一起。

## P2G oracle 结论

`phase2/reports/p2g_oracle/report.md` 使用解析 particle velocity、解析 affine 和解析 hessian，仅评估一次 P2G。

平均结果：

```text
apic_oracle       Lu = 4.083532e-02
phase2_attention  Lu = 7.147112e-02
pic_oracle        Lu = 1.894695e-01
polypic_oracle    Lu = 9.386152e-02
```

这说明 Phase2 attention P2G 明显优于 PIC，也优于 PolyPIC 平均值，但仍落后 APIC oracle。分项上，IID 多数分辨率表现较好；OOD 低分辨率仍偏弱，高分辨率逐渐改善。

关键判断：

```text
face-centered branch 修复了 Phase1 的 target 几何问题。
当前 P2G 还没有稳定达到 APIC oracle。
继续相同 one-step 训练目标到更高 epoch 的收益有限。
普通 eval 中 G2P/P2G 仍存在训练路径和评估路径不完全一致的问题。
```

## 下一阶段建议

不要直接进入长 rollout。建议顺序：

```text
1. P2G-only oracle 训练
   particle velocity = analytic particle velocity
   P2G baseline = PIC from analytic particle velocity
   target = analytic staggered grid velocity
   loss = Lu only

2. Closed-loop one-step 训练
   analytic grid -> G2P attention -> predicted particle velocity
   predicted particle velocity -> PIC P2G baseline -> P2G attention
   loss = Lp + Lu

3. 短 rollout fine-tune
   2-step -> 4-step -> 8-step
   每一步加中间监督，不只监督最终帧
```

Phase3 的最小成功标准应先放在 P2G-only oracle：在解析 particle velocity 输入下，P2G attention 至少要稳定接近或超过 APIC oracle，再考虑 rollout。
