# Phase3 Oracle P2G Attention Model

## 结论

Phase3 只训练 oracle P2G。当前模型不再包含 G2P branch，也不再包含 particle loss。训练顺序固定为：

```text
analytic particle velocity
-> PIC P2G face velocity baseline + face density
-> x/y face cross attention
-> face velocity residual
-> staggered grid velocity prediction
-> L2 grid velocity loss
```

这里的 density 只作为 PIC P2G 产生的 face feature 输入网络，不作为网络输出，也不进入 loss。

## Transfer Kernels

训练和评估都支持四种 kernel：

```text
tent
epanechnikov
biweight
quadratic_bspline
```

支撑半径统一为：

```text
R/h=1.5
```

训练时每个 sample 随机选择一种 kernel。评估时对所有 kernel 都测试，并报告按 kernel 和全局平均后的结果。

## Inputs

每个训练 sample 包含：

```text
particle position x_p
analytic particle velocity v_p
analytic staggered grid target u*
kernel kind
```

解析速度场使用随机 Fourier divergence-free field。粒子点集来自 `random_points`，再加周期平移。

## PIC P2G Baseline

先用解析粒子速度做一次 PIC P2G：

```text
u_i^PIC = sum_p w_ip v_p / sum_p w_ip
d_i^PIC = sum_p w_ip
```

其中 `u_i^PIC` 是 face velocity baseline，`d_i^PIC` 是对应 face 的 kernel weight sum。Phase3 对 x-face 和 y-face 分别构造：

```text
x-face: u_baseline,density_u
y-face: v_baseline,density_v
```

## Particle Encoder

每个粒子的输入 feature 为 4 维：

```text
[dx_cell/h,dy_cell/h,vx,vy]
```

其中 `dx_cell,dy_cell` 是粒子相对所在 cell center 的周期位移。

encoder:

```text
4 -> 32 -> 32 -> 16
```

中间 hidden 层使用 GELU，并保留 hidden residual。

## Face Encoders

P2G 使用两个独立 face branch。

x-face feature:

```text
[u_baseline,density_u]
```

y-face feature:

```text
[v_baseline,density_v]
```

两个 face encoder 结构相同但不共享参数：

```text
2 -> 32 -> 16
```

## Cross Attention

每个 face branch 使用 single-head cross attention。

query:

```text
face latent,16D
```

key/value edge feature:

```text
[particle latent 16D,particle-to-face offset 2D] = 18D
```

attention 只使用邻域 mask，不使用 kernel 权重。kernel 权重只用于 PIC baseline 和 face density。

x-face branch:

```text
x-face latent attends to particles near x-face center
```

y-face branch:

```text
y-face latent attends to particles near y-face center
```

邻域半径同样为 `R/h=1.5`。

## Decoders

每个 face branch 将 face latent 与 attended latent 拼接：

```text
[face latent 16D,attention output 16D] = 32D
```

decoder:

```text
32 -> 32 -> 32 -> 1
```

输出为 face velocity residual：

```text
u_pred = u_baseline + delta_u
v_pred = v_baseline + delta_v
```

最终按 cell 打包为：

```text
grid_output[i] = [right x-face velocity,upper y-face velocity]
```

## Loss

Phase3 只使用 staggered grid velocity L2：

```text
Lu = mean_i ||u_pred_i - u*_i||^2
```

没有 particle target，没有 G2P loss，没有 density loss。

## Evaluation

`model/eval.py` 只做 oracle P2G evaluation。每个样本都使用解析粒子速度；APIC 和 PolyPIC baseline 在 eval 中额外使用解析 affine / Hessian。

对比模型：

```text
pic_oracle
apic_oracle
polypic_oracle
phase3_attention
```

输出路径：

```text
outputs/phase3/eval/results.json
outputs/phase3/eval/report.md
```

训练 checkpoint 输出路径：

```text
outputs/phase3/checkpoints/
```
