# Learned Particle Grid Transfer实验汇报

## 成功之处

1. 两个模型在G2P这一步的误差都显著低于传统方法

2. 两个模型都表现出了跨网格分辨率，跨频率的泛化性

   attn模型额外表现出了不依赖核函数的泛化性，一定范围内不依赖邻域粒子数的泛化性

   (测试集包含未见过网格密度和傅里叶频率，g2p仍然能较好还原)

## 失败之处

1. p2g误差显著高于apic与2阶的poly-pic，并且经过多次尝试(如只训练P2G、调整学习率)，无明显改善

2. 物理上不可解释，无法保证守恒性，只能在网络输出进行简单处理，例如减去平均动量，但是难以保证整体能量守恒。

3. rollout不稳定，一次roundtrip训练出的model，进行rollout实验误差指数级上升。

   并且针对MLP模型，尝试进行了16步的较长期训练，结果只能维持到训练结束，而进行更长时间的训练内存开销过大，硬件上不切实际，并且还说明模型存在硬伤。

![](images/attn.png)

![](images/mlp.png)

## 两个模型结构

### MLP模型

输入分成 P2G 和 G2P 两类。P2G 输入粒子位置、粒子速度、PIC 网格速度/密度以及局部误差特征；粒子特征先经过 `7 -> 32 -> 16` 的 Particle Encoder，邻域特征经过 `7 -> 32 -> 16` 的 Edge Encoder，再用固定核函数加权聚合到网格。聚合后的网格 decoder 输入为 35 维，经过 `35 -> 32 -> 32 -> 2`，输出网格速度残差，最终得到 P2G 网格速度。

G2P 输入网格速度、网格密度、roundtrip 误差和邻域网格特征；网格特征经过 `9 -> 32 -> 16` 的 Grid Encoder，邻域特征经过 `7 -> 32 -> 16` 聚合。粒子 decoder 输入为 32 维，经过 `32 -> 32 -> 32 -> 2`，输出粒子速度残差，最终得到 G2P 粒子速度。

### Attention模型

输入是粒子位置、粒子速度、PIC face velocity baseline 和局部邻居索引。粒子特征为 4 维 `[dx/h,dy/h,vx,vy]`，经过 `4 -> 32 -> 32 -> 16` 得到 particle latent；每个 face 的 baseline 速度为 1 维，x/y face encoder 各自经过 `1 -> 32 -> 16` 得到 face latent。

中间层是局部 Cross Attention。每个 face latent 作为 query，邻域粒子的 `[particle latent 16D,relative offset 2D]` 作为 key/value 输入，维度为 18；x-face 和 y-face 各有一个 single-head attention。attention 输出 16D，与 face latent 拼接成 32D，再经过 `32 -> 32 -> 32 -> 1` 输出 face velocity residual。最终输出为每个 cell 的 `[right x-face velocity,upper y-face velocity]`。
