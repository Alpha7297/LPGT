# Phase 1与Phase 2 tanh梯度检查

## 1. 检查目的

Phase 1和Phase 2的decoder在最终输出上使用`tanh`。对于pre-`tanh`输出$z$和缩放$s$，输出及局部导数为

$$
y=s\tanh(z),
$$

$$
\frac{\partial y}{\partial z}
=s\left(1-\tanh^2(z)\right).
$$

本报告检查无量纲饱和因子

$$
g_{tanh}=1-\tanh^2(z).
$$

该因子接近0表示梯度会被`tanh`显著压低。实际输出对raw值的导数还要乘对应的velocity或affine scale，但scale不会改变是否进入饱和区的判断。

检查直接读取decoder的pre-`tanh`输出，不读取最终投影后的速度。这可以将`tanh`自身的梯度问题与后续动量投影、P2G/G2P kernel的Jacobian区分开。

## 2. 测试设置

使用各阶段`eval.md`推荐的过拟合前checkpoint：

| 阶段 | 模型 | checkpoint | tanh通道 |
| --- | --- | --- | --- |
| Phase 1 | Model1 | `outputs/phase1_new/checkpoints/model1_19400.npz` | 2个grid velocity correction通道 |
| Phase 1 | Model2 | `outputs/phase1_new/checkpoints/model2_19800.npz` | 2个particle velocity correction通道、4个affine通道 |
| Phase 2 | Model1 | `outputs/phase2/checkpoints/model1_8000.npz` | 2个particle velocity correction通道 |
| Phase 2 | Model2 | `outputs/phase2/checkpoints/model2_9100.npz` | 4个grid affine通道 |

IID和Fourier OOD各使用128个确定性样本，`TEST_SEED=2`。测试分辨率为$\{44,52,60,72\}$，每种分辨率32个样本。数据分布、粒子位置和Fourier mode与Phase 1、Phase 2正式测试一致。

检查统计包括：

- raw绝对值的均值、99%分位和最大值；
- $g_{tanh}$的均值、1%分位和最小值；
- $|z|>2$、$|z|>3$和$|z|>5$的比例；
- $g_{tanh}<0.1$、$g_{tanh}<0.01$和$g_{tanh}<0.001$的比例。

其中$|z|\approx3$时$g_{tanh}\approx0.01$，可以视为明显饱和；$|z|\approx4.15$时$g_{tanh}\approx0.001$，属于严重饱和。

## 3. 总体结果

### 3.1 IID

| 模型 | 通道 | raw元素数 | $E[|z|]$ | $P_{99}(|z|)$ | $\max|z|$ | $E[g_{tanh}]$ | $P_1(g_{tanh})$ | $\min g_{tanh}$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase1 Model1@19400 | velocity | 859136 | $2.03903356\times10^{-1}$ | $3.75393216\times10^{-1}$ | $5.05991936\times10^{-1}$ | $9.49831445\times10^{-1}$ | $8.71334260\times10^{-1}$ | $7.82082418\times10^{-1}$ |
| Phase1 Model2@19800 | velocity | 3436544 | $3.55587296\times10^{-1}$ | $6.63460058\times10^{-1}$ | $8.14910710\times10^{-1}$ | $8.50051204\times10^{-1}$ | $6.62832270\times10^{-1}$ | $5.48025689\times10^{-1}$ |
| Phase1 Model2@19800 | affine | 6873088 | $2.45409479\times10^{-2}$ | $1.25220899\times10^{-1}$ | $3.70225608\times10^{-1}$ | $9.98671400\times10^{-1}$ | $9.84482196\times10^{-1}$ | $8.74550128\times10^{-1}$ |
| Phase2 Model1@8000 | velocity | 3436544 | $1.09137571\times10^{-1}$ | $2.56548430\times10^{-1}$ | $4.05290693\times10^{-1}$ | $9.80794706\times10^{-1}$ | $9.36966697\times10^{-1}$ | $8.52185310\times10^{-1}$ |
| Phase2 Model2@9100 | affine | 1718272 | $9.51137087\times10^{-2}$ | $2.79434532\times10^{-1}$ | $6.03299558\times10^{-1}$ | $9.86652844\times10^{-1}$ | $9.25808239\times10^{-1}$ | $7.09054871\times10^{-1}$ |

### 3.2 Fourier OOD

| 模型 | 通道 | raw元素数 | $E[|z|]$ | $P_{99}(|z|)$ | $\max|z|$ | $E[g_{tanh}]$ | $P_1(g_{tanh})$ | $\min g_{tanh}$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase1 Model1@19400 | velocity | 859136 | $2.03816634\times10^{-1}$ | $3.89722236\times10^{-1}$ | $5.16468525\times10^{-1}$ | $9.49509367\times10^{-1}$ | $8.62269393\times10^{-1}$ | $7.74403674\times10^{-1}$ |
| Phase1 Model2@19800 | velocity | 3436544 | $3.55825451\times10^{-1}$ | $7.05725635\times10^{-1}$ | $9.64063883\times10^{-1}$ | $8.49685556\times10^{-1}$ | $6.30348778\times10^{-1}$ | $4.43358525\times10^{-1}$ |
| Phase1 Model2@19800 | affine | 6873088 | $2.55899337\times10^{-2}$ | $1.29002492\times10^{-1}$ | $3.16792130\times10^{-1}$ | $9.98570158\times10^{-1}$ | $9.83541260\times10^{-1}$ | $9.05994309\times10^{-1}$ |
| Phase2 Model1@8000 | velocity | 3436544 | $1.12224097\times10^{-1}$ | $2.71081033\times10^{-1}$ | $4.25319254\times10^{-1}$ | $9.80294926\times10^{-1}$ | $9.29970724\times10^{-1}$ | $8.38876327\times10^{-1}$ |
| Phase2 Model2@9100 | affine | 1718272 | $9.46432335\times10^{-2}$ | $2.84995826\times10^{-1}$ | $5.32041848\times10^{-1}$ | $9.86549265\times10^{-1}$ | $9.22981263\times10^{-1}$ | $7.62889103\times10^{-1}$ |

## 4. 饱和比例

所有模型、数据集和通道得到完全相同的饱和计数结论：

| 条件 | IID比例 | Fourier OOD比例 |
| --- | ---: | ---: |
| $|z|>2$ | $0.00\%$ | $0.00\%$ |
| $|z|>3$ | $0.00\%$ | $0.00\%$ |
| $|z|>5$ | $0.00\%$ | $0.00\%$ |
| $g_{tanh}<0.1$ | $0.00\%$ | $0.00\%$ |
| $g_{tanh}<0.01$ | $0.00\%$ | $0.00\%$ |
| $g_{tanh}<0.001$ | $0.00\%$ | $0.00\%$ |

这不是四舍五入后的近似0，而是所有被检查raw元素中均没有一个满足上述条件。

## 5. 分辨率趋势

各模型通常在最低测试分辨率$44$产生更大的raw输出，分辨率升高后raw幅值下降。最需要关注的Phase1 Model2 velocity通道如下：

| 数据集 | grid | $P_{99}(|z|)$ | $\max|z|$ |
| --- | ---: | ---: | ---: |
| IID | 44 | $7.04067\times10^{-1}$ | $8.14911\times10^{-1}$ |
| IID | 52 | $6.67155\times10^{-1}$ | $7.48569\times10^{-1}$ |
| IID | 60 | $6.49288\times10^{-1}$ | $7.11522\times10^{-1}$ |
| IID | 72 | $6.35230\times10^{-1}$ | $7.05316\times10^{-1}$ |
| Fourier OOD | 44 | $7.60826\times10^{-1}$ | $9.64064\times10^{-1}$ |
| Fourier OOD | 52 | $7.18433\times10^{-1}$ | $8.55233\times10^{-1}$ |
| Fourier OOD | 60 | $6.90923\times10^{-1}$ | $7.91512\times10^{-1}$ |
| Fourier OOD | 72 | $6.62082\times10^{-1}$ | $7.55210\times10^{-1}$ |

全检查中最极端的raw值是Phase1 Model2在Fourier OOD、grid 44上的velocity通道，$|z|_{max}=0.964063883$。即使在该点，$g_{tanh}=0.443358525$，仍保留约$44.34\%$的无量纲局部梯度，不属于饱和区。

其余模型的全局最大$|z|$均不超过$0.604$，最小$g_{tanh}$均不低于$0.709$。Phase1 Model2的affine输出尤其接近线性区，OOD下平均$g_{tanh}=0.99857$。

## 6. 结论

- 在当前最佳checkpoint和正式IID/OOD测试范围内，没有观察到`tanh`导致的梯度饱和或梯度消失；
- Phase1 Model1、Phase2 Model1和Phase2 Model2基本工作在`tanh`近线性区；
- Phase1 Model2的velocity通道使用了更大的输出范围，但最坏$g_{tanh}$仍为$0.443$，当前不需要因为梯度问题替换`tanh`；
- Fourier OOD和低分辨率会略微增大raw幅值，但没有产生从IID线性区跳入OOD饱和区的现象；
- 当前Phase1/Phase2误差和过拟合现象不能归因于最终`tanh`饱和。

## 7. 限制与建议

本检查覆盖的是训练完成后的推荐checkpoint和当前定义的Fourier OOD，不代表训练早期、未来更强OOD或完全不同输入尺度下永远不会饱和。若后续扩大速度RMS、Fourier频率或改变feature归一化，建议在训练日志中继续记录：

- `raw_abs_max`和`raw_abs_p99`；
- `mean(1-tanh(raw)^2)`；
- `ratio(abs(raw)>2)`和`ratio(abs(raw)>3)`。

只有当`|raw|>2`开始占据明显比例，或$g_{tanh}<0.1$的比例持续升高时，才有必要考虑温度`tanh(z/T)`、`softsign`或无界输出加正则。当前数据不支持修改激活函数。
