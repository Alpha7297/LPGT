# Green Vortex Rollout

checkpoint: `/home/jerry/coding/graphic/attn_LPGT/outputs/model/checkpoints/model_epoch_28000.npz`
checkpoint_epoch: `28000`
grid_len: `64`
steps: `1`
dt: `0.01`
u0: `1.0`
rho0: `1.0`
nu: `0.001`
k_values: `[1]`
density_kernel: `biweight`,R/h=2.5

| k | model | Lv | Lrho | amp | exact_amp | amp_error | residual |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | model1_attention | 1.170264e-03 | 6.520613e-03 | 9.992934e-01 | 9.992107e-01 | 8.271658e-05 | 1.167240e-03 |
