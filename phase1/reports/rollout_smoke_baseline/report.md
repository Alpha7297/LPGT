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
| 1 | model2_pic | 1.828823e-02 | 6.581795e-03 | 9.819410e-01 | 9.992107e-01 | 1.728336e-02 | 6.083867e-03 |
| 1 | model3_apic | 6.560928e-03 | 6.583555e-03 | 9.988063e-01 | 9.992107e-01 | 4.047432e-04 | 6.551084e-03 |
| 1 | model4_polypic_hessian | 6.565658e-03 | 6.583576e-03 | 9.988840e-01 | 9.992107e-01 | 3.269924e-04 | 6.559656e-03 |
