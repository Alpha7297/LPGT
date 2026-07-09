# Green Vortex Rollout

checkpoint: `/home/jerry/coding/graphic/attn_LPGT/outputs/model/checkpoints/model_epoch_28000.npz`
checkpoint_epoch: `28000`
grid_len: `64`
steps: `2`
dt: `0.01`
u0: `1.0`
rho0: `1.0`
nu: `0.001`
k_values: `[1, 2]`
density_kernel: `biweight`,R/h=2.5

| k | model | Lv | Lrho | amp | exact_amp | amp_error | residual |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | model1_attention | 2.166097e-03 | 9.780226e-03 | 9.985876e-01 | 9.984221e-01 | 1.657234e-04 | 2.159390e-03 |
| 1 | model2_pic | 3.511341e-02 | 7.422035e-03 | 9.642514e-01 | 9.984221e-01 | 3.422468e-02 | 8.128220e-03 |
| 1 | model3_apic | 9.166924e-03 | 7.460687e-03 | 9.976068e-01 | 9.984221e-01 | 8.165486e-04 | 9.137947e-03 |
| 1 | model4_polypic_hessian | 9.164858e-03 | 7.461277e-03 | 9.977620e-01 | 9.984221e-01 | 6.611610e-04 | 9.147027e-03 |
| 2 | model1_attention | 5.619018e-03 | 2.756472e-02 | 9.987599e-01 | 9.937034e-01 | 5.088625e-03 | 2.371071e-03 |
| 2 | model2_pic | 1.300498e-01 | 1.441071e-02 | 8.649396e-01 | 9.937034e-01 | 1.295797e-01 | 1.269284e-02 |
| 2 | model3_apic | 1.713186e-02 | 1.520846e-02 | 9.880937e-01 | 9.937034e-01 | 5.645203e-03 | 1.626688e-02 |
| 2 | model4_polypic_hessian | 1.697773e-02 | 1.521375e-02 | 9.886890e-01 | 9.937034e-01 | 5.046126e-03 | 1.629270e-02 |
