# Phase2 Model Evaluation

checkpoint: `/home/jerry/coding/graphic/attn_LPGT/outputs/phase2/checkpoints/model_latest.npz`
checkpoint_epoch: `90000`
transfer_kernel: `biweight`,R/h=1.5
model_ctor: `train.create_model(...)`
attention_forward: `analytic grid -> kernel G2P baseline -> G2P attention -> kernel P2G baseline -> x/y face P2G attention`
baselines: `PIC`, `APIC`, `PolyPIC`
loss: `total=Lp+Lu`
resolutions: `[40, 44, 48, 52, 56, 60, 64]`
velocity_types: `['iid', 'ood']`
samples_per_resolution: `4`

## Aggregates

| velocity | N | model | Lp | Lu | total |
| --- | ---: | --- | ---: | ---: | ---: |
| iid | 40 | apic | 1.093834e-01 | 4.704835e-02 | 1.564317e-01 |
| iid | 40 | phase2_attention | 3.686920e-02 | 1.147052e-02 | 4.833972e-02 |
| iid | 40 | pic | 1.115045e-01 | 2.338441e-01 | 3.453486e-01 |
| iid | 40 | polypic | 1.091244e-01 | 4.629171e-02 | 1.554161e-01 |
| iid | 44 | apic | 7.670868e-02 | 2.388156e-02 | 1.005902e-01 |
| iid | 44 | phase2_attention | 2.329880e-02 | 9.700158e-03 | 3.299896e-02 |
| iid | 44 | pic | 7.870140e-02 | 1.953957e-01 | 2.740971e-01 |
| iid | 44 | polypic | 7.657083e-02 | 2.329512e-02 | 9.986594e-02 |
| iid | 48 | apic | 6.113458e-02 | 1.781039e-02 | 7.894496e-02 |
| iid | 48 | phase2_attention | 2.080635e-02 | 7.737856e-03 | 2.854420e-02 |
| iid | 48 | pic | 6.270030e-02 | 1.556458e-01 | 2.183461e-01 |
| iid | 48 | polypic | 6.105343e-02 | 1.728858e-02 | 7.834201e-02 |
| iid | 52 | apic | 3.331643e-02 | 6.340280e-03 | 3.965671e-02 |
| iid | 52 | phase2_attention | 1.451214e-02 | 7.693934e-03 | 2.220608e-02 |
| iid | 52 | pic | 3.427204e-02 | 9.405350e-02 | 1.283255e-01 |
| iid | 52 | polypic | 3.328143e-02 | 6.043322e-03 | 3.932475e-02 |
| iid | 56 | apic | 4.178109e-02 | 9.673027e-03 | 5.145411e-02 |
| iid | 56 | phase2_attention | 1.511363e-02 | 6.583858e-03 | 2.169749e-02 |
| iid | 56 | pic | 4.284956e-02 | 1.168267e-01 | 1.596763e-01 |
| iid | 56 | polypic | 4.174793e-02 | 9.207718e-03 | 5.095565e-02 |
| iid | 60 | apic | 1.837859e-02 | 2.294501e-03 | 2.067309e-02 |
| iid | 60 | phase2_attention | 1.138558e-02 | 9.294344e-03 | 2.067993e-02 |
| iid | 60 | pic | 1.883696e-02 | 5.602680e-02 | 7.486377e-02 |
| iid | 60 | polypic | 1.836697e-02 | 2.101442e-03 | 2.046841e-02 |
| iid | 64 | apic | 1.367097e-02 | 1.713712e-03 | 1.538468e-02 |
| iid | 64 | phase2_attention | 9.836649e-03 | 6.055520e-03 | 1.589217e-02 |
| iid | 64 | pic | 1.427873e-02 | 4.298538e-02 | 5.726410e-02 |
| iid | 64 | polypic | 1.366298e-02 | 1.553786e-03 | 1.521676e-02 |
| ood | 40 | apic | 5.334371e-01 | 1.905293e-01 | 7.239664e-01 |
| ood | 40 | phase2_attention | 6.453708e-01 | 5.399198e-01 | 1.185291e+00 |
| ood | 40 | pic | 5.467948e-01 | 4.161756e-01 | 9.629704e-01 |
| ood | 40 | polypic | 5.331646e-01 | 1.890213e-01 | 7.221859e-01 |
| ood | 44 | apic | 4.116047e-01 | 2.170244e-01 | 6.286291e-01 |
| ood | 44 | phase2_attention | 3.999985e-01 | 3.224025e-01 | 7.224010e-01 |
| ood | 44 | pic | 4.213435e-01 | 4.141632e-01 | 8.355068e-01 |
| ood | 44 | polypic | 4.113022e-01 | 2.155993e-01 | 6.269015e-01 |
| ood | 48 | apic | 3.724021e-01 | 2.439304e-01 | 6.163325e-01 |
| ood | 48 | phase2_attention | 2.900372e-01 | 2.246798e-01 | 5.147170e-01 |
| ood | 48 | pic | 3.794853e-01 | 4.512148e-01 | 8.307001e-01 |
| ood | 48 | polypic | 3.721389e-01 | 2.423276e-01 | 6.144665e-01 |
| ood | 52 | apic | 3.116412e-01 | 1.598489e-01 | 4.714901e-01 |
| ood | 52 | phase2_attention | 2.195587e-01 | 1.282373e-01 | 3.477959e-01 |
| ood | 52 | pic | 3.146982e-01 | 3.510372e-01 | 6.657354e-01 |
| ood | 52 | polypic | 3.114806e-01 | 1.583179e-01 | 4.697984e-01 |
| ood | 56 | apic | 2.971411e-01 | 1.556313e-01 | 4.527724e-01 |
| ood | 56 | phase2_attention | 1.982684e-01 | 1.190247e-01 | 3.172932e-01 |
| ood | 56 | pic | 3.035637e-01 | 4.108738e-01 | 7.144375e-01 |
| ood | 56 | polypic | 2.969584e-01 | 1.533910e-01 | 4.503494e-01 |
| ood | 60 | apic | 2.442817e-01 | 1.381340e-01 | 3.824157e-01 |
| ood | 60 | phase2_attention | 1.231803e-01 | 7.395356e-02 | 1.971338e-01 |
| ood | 60 | pic | 2.465349e-01 | 4.030923e-01 | 6.496272e-01 |
| ood | 60 | polypic | 2.441693e-01 | 1.357176e-01 | 3.798870e-01 |
| ood | 64 | apic | 2.467680e-01 | 1.473951e-01 | 3.941631e-01 |
| ood | 64 | phase2_attention | 1.178853e-01 | 6.010705e-02 | 1.779923e-01 |
| ood | 64 | pic | 2.527357e-01 | 4.057185e-01 | 6.584542e-01 |
| ood | 64 | polypic | 2.466309e-01 | 1.447700e-01 | 3.914009e-01 |
