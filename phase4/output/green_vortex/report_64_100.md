# GreenVortex 100 Steps

- grid_len: 64
- dt: 0.01
- mu: 0.001
- attention checkpoint: phase4/checkpoints/model_latest.npz

| method | velocity_l2 | density_l2 | amp_l2 | residual |
|---|---:|---:|---:|---:|
| PIC | 3.868647e-01 | 1.260103e-01 | 3.866899e-01 | 1.895584e-02 |
| APIC | 3.145280e-02 | 1.357523e-01 | 2.119651e-02 | 2.374083e-02 |
| PolyPIC | 3.796650e-02 | 1.121780e-01 | 3.050501e-02 | 2.331429e-02 |
| attention | 2.181258e+07 | 3.804114e+00 | 1.235564e+06 | 1.762559e+01 |
