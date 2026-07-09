# GreenVortex 2 Steps

- grid_len: 32
- dt: 0.01
- mu: 0.001
- attention checkpoint: phase4/checkpoints/model_latest.npz

| method | velocity_l2 | density_l2 | amp_l2 | residual |
|---|---:|---:|---:|---:|
| PIC | 3.896742e-02 | 2.219532e-02 | 3.873258e-02 | 4.443780e-03 |
| APIC | 3.186084e-03 | 2.222206e-02 | 1.305391e-03 | 2.910186e-03 |
| PolyPIC | 3.213906e-03 | 2.213654e-02 | 1.226413e-03 | 2.974355e-03 |
| attention | 8.580220e-02 | 2.260391e-02 | 7.096136e-02 | 4.503789e-02 |
