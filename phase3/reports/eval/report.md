# Phase3 Oracle P2G Evaluation

checkpoint: `/home/jerry/coding/graphic/attn_LPGT/outputs/phase3/checkpoints/model_latest.npz`
checkpoint_epoch: `10000`
setup: `analytic particle velocity -> PIC P2G velocity/density baseline -> x/y face attention residual`
kernels: `['tent', 'epanechnikov', 'biweight', 'quadratic_bspline']`
resolutions: `[40, 44, 48, 52, 56, 60, 64]`
velocity_types: `['iid', 'ood']`
samples_per_resolution: `4`

## Mean By Model

| model | Lu | RMSE | rel_RMSE | Lu / APIC |
| --- | ---: | ---: | ---: | ---: |
| apic_oracle | 5.844479e-02 | 1.994930e-01 | 1.994550e-01 | 1.000000e+00 |
| phase3_attention | 1.161581e-01 | 2.876063e-01 | 2.875132e-01 | 1.987484e+00 |
| pic_oracle | 2.015667e-01 | 4.050684e-01 | 4.048851e-01 | 3.448839e+00 |
| polypic_oracle | 1.008107e-01 | 2.701771e-01 | 2.700453e-01 | 1.724888e+00 |

## Mean By Kernel

| kernel | model | Lu | RMSE | rel_RMSE | Lu / APIC |
| --- | --- | ---: | ---: | ---: | ---: |
| biweight | apic_oracle | 4.977674e-02 | 1.859262e-01 | 1.859262e-01 | 1.000000e+00 |
| biweight | phase3_attention | 1.041743e-01 | 2.639022e-01 | 2.639022e-01 | 2.092831e+00 |
| biweight | pic_oracle | 1.946983e-01 | 3.950385e-01 | 3.950385e-01 | 3.911432e+00 |
| biweight | polypic_oracle | 8.960990e-02 | 2.538288e-01 | 2.538288e-01 | 1.800237e+00 |
| epanechnikov | apic_oracle | 9.670011e-02 | 2.593611e-01 | 2.593611e-01 | 1.000000e+00 |
| epanechnikov | phase3_attention | 1.837278e-01 | 3.852173e-01 | 3.852173e-01 | 1.899975e+00 |
| epanechnikov | pic_oracle | 2.493618e-01 | 4.603358e-01 | 4.603358e-01 | 2.578713e+00 |
| epanechnikov | polypic_oracle | 1.372935e-01 | 3.239458e-01 | 3.239458e-01 | 1.419786e+00 |
| quadratic_bspline | apic_oracle | 2.172539e-02 | 1.341711e-01 | 1.340190e-01 | 1.000000e+00 |
| quadratic_bspline | phase3_attention | 5.323492e-02 | 1.930716e-01 | 1.926992e-01 | 2.450355e+00 |
| quadratic_bspline | pic_oracle | 1.426222e-01 | 3.329504e-01 | 3.322172e-01 | 6.564772e+00 |
| quadratic_bspline | polypic_oracle | 6.974373e-02 | 2.151194e-01 | 2.145922e-01 | 3.210241e+00 |
| tent | apic_oracle | 6.557692e-02 | 2.185135e-01 | 2.185135e-01 | 1.000000e+00 |
| tent | phase3_attention | 1.234953e-01 | 3.082342e-01 | 3.082342e-01 | 1.883212e+00 |
| tent | pic_oracle | 2.195844e-01 | 4.319489e-01 | 4.319489e-01 | 3.348501e+00 |
| tent | polypic_oracle | 1.065957e-01 | 2.878143e-01 | 2.878143e-01 | 1.625507e+00 |

## Aggregates

| kernel | velocity | N | model | Lu | RMSE | rel_RMSE | Lu / APIC |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| biweight | iid | 40 | apic_oracle | 2.007018e-02 | 1.409605e-01 | 1.409605e-01 | 1.000000e+00 |
| biweight | iid | 40 | phase3_attention | 2.629008e-02 | 1.596069e-01 | 1.596069e-01 | 1.309907e+00 |
| biweight | iid | 40 | pic_oracle | 1.071915e-01 | 3.207696e-01 | 3.207696e-01 | 5.340833e+00 |
| biweight | iid | 40 | polypic_oracle | 4.916307e-02 | 2.155394e-01 | 2.155394e-01 | 2.449557e+00 |
| biweight | iid | 44 | apic_oracle | 2.533497e-02 | 1.585048e-01 | 1.585048e-01 | 1.000000e+00 |
| biweight | iid | 44 | phase3_attention | 2.193105e-02 | 1.456042e-01 | 1.456042e-01 | 8.656434e-01 |
| biweight | iid | 44 | pic_oracle | 9.891333e-02 | 3.101122e-01 | 3.101122e-01 | 3.904222e+00 |
| biweight | iid | 44 | polypic_oracle | 3.710988e-02 | 1.876758e-01 | 1.876758e-01 | 1.464769e+00 |
| biweight | iid | 48 | apic_oracle | 1.996630e-02 | 1.406171e-01 | 1.406171e-01 | 1.000000e+00 |
| biweight | iid | 48 | phase3_attention | 1.420431e-02 | 1.172503e-01 | 1.172503e-01 | 7.114142e-01 |
| biweight | iid | 48 | pic_oracle | 5.722378e-02 | 2.329892e-01 | 2.329892e-01 | 2.866018e+00 |
| biweight | iid | 48 | polypic_oracle | 1.628041e-02 | 1.175998e-01 | 1.175998e-01 | 8.153944e-01 |
| biweight | iid | 52 | apic_oracle | 1.316378e-02 | 1.116559e-01 | 1.116559e-01 | 1.000000e+00 |
| biweight | iid | 52 | phase3_attention | 8.861043e-03 | 9.299908e-02 | 9.299908e-02 | 6.731384e-01 |
| biweight | iid | 52 | pic_oracle | 2.377170e-02 | 1.475978e-01 | 1.475978e-01 | 1.805842e+00 |
| biweight | iid | 52 | polypic_oracle | 3.097817e-03 | 4.994717e-02 | 4.994717e-02 | 2.353289e-01 |
| biweight | iid | 56 | apic_oracle | 2.133987e-02 | 1.449380e-01 | 1.449380e-01 | 1.000000e+00 |
| biweight | iid | 56 | phase3_attention | 1.044443e-02 | 1.009135e-01 | 1.009135e-01 | 4.894326e-01 |
| biweight | iid | 56 | pic_oracle | 4.424513e-02 | 2.070740e-01 | 2.070740e-01 | 2.073355e+00 |
| biweight | iid | 56 | polypic_oracle | 7.519857e-03 | 8.348734e-02 | 8.348734e-02 | 3.523853e-01 |
| biweight | iid | 60 | apic_oracle | 1.376376e-02 | 1.161471e-01 | 1.161471e-01 | 1.000000e+00 |
| biweight | iid | 60 | phase3_attention | 7.497725e-03 | 8.609629e-02 | 8.609629e-02 | 5.447439e-01 |
| biweight | iid | 60 | pic_oracle | 2.612517e-02 | 1.593940e-01 | 1.593940e-01 | 1.898113e+00 |
| biweight | iid | 60 | polypic_oracle | 3.762781e-03 | 5.972822e-02 | 5.972822e-02 | 2.733832e-01 |
| biweight | iid | 64 | apic_oracle | 1.449560e-02 | 1.197753e-01 | 1.197753e-01 | 1.000000e+00 |
| biweight | iid | 64 | phase3_attention | 7.224354e-03 | 8.405970e-02 | 8.405970e-02 | 4.983827e-01 |
| biweight | iid | 64 | pic_oracle | 2.616695e-02 | 1.602934e-01 | 1.602934e-01 | 1.805166e+00 |
| biweight | iid | 64 | polypic_oracle | 3.231484e-03 | 5.549280e-02 | 5.549280e-02 | 2.229287e-01 |
| biweight | ood | 40 | apic_oracle | 2.663865e-01 | 5.000129e-01 | 5.000129e-01 | 1.000000e+00 |
| biweight | ood | 40 | phase3_attention | 4.540015e-01 | 6.636941e-01 | 6.636941e-01 | 1.704296e+00 |
| biweight | ood | 40 | pic_oracle | 5.240779e-01 | 7.189692e-01 | 7.189692e-01 | 1.967359e+00 |
| biweight | ood | 40 | polypic_oracle | 1.308906e-01 | 3.560496e-01 | 3.560496e-01 | 4.913559e-01 |
| biweight | ood | 44 | apic_oracle | 1.491021e-01 | 3.665127e-01 | 3.665127e-01 | 1.000000e+00 |
| biweight | ood | 44 | phase3_attention | 2.848754e-01 | 5.267788e-01 | 5.267788e-01 | 1.910607e+00 |
| biweight | ood | 44 | pic_oracle | 3.966106e-01 | 6.283078e-01 | 6.283078e-01 | 2.659994e+00 |
| biweight | ood | 44 | polypic_oracle | 1.421164e-01 | 3.667489e-01 | 3.667489e-01 | 9.531486e-01 |
| biweight | ood | 48 | apic_oracle | 7.250911e-02 | 2.654371e-01 | 2.654371e-01 | 1.000000e+00 |
| biweight | ood | 48 | phase3_attention | 1.952933e-01 | 4.377169e-01 | 4.377169e-01 | 2.693363e+00 |
| biweight | ood | 48 | pic_oracle | 3.269504e-01 | 5.697123e-01 | 5.697123e-01 | 4.509094e+00 |
| biweight | ood | 48 | polypic_oracle | 1.626764e-01 | 4.022989e-01 | 4.022989e-01 | 2.243531e+00 |
| biweight | ood | 52 | apic_oracle | 3.675175e-02 | 1.851064e-01 | 1.851064e-01 | 1.000000e+00 |
| biweight | ood | 52 | phase3_attention | 1.361523e-01 | 3.580982e-01 | 3.580982e-01 | 3.704648e+00 |
| biweight | ood | 52 | pic_oracle | 3.197757e-01 | 5.606968e-01 | 5.606968e-01 | 8.700967e+00 |
| biweight | ood | 52 | polypic_oracle | 1.871543e-01 | 4.296036e-01 | 4.296036e-01 | 5.092393e+00 |
| biweight | ood | 56 | apic_oracle | 1.850905e-02 | 1.334436e-01 | 1.334436e-01 | 1.000000e+00 |
| biweight | ood | 56 | phase3_attention | 1.118030e-01 | 3.289816e-01 | 3.289816e-01 | 6.040454e+00 |
| biweight | ood | 56 | pic_oracle | 2.743748e-01 | 5.205480e-01 | 5.205480e-01 | 1.482382e+01 |
| biweight | ood | 56 | polypic_oracle | 1.780415e-01 | 4.193218e-01 | 4.193218e-01 | 9.619162e+00 |
| biweight | ood | 60 | apic_oracle | 1.533741e-02 | 1.227312e-01 | 1.227312e-01 | 1.000000e+00 |
| biweight | ood | 60 | phase3_attention | 9.894168e-02 | 3.123708e-01 | 3.123708e-01 | 6.451003e+00 |
| biweight | ood | 60 | pic_oracle | 2.732754e-01 | 5.207207e-01 | 5.207207e-01 | 1.781757e+01 |
| biweight | ood | 60 | polypic_oracle | 1.804800e-01 | 4.233071e-01 | 4.233071e-01 | 1.176731e+01 |
| biweight | ood | 64 | apic_oracle | 1.014395e-02 | 9.712463e-02 | 9.712463e-02 | 1.000000e+00 |
| biweight | ood | 64 | phase3_attention | 8.092010e-02 | 2.804611e-01 | 2.804611e-01 | 7.977178e+00 |
| biweight | ood | 64 | pic_oracle | 2.270741e-01 | 4.733536e-01 | 4.733536e-01 | 2.238518e+01 |
| biweight | ood | 64 | polypic_oracle | 1.530141e-01 | 3.868034e-01 | 3.868034e-01 | 1.508427e+01 |
| epanechnikov | iid | 40 | apic_oracle | 2.200548e-02 | 1.465371e-01 | 1.465371e-01 | 1.000000e+00 |
| epanechnikov | iid | 40 | phase3_attention | 9.932836e-02 | 3.124433e-01 | 3.124433e-01 | 4.513800e+00 |
| epanechnikov | iid | 40 | pic_oracle | 1.629550e-01 | 3.996587e-01 | 3.996587e-01 | 7.405200e+00 |
| epanechnikov | iid | 40 | polypic_oracle | 9.332717e-02 | 3.001323e-01 | 3.001323e-01 | 4.241087e+00 |
| epanechnikov | iid | 44 | apic_oracle | 2.350648e-02 | 1.518716e-01 | 1.518716e-01 | 1.000000e+00 |
| epanechnikov | iid | 44 | phase3_attention | 7.478600e-02 | 2.689460e-01 | 2.689460e-01 | 3.181506e+00 |
| epanechnikov | iid | 44 | pic_oracle | 1.359098e-01 | 3.632439e-01 | 3.632439e-01 | 5.781801e+00 |
| epanechnikov | iid | 44 | polypic_oracle | 6.770229e-02 | 2.521071e-01 | 2.521071e-01 | 2.880154e+00 |
| epanechnikov | iid | 48 | apic_oracle | 2.585118e-02 | 1.590573e-01 | 1.590573e-01 | 1.000000e+00 |
| epanechnikov | iid | 48 | phase3_attention | 4.886527e-02 | 2.095711e-01 | 2.095711e-01 | 1.890253e+00 |
| epanechnikov | iid | 48 | pic_oracle | 7.977509e-02 | 2.713181e-01 | 2.713181e-01 | 3.085937e+00 |
| epanechnikov | iid | 48 | polypic_oracle | 2.622123e-02 | 1.457826e-01 | 1.457826e-01 | 1.014315e+00 |
| epanechnikov | iid | 52 | apic_oracle | 2.722283e-02 | 1.645516e-01 | 1.645516e-01 | 1.000000e+00 |
| epanechnikov | iid | 52 | phase3_attention | 5.103530e-02 | 2.242715e-01 | 2.242715e-01 | 1.874725e+00 |
| epanechnikov | iid | 52 | pic_oracle | 9.099528e-02 | 2.999892e-01 | 2.999892e-01 | 3.342610e+00 |
| epanechnikov | iid | 52 | polypic_oracle | 3.003246e-02 | 1.712940e-01 | 1.712940e-01 | 1.103209e+00 |
| epanechnikov | iid | 56 | apic_oracle | 2.600452e-02 | 1.599098e-01 | 1.599098e-01 | 1.000000e+00 |
| epanechnikov | iid | 56 | phase3_attention | 3.840292e-02 | 1.909771e-01 | 1.909771e-01 | 1.476779e+00 |
| epanechnikov | iid | 56 | pic_oracle | 7.095113e-02 | 2.579462e-01 | 2.579462e-01 | 2.728415e+00 |
| epanechnikov | iid | 56 | polypic_oracle | 1.927027e-02 | 1.267276e-01 | 1.267276e-01 | 7.410354e-01 |
| epanechnikov | iid | 60 | apic_oracle | 2.119456e-02 | 1.428366e-01 | 1.428366e-01 | 1.000000e+00 |
| epanechnikov | iid | 60 | phase3_attention | 2.661807e-02 | 1.574635e-01 | 1.574635e-01 | 1.255892e+00 |
| epanechnikov | iid | 60 | pic_oracle | 4.773708e-02 | 2.105767e-01 | 2.105767e-01 | 2.252327e+00 |
| epanechnikov | iid | 60 | polypic_oracle | 9.780719e-03 | 9.094207e-02 | 9.094207e-02 | 4.614731e-01 |
| epanechnikov | iid | 64 | apic_oracle | 1.664108e-02 | 1.281529e-01 | 1.281529e-01 | 1.000000e+00 |
| epanechnikov | iid | 64 | phase3_attention | 1.951801e-02 | 1.373321e-01 | 1.373321e-01 | 1.172881e+00 |
| epanechnikov | iid | 64 | pic_oracle | 3.522028e-02 | 1.846868e-01 | 1.846868e-01 | 2.116466e+00 |
| epanechnikov | iid | 64 | polypic_oracle | 6.459776e-03 | 7.691812e-02 | 7.691812e-02 | 3.881825e-01 |
| epanechnikov | ood | 40 | apic_oracle | 3.949244e-01 | 6.268198e-01 | 6.268198e-01 | 1.000000e+00 |
| epanechnikov | ood | 40 | phase3_attention | 4.016127e-01 | 6.336484e-01 | 6.336484e-01 | 1.016935e+00 |
| epanechnikov | ood | 40 | pic_oracle | 4.572895e-01 | 6.759088e-01 | 6.759088e-01 | 1.157916e+00 |
| epanechnikov | ood | 40 | polypic_oracle | 2.542608e-01 | 4.903343e-01 | 4.903343e-01 | 6.438215e-01 |
| epanechnikov | ood | 44 | apic_oracle | 3.767497e-01 | 6.032915e-01 | 6.032915e-01 | 1.000000e+00 |
| epanechnikov | ood | 44 | phase3_attention | 4.374194e-01 | 6.609674e-01 | 6.609674e-01 | 1.161034e+00 |
| epanechnikov | ood | 44 | pic_oracle | 5.142692e-01 | 7.171056e-01 | 7.171056e-01 | 1.365015e+00 |
| epanechnikov | ood | 44 | polypic_oracle | 1.866402e-01 | 4.282434e-01 | 4.282434e-01 | 4.953956e-01 |
| epanechnikov | ood | 48 | apic_oracle | 1.394119e-01 | 3.587537e-01 | 3.587537e-01 | 1.000000e+00 |
| epanechnikov | ood | 48 | phase3_attention | 3.021979e-01 | 5.481521e-01 | 5.481521e-01 | 2.167662e+00 |
| epanechnikov | ood | 48 | pic_oracle | 4.019513e-01 | 6.332656e-01 | 6.332656e-01 | 2.883193e+00 |
| epanechnikov | ood | 48 | polypic_oracle | 2.280459e-01 | 4.720580e-01 | 4.720580e-01 | 1.635771e+00 |
| epanechnikov | ood | 52 | apic_oracle | 1.359282e-01 | 3.588873e-01 | 3.588873e-01 | 1.000000e+00 |
| epanechnikov | ood | 52 | phase3_attention | 3.376002e-01 | 5.752600e-01 | 5.752600e-01 | 2.483666e+00 |
| epanechnikov | ood | 52 | pic_oracle | 4.508050e-01 | 6.690834e-01 | 6.690834e-01 | 3.316494e+00 |
| epanechnikov | ood | 52 | polypic_oracle | 2.606424e-01 | 5.028155e-01 | 5.028155e-01 | 1.917501e+00 |
| epanechnikov | ood | 56 | apic_oracle | 7.381836e-02 | 2.713316e-01 | 2.713316e-01 | 1.000000e+00 |
| epanechnikov | ood | 56 | phase3_attention | 2.769383e-01 | 5.258410e-01 | 5.258410e-01 | 3.751618e+00 |
| epanechnikov | ood | 56 | pic_oracle | 3.780409e-01 | 6.143413e-01 | 6.143413e-01 | 5.121232e+00 |
| epanechnikov | ood | 56 | polypic_oracle | 2.478614e-01 | 4.961831e-01 | 4.961831e-01 | 3.357720e+00 |
| epanechnikov | ood | 60 | apic_oracle | 4.692061e-02 | 2.113122e-01 | 2.113122e-01 | 1.000000e+00 |
| epanechnikov | ood | 60 | phase3_attention | 2.696715e-01 | 5.184498e-01 | 5.184498e-01 | 5.747399e+00 |
| epanechnikov | ood | 60 | pic_oracle | 3.745206e-01 | 6.109025e-01 | 6.109025e-01 | 7.982006e+00 |
| epanechnikov | ood | 60 | polypic_oracle | 2.829079e-01 | 5.304086e-01 | 5.304086e-01 | 6.029502e+00 |
| epanechnikov | ood | 64 | apic_oracle | 2.362218e-02 | 1.477424e-01 | 1.477424e-01 | 1.000000e+00 |
| epanechnikov | ood | 64 | phase3_attention | 1.881954e-01 | 4.297185e-01 | 4.297185e-01 | 7.966893e+00 |
| epanechnikov | ood | 64 | pic_oracle | 2.906455e-01 | 5.366748e-01 | 5.366748e-01 | 1.230393e+01 |
| epanechnikov | ood | 64 | polypic_oracle | 2.089561e-01 | 4.512950e-01 | 4.512950e-01 | 8.845760e+00 |
| quadratic_bspline | iid | 40 | apic_oracle | 1.857515e-02 | 1.358935e-01 | 1.358935e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 40 | phase3_attention | 1.159079e-02 | 1.072418e-01 | 1.072418e-01 | 6.239943e-01 |
| quadratic_bspline | iid | 40 | pic_oracle | 5.916353e-02 | 2.421409e-01 | 2.421409e-01 | 3.185091e+00 |
| quadratic_bspline | iid | 40 | polypic_oracle | 1.785917e-02 | 1.319441e-01 | 1.319441e-01 | 9.614551e-01 |
| quadratic_bspline | iid | 44 | apic_oracle | 1.631992e-02 | 1.267302e-01 | 1.267302e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 44 | phase3_attention | 1.019363e-02 | 1.000945e-01 | 1.000945e-01 | 6.246130e-01 |
| quadratic_bspline | iid | 44 | pic_oracle | 4.057260e-02 | 1.982776e-01 | 1.982776e-01 | 2.486079e+00 |
| quadratic_bspline | iid | 44 | polypic_oracle | 9.179518e-03 | 9.204249e-02 | 9.204249e-02 | 5.624733e-01 |
| quadratic_bspline | iid | 48 | apic_oracle | 1.906229e-02 | 1.378789e-01 | 1.378789e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 48 | phase3_attention | 1.275889e-02 | 1.128800e-01 | 1.128800e-01 | 6.693260e-01 |
| quadratic_bspline | iid | 48 | pic_oracle | 4.400236e-02 | 2.092229e-01 | 2.092229e-01 | 2.308346e+00 |
| quadratic_bspline | iid | 48 | polypic_oracle | 9.108377e-03 | 9.491419e-02 | 9.491419e-02 | 4.778218e-01 |
| quadratic_bspline | iid | 52 | apic_oracle | 1.173438e-02 | 1.071346e-01 | 1.071346e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 52 | phase3_attention | 1.226724e-02 | 1.104014e-01 | 1.104014e-01 | 1.045410e+00 |
| quadratic_bspline | iid | 52 | pic_oracle | 2.178074e-02 | 1.454796e-01 | 1.454796e-01 | 1.856148e+00 |
| quadratic_bspline | iid | 52 | polypic_oracle | 2.953152e-03 | 5.289672e-02 | 5.289672e-02 | 2.516666e-01 |
| quadratic_bspline | iid | 56 | apic_oracle | 1.325967e-02 | 1.114372e-01 | 1.114372e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 56 | phase3_attention | 1.121002e-02 | 1.040580e-01 | 1.040580e-01 | 8.454217e-01 |
| quadratic_bspline | iid | 56 | pic_oracle | 2.300702e-02 | 1.451804e-01 | 1.451804e-01 | 1.735112e+00 |
| quadratic_bspline | iid | 56 | polypic_oracle | 2.591017e-03 | 4.649085e-02 | 4.649085e-02 | 1.954058e-01 |
| quadratic_bspline | iid | 60 | apic_oracle | 1.116056e-02 | 1.043945e-01 | 1.043945e-01 | 1.000000e+00 |
| quadratic_bspline | iid | 60 | phase3_attention | 1.164091e-02 | 1.068614e-01 | 1.068614e-01 | 1.043039e+00 |
| quadratic_bspline | iid | 60 | pic_oracle | 1.877374e-02 | 1.349569e-01 | 1.349569e-01 | 1.682150e+00 |
| quadratic_bspline | iid | 60 | polypic_oracle | 1.899312e-03 | 4.246978e-02 | 4.246978e-02 | 1.701807e-01 |
| quadratic_bspline | iid | 64 | apic_oracle | 9.097033e-03 | 9.435767e-02 | 9.435767e-02 | 1.000000e+00 |
| quadratic_bspline | iid | 64 | phase3_attention | 9.956182e-03 | 9.929444e-02 | 9.929444e-02 | 1.094443e+00 |
| quadratic_bspline | iid | 64 | pic_oracle | 1.380780e-02 | 1.158917e-01 | 1.158917e-01 | 1.517836e+00 |
| quadratic_bspline | iid | 64 | polypic_oracle | 9.763588e-04 | 3.037352e-02 | 3.037352e-02 | 1.073272e-01 |
| quadratic_bspline | ood | 40 | apic_oracle | 7.822531e-02 | 2.668081e-01 | 2.668081e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 40 | phase3_attention | 2.150884e-01 | 4.594791e-01 | 4.594791e-01 | 2.749601e+00 |
| quadratic_bspline | ood | 40 | pic_oracle | 3.590941e-01 | 5.979275e-01 | 5.979275e-01 | 4.590510e+00 |
| quadratic_bspline | ood | 40 | polypic_oracle | 1.490563e-01 | 3.793365e-01 | 3.793365e-01 | 1.905474e+00 |
| quadratic_bspline | ood | 44 | apic_oracle | 5.308498e-02 | 2.143867e-01 | 2.143867e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 44 | phase3_attention | 1.835502e-01 | 4.144072e-01 | 4.144072e-01 | 3.457667e+00 |
| quadratic_bspline | ood | 44 | pic_oracle | 3.530879e-01 | 5.884779e-01 | 5.884779e-01 | 6.651371e+00 |
| quadratic_bspline | ood | 44 | polypic_oracle | 1.667670e-01 | 4.070190e-01 | 4.070190e-01 | 3.141510e+00 |
| quadratic_bspline | ood | 48 | apic_oracle | 2.633264e-02 | 1.540331e-01 | 1.519044e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 48 | phase3_attention | 1.059044e-01 | 3.175776e-01 | 3.123641e-01 | 4.021793e+00 |
| quadratic_bspline | ood | 48 | pic_oracle | 2.680469e-01 | 5.153382e-01 | 5.050732e-01 | 1.017926e+01 |
| quadratic_bspline | ood | 48 | polypic_oracle | 1.372880e-01 | 3.697844e-01 | 3.624047e-01 | 5.213606e+00 |
| quadratic_bspline | ood | 52 | apic_oracle | 1.265695e-02 | 1.110786e-01 | 1.110786e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 52 | phase3_attention | 6.964894e-02 | 2.569460e-01 | 2.569460e-01 | 5.502824e+00 |
| quadratic_bspline | ood | 52 | pic_oracle | 2.540107e-01 | 5.017311e-01 | 5.017311e-01 | 2.006887e+01 |
| quadratic_bspline | ood | 52 | polypic_oracle | 1.617693e-01 | 3.983441e-01 | 3.983441e-01 | 1.278107e+01 |
| quadratic_bspline | ood | 56 | apic_oracle | 1.250674e-02 | 1.108537e-01 | 1.108537e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 56 | phase3_attention | 4.257482e-02 | 2.036853e-01 | 2.036853e-01 | 3.404149e+00 |
| quadratic_bspline | ood | 56 | pic_oracle | 2.082135e-01 | 4.550052e-01 | 4.550052e-01 | 1.664810e+01 |
| quadratic_bspline | ood | 56 | polypic_oracle | 1.256397e-01 | 3.529547e-01 | 3.529547e-01 | 1.004575e+01 |
| quadratic_bspline | ood | 60 | apic_oracle | 8.440099e-03 | 8.779818e-02 | 8.779818e-02 | 1.000000e+00 |
| quadratic_bspline | ood | 60 | phase3_attention | 2.621043e-02 | 1.596618e-01 | 1.596618e-01 | 3.105465e+00 |
| quadratic_bspline | ood | 60 | pic_oracle | 1.649938e-01 | 4.020355e-01 | 4.020355e-01 | 1.954880e+01 |
| quadratic_bspline | ood | 60 | polypic_oracle | 9.759606e-02 | 3.073633e-01 | 3.073633e-01 | 1.156338e+01 |
| quadratic_bspline | ood | 64 | apic_oracle | 1.369970e-02 | 1.156097e-01 | 1.156097e-01 | 1.000000e+00 |
| quadratic_bspline | ood | 64 | phase3_attention | 2.269402e-02 | 1.504134e-01 | 1.504134e-01 | 1.656534e+00 |
| quadratic_bspline | ood | 64 | pic_oracle | 1.681564e-01 | 4.096409e-01 | 4.096409e-01 | 1.227445e+01 |
| quadratic_bspline | ood | 64 | polypic_oracle | 9.372896e-02 | 3.057375e-01 | 3.057375e-01 | 6.841678e+00 |
| tent | iid | 40 | apic_oracle | 1.939095e-02 | 1.374385e-01 | 1.374385e-01 | 1.000000e+00 |
| tent | iid | 40 | phase3_attention | 5.949243e-02 | 2.424966e-01 | 2.424966e-01 | 3.068051e+00 |
| tent | iid | 40 | pic_oracle | 1.637844e-01 | 4.035412e-01 | 4.035412e-01 | 8.446431e+00 |
| tent | iid | 40 | polypic_oracle | 8.953093e-02 | 2.965705e-01 | 2.965705e-01 | 4.617149e+00 |
| tent | iid | 44 | apic_oracle | 2.032199e-02 | 1.419247e-01 | 1.419247e-01 | 1.000000e+00 |
| tent | iid | 44 | phase3_attention | 2.713355e-02 | 1.642079e-01 | 1.642079e-01 | 1.335182e+00 |
| tent | iid | 44 | pic_oracle | 8.349434e-02 | 2.885296e-01 | 2.885296e-01 | 4.108571e+00 |
| tent | iid | 44 | polypic_oracle | 3.325006e-02 | 1.808769e-01 | 1.808769e-01 | 1.636162e+00 |
| tent | iid | 48 | apic_oracle | 2.414046e-02 | 1.552256e-01 | 1.552256e-01 | 1.000000e+00 |
| tent | iid | 48 | phase3_attention | 3.175991e-02 | 1.775229e-01 | 1.775229e-01 | 1.315630e+00 |
| tent | iid | 48 | pic_oracle | 9.518506e-02 | 3.070440e-01 | 3.070440e-01 | 3.942969e+00 |
| tent | iid | 48 | polypic_oracle | 3.586258e-02 | 1.878531e-01 | 1.878531e-01 | 1.485580e+00 |
| tent | iid | 52 | apic_oracle | 2.043576e-02 | 1.424818e-01 | 1.424818e-01 | 1.000000e+00 |
| tent | iid | 52 | phase3_attention | 1.951865e-02 | 1.364240e-01 | 1.364240e-01 | 9.551220e-01 |
| tent | iid | 52 | pic_oracle | 6.101217e-02 | 2.401557e-01 | 2.401557e-01 | 2.985559e+00 |
| tent | iid | 52 | polypic_oracle | 1.833310e-02 | 1.239100e-01 | 1.239100e-01 | 8.971085e-01 |
| tent | iid | 56 | apic_oracle | 2.340035e-02 | 1.514884e-01 | 1.514884e-01 | 1.000000e+00 |
| tent | iid | 56 | phase3_attention | 1.862505e-02 | 1.360191e-01 | 1.360191e-01 | 7.959305e-01 |
| tent | iid | 56 | pic_oracle | 6.106537e-02 | 2.455862e-01 | 2.455862e-01 | 2.609592e+00 |
| tent | iid | 56 | polypic_oracle | 1.515215e-02 | 1.226647e-01 | 1.226647e-01 | 6.475180e-01 |
| tent | iid | 60 | apic_oracle | 1.688626e-02 | 1.269235e-01 | 1.269235e-01 | 1.000000e+00 |
| tent | iid | 60 | phase3_attention | 1.337038e-02 | 1.139080e-01 | 1.139080e-01 | 7.917907e-01 |
| tent | iid | 60 | pic_oracle | 3.841516e-02 | 1.874630e-01 | 1.874630e-01 | 2.274936e+00 |
| tent | iid | 60 | polypic_oracle | 7.863913e-03 | 8.016645e-02 | 8.016645e-02 | 4.656990e-01 |
| tent | iid | 64 | apic_oracle | 1.768745e-02 | 1.324219e-01 | 1.324219e-01 | 1.000000e+00 |
| tent | iid | 64 | phase3_attention | 1.246733e-02 | 1.104532e-01 | 1.104532e-01 | 7.048688e-01 |
| tent | iid | 64 | pic_oracle | 3.428780e-02 | 1.837941e-01 | 1.837941e-01 | 1.938539e+00 |
| tent | iid | 64 | polypic_oracle | 5.070192e-03 | 6.994490e-02 | 6.994490e-02 | 2.866548e-01 |
| tent | ood | 40 | apic_oracle | 2.683687e-01 | 5.172378e-01 | 5.172378e-01 | 1.000000e+00 |
| tent | ood | 40 | phase3_attention | 3.108672e-01 | 5.567978e-01 | 5.567978e-01 | 1.158359e+00 |
| tent | ood | 40 | pic_oracle | 3.783999e-01 | 6.144996e-01 | 6.144996e-01 | 1.410000e+00 |
| tent | ood | 40 | polypic_oracle | 1.812949e-01 | 4.226043e-01 | 4.226044e-01 | 6.755443e-01 |
| tent | ood | 44 | apic_oracle | 1.678516e-01 | 3.959476e-01 | 3.959476e-01 | 1.000000e+00 |
| tent | ood | 44 | phase3_attention | 2.731345e-01 | 5.186985e-01 | 5.186985e-01 | 1.627238e+00 |
| tent | ood | 44 | pic_oracle | 4.186694e-01 | 6.444216e-01 | 6.444216e-01 | 2.494284e+00 |
| tent | ood | 44 | polypic_oracle | 1.660399e-01 | 4.013414e-01 | 4.013414e-01 | 9.892066e-01 |
| tent | ood | 48 | apic_oracle | 1.694176e-01 | 3.787970e-01 | 3.787970e-01 | 1.000000e+00 |
| tent | ood | 48 | phase3_attention | 2.759546e-01 | 5.133710e-01 | 5.133710e-01 | 1.628843e+00 |
| tent | ood | 48 | pic_oracle | 4.090997e-01 | 6.327267e-01 | 6.327267e-01 | 2.414742e+00 |
| tent | ood | 48 | polypic_oracle | 1.238605e-01 | 3.448248e-01 | 3.448248e-01 | 7.310960e-01 |
| tent | ood | 52 | apic_oracle | 7.737750e-02 | 2.731310e-01 | 2.731310e-01 | 1.000000e+00 |
| tent | ood | 52 | phase3_attention | 2.175422e-01 | 4.653048e-01 | 4.653048e-01 | 2.811440e+00 |
| tent | ood | 52 | pic_oracle | 3.787053e-01 | 6.141742e-01 | 6.141742e-01 | 4.894256e+00 |
| tent | ood | 52 | polypic_oracle | 1.964650e-01 | 4.393882e-01 | 4.393882e-01 | 2.539046e+00 |
| tent | ood | 56 | apic_oracle | 4.574056e-02 | 2.117869e-01 | 2.117869e-01 | 1.000000e+00 |
| tent | ood | 56 | phase3_attention | 1.773078e-01 | 4.207897e-01 | 4.207897e-01 | 3.876380e+00 |
| tent | ood | 56 | pic_oracle | 3.379432e-01 | 5.809189e-01 | 5.809189e-01 | 7.388261e+00 |
| tent | ood | 56 | polypic_oracle | 2.069416e-01 | 4.546862e-01 | 4.546862e-01 | 4.524247e+00 |
| tent | ood | 60 | apic_oracle | 3.464267e-02 | 1.854214e-01 | 1.854214e-01 | 1.000000e+00 |
| tent | ood | 60 | phase3_attention | 1.721111e-01 | 4.142194e-01 | 4.142194e-01 | 4.968181e+00 |
| tent | ood | 60 | pic_oracle | 3.409886e-01 | 5.833739e-01 | 5.833739e-01 | 9.843023e+00 |
| tent | ood | 60 | polypic_oracle | 2.239669e-01 | 4.718996e-01 | 4.718996e-01 | 6.465060e+00 |
| tent | ood | 64 | apic_oracle | 1.241521e-02 | 1.089632e-01 | 1.089632e-01 | 1.000000e+00 |
| tent | ood | 64 | phase3_attention | 1.196490e-01 | 3.450661e-01 | 3.450661e-01 | 9.637292e+00 |
| tent | ood | 64 | pic_oracle | 2.731314e-01 | 5.210551e-01 | 5.210551e-01 | 2.199974e+01 |
| tent | ood | 64 | polypic_oracle | 1.887087e-01 | 4.326685e-01 | 4.326685e-01 | 1.519980e+01 |
