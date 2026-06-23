"""Phase 4 Model 2:使用梯度增强edge context的grid decoder learned P2G。"""

import warp as wp

from diff.phase4.model1 import project_grid_velocity_correction
from diff.phase4.model1 import raw_grid_velocity_correction


class Model2:
    name="model2"

    def __init__(self,mlp_factory,device,seed):
        self.device=wp.get_device(device)
        self.decoder=mlp_factory(
            [35,32,32,2],
            device=self.device,
            seed=seed,
            zero_last=True,
        )

    def parameters(self):
        return self.decoder.parameters()

    def forward(self,context):
        grid_features=context.model1_grid_features()
        raw_velocity=self.decoder(grid_features)
        raw_delta_velocity=wp.empty(
            (context.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        total_delta_momentum=wp.zeros(
            (context.batch_size,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        delta_velocity=wp.empty(
            (context.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_momentum=wp.empty(
            (context.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_velocity=wp.empty(
            (context.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            raw_grid_velocity_correction,
            dim=context.num_grids,
            inputs=[
                raw_velocity,
                context.state.grid_mass,
                raw_delta_velocity,
                total_delta_momentum,
                context.delta_velocity_scale,
                context.grids_per_sample,
                context.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            project_grid_velocity_correction,
            dim=context.num_grids,
            inputs=[
                raw_delta_velocity,
                total_delta_momentum,
                context.state.grid_mass,
                context.state.pic_momentum,
                delta_velocity,
                grid_momentum,
                grid_velocity,
                context.total_mass,
                context.mass_eps,
                context.grids_per_sample,
                context.num_grids,
            ],
            device=self.device,
        )
        return {
            "momentum":grid_momentum,
            "velocity":grid_velocity,
            "delta_velocity":delta_velocity,
            "raw_total_delta_momentum":total_delta_momentum,
        }
