"""Phase 4 Model 1:使用局部粒子速度梯度增强的learned P2G。"""

import warp as wp


@wp.kernel
def raw_grid_velocity_correction(
    raw_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    raw_delta_velocity:wp.array2d(dtype=float),
    total_delta_momentum:wp.array2d(dtype=float),
    velocity_scale:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        delta_x=velocity_scale*wp.tanh(raw_velocity[grid,0])
        delta_y=velocity_scale*wp.tanh(raw_velocity[grid,1])
        raw_delta_velocity[grid,0]=delta_x
        raw_delta_velocity[grid,1]=delta_y
        batch=grid//grids_per_sample
        wp.atomic_add(
            total_delta_momentum,batch,0,grid_mass[grid]*delta_x
        )
        wp.atomic_add(
            total_delta_momentum,batch,1,grid_mass[grid]*delta_y
        )


@wp.kernel
def project_grid_velocity_correction(
    raw_delta_velocity:wp.array2d(dtype=float),
    total_delta_momentum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    pic_momentum:wp.array2d(dtype=float),
    delta_velocity:wp.array2d(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    total_mass:float,
    mass_eps:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        batch=grid//grids_per_sample
        mean_x=total_delta_momentum[batch,0]/(total_mass+mass_eps)
        mean_y=total_delta_momentum[batch,1]/(total_mass+mass_eps)
        delta_x=raw_delta_velocity[grid,0]-mean_x
        delta_y=raw_delta_velocity[grid,1]-mean_y
        momentum_x=pic_momentum[grid,0]+grid_mass[grid]*delta_x
        momentum_y=pic_momentum[grid,1]+grid_mass[grid]*delta_y
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        delta_velocity[grid,0]=delta_x
        delta_velocity[grid,1]=delta_y
        grid_momentum[grid,0]=momentum_x
        grid_momentum[grid,1]=momentum_y
        grid_velocity[grid,0]=momentum_x*inverse_mass
        grid_velocity[grid,1]=momentum_y*inverse_mass


class Model1:
    name="model1"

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
