"""Model 2:在 student grid 上预测并投影守恒的动量 correction。"""


import warp as wp


@wp.kernel
def raw_grid_momentum_correction(
    raw_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    raw_correction:wp.array2d(dtype=float),
    total_correction:wp.array2d(dtype=float),
    velocity_scale:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        correction_x=grid_mass[grid]*velocity_scale*wp.tanh(raw_velocity[grid,0])
        correction_y=grid_mass[grid]*velocity_scale*wp.tanh(raw_velocity[grid,1])
        raw_correction[grid,0]=correction_x
        raw_correction[grid,1]=correction_y
        batch=grid//grids_per_sample
        wp.atomic_add(total_correction,batch,0,correction_x)
        wp.atomic_add(total_correction,batch,1,correction_y)


@wp.kernel
def project_grid_momentum_correction(
    raw_correction:wp.array2d(dtype=float),
    total_correction:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    pic_momentum:wp.array2d(dtype=float),
    correction:wp.array2d(dtype=float),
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
        mass_fraction=grid_mass[grid]/(total_mass+mass_eps)
        correction_x=raw_correction[grid,0]-mass_fraction*total_correction[batch,0]
        correction_y=raw_correction[grid,1]-mass_fraction*total_correction[batch,1]
        momentum_x=pic_momentum[grid,0]+correction_x
        momentum_y=pic_momentum[grid,1]+correction_y
        correction[grid,0]=correction_x
        correction[grid,1]=correction_y
        grid_momentum[grid,0]=momentum_x
        grid_momentum[grid,1]=momentum_y
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=momentum_x*inverse_mass
        grid_velocity[grid,1]=momentum_y*inverse_mass


@wp.kernel
def grid_correction_regularizer(
    correction:wp.array2d(dtype=float),
    regularizer:wp.array(dtype=float),
    momentum_scale:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        correction_x=correction[grid,0]/momentum_scale
        correction_y=correction[grid,1]/momentum_scale
        batch=grid//grids_per_sample
        wp.atomic_add(
            regularizer,batch,
            (correction_x*correction_x+correction_y*correction_y)
            /float(grids_per_sample),
        )


class Model2:
    name="model2"

    def __init__(self,mlp_factory,cnn_factory,device,seed):
        self.device=wp.get_device(device)
        self.cnn=cnn_factory(
            20,16,device=self.device,seed=seed
        )
        self.decoder=mlp_factory(
            [16,32,32,2],device=self.device,seed=seed+100,zero_last=True
        )

    def parameters(self):
        return self.cnn.parameters()+self.decoder.parameters()

    def forward(self,context):
        grid_features=context.grid_features()
        grid_context=self.cnn(grid_features)
        raw_velocity=self.decoder(grid_context.reshape((context.num_grids,16)))
        raw_correction=wp.empty(
            (context.num_grids,2),dtype=float,device=self.device,requires_grad=True
        )
        total_correction=wp.zeros(
            (context.batch_size,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        correction=wp.empty(
            (context.num_grids,2),dtype=float,device=self.device,requires_grad=True
        )
        grid_momentum=wp.empty(
            (context.num_grids,2),dtype=float,device=self.device,requires_grad=True
        )
        grid_velocity=wp.empty(
            (context.num_grids,2),dtype=float,device=self.device,requires_grad=True
        )
        regularizer=wp.zeros(
            context.batch_size,dtype=float,device=self.device,requires_grad=True
        )
        wp.launch(
            raw_grid_momentum_correction,
            dim=context.num_grids,
            inputs=[
                raw_velocity,
                context.grid_mass,
                raw_correction,
                total_correction,
                context.velocity_scale,
                context.grids_per_sample,
                context.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            project_grid_momentum_correction,
            dim=context.num_grids,
            inputs=[
                raw_correction,
                total_correction,
                context.grid_mass,
                context.pic_momentum,
                correction,
                grid_momentum,
                grid_velocity,
                context.total_mass,
                context.mass_eps,
                context.grids_per_sample,
                context.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            grid_correction_regularizer,
            dim=context.num_grids,
            inputs=[
                correction,
                regularizer,
                context.momentum_scale,
                context.grids_per_sample,
                context.num_grids,
            ],
            device=self.device,
        )
        return {
            "momentum":grid_momentum,
            "velocity":grid_velocity,
            "regularizer":regularizer,
            "correction":correction,
            "raw_total_correction":total_correction,
        }
