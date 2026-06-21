"""Model 2:在粒子上预测额外速度和affine矩阵后执行P2G。"""

import warp as wp


@wp.kernel
def decode_particle_output(
    raw_output:wp.array2d(dtype=float),
    raw_delta_velocity:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    total_delta_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    velocity_scale:float,
    affine_scale:float,
    particles_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        delta=velocity_scale*wp.vec2(
            wp.tanh(raw_output[particle,0]),
            wp.tanh(raw_output[particle,1]),
        )
        affine=affine_scale*wp.mat22(
            wp.tanh(raw_output[particle,2]),
            wp.tanh(raw_output[particle,3]),
            wp.tanh(raw_output[particle,4]),
            wp.tanh(raw_output[particle,5]),
        )
        raw_delta_velocity[particle]=delta
        particle_affine[particle]=affine
        batch=particle//particles_per_sample
        wp.atomic_add(
            total_delta_momentum,batch,0,particle_mass*delta[0]
        )
        wp.atomic_add(
            total_delta_momentum,batch,1,particle_mass*delta[1]
        )


@wp.kernel
def project_particle_velocity(
    raw_delta_velocity:wp.array(dtype=wp.vec2),
    total_delta_momentum:wp.array2d(dtype=float),
    delta_velocity:wp.array(dtype=wp.vec2),
    total_mass:float,
    mass_eps:float,
    particles_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        batch=particle//particles_per_sample
        mean_delta=wp.vec2(
            total_delta_momentum[batch,0],total_delta_momentum[batch,1]
        )/(total_mass+mass_eps)
        delta_velocity[particle]=raw_delta_velocity[particle]-mean_delta


@wp.kernel
def scatter_affine_p2g(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    delta_velocity:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=(
                    (cell_y+offset_y+grid_len)%grid_len*grid_len
                    +(cell_x+offset_x+grid_len)%grid_len
                )
                displacement=grid_pos[local_grid]-particle_pos[particle]
                displacement[0]-=wp.floor(displacement[0]+0.5)
                displacement[1]-=wp.floor(displacement[1]+0.5)
                normalized=displacement/grid_size
                abs_x=wp.abs(normalized[0])
                abs_y=wp.abs(normalized[1])
                weight_x=0.0
                weight_y=0.0
                if abs_x<0.5:
                    weight_x=0.75-abs_x*abs_x
                elif abs_x<1.5:
                    weight_x=0.5*(1.5-abs_x)*(1.5-abs_x)
                if abs_y<0.5:
                    weight_y=0.75-abs_y*abs_y
                elif abs_y<1.5:
                    weight_y=0.5*(1.5-abs_y)*(1.5-abs_y)
                weight=weight_x*weight_y
                velocity=(
                    particle_vel[particle]
                    +delta_velocity[particle]
                    +particle_affine[particle]*displacement
                )
                weighted_mass=particle_mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(
                    grid_momentum,grid,0,weighted_mass*velocity[0]
                )
                wp.atomic_add(
                    grid_momentum,grid,1,weighted_mass*velocity[1]
                )


@wp.kernel
def normalize_grid_momentum(
    grid_momentum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
        grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass


class Model2:
    name="model2"

    def __init__(self,mlp_factory,device,seed):
        self.device=wp.get_device(device)
        self.decoder=mlp_factory(
            [32,32,32,6],
            device=self.device,
            seed=seed,
            zero_last=True,
        )

    def parameters(self):
        return self.decoder.parameters()

    def forward(self,context):
        decoder_input=context.concatenate(
            context.particle_latent,context.edge_context
        )
        raw_output=self.decoder(decoder_input)
        raw_delta_velocity=wp.empty(
            context.num_particles,
            dtype=wp.vec2,
            device=self.device,
            requires_grad=True,
        )
        delta_velocity=wp.empty(
            context.num_particles,
            dtype=wp.vec2,
            device=self.device,
            requires_grad=True,
        )
        particle_affine=wp.empty(
            context.num_particles,
            dtype=wp.mat22,
            device=self.device,
            requires_grad=True,
        )
        total_delta_momentum=wp.zeros(
            (context.batch_size,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_momentum=wp.zeros(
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
            decode_particle_output,
            dim=context.num_particles,
            inputs=[
                raw_output,
                raw_delta_velocity,
                particle_affine,
                total_delta_momentum,
                context.mass,
                context.delta_velocity_scale,
                context.affine_scale,
                context.particles_per_sample,
                context.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            project_particle_velocity,
            dim=context.num_particles,
            inputs=[
                raw_delta_velocity,
                total_delta_momentum,
                delta_velocity,
                context.total_mass,
                context.mass_eps,
                context.particles_per_sample,
                context.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            scatter_affine_p2g,
            dim=context.num_particles,
            inputs=[
                context.state.particle_pos,
                context.state.particle_vel,
                delta_velocity,
                particle_affine,
                context.state.grid_idx,
                context.state.grid_pos,
                grid_momentum,
                context.mass,
                context.grid_size,
                context.grid_len,
                context.grids_per_sample,
                context.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_grid_momentum,
            dim=context.num_grids,
            inputs=[
                grid_momentum,
                context.state.grid_mass,
                grid_velocity,
                context.mass_eps,
                context.num_grids,
            ],
            device=self.device,
        )
        return {
            "momentum":grid_momentum,
            "velocity":grid_velocity,
            "delta_velocity":delta_velocity,
            "affine":particle_affine,
            "raw_total_delta_momentum":total_delta_momentum,
        }
