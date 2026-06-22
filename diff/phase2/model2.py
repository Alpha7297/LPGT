"""Model 2:在grid上预测affine矩阵并分散动量守恒的一阶残差。"""

import warp as wp

import kernels


@wp.kernel
def decode_grid_affine(
    raw_output:wp.array2d(dtype=float),
    grid_affine:wp.array(dtype=wp.mat22),
    affine_scale:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        grid_affine[grid]=affine_scale*wp.mat22(
            wp.tanh(raw_output[grid,0]),
            wp.tanh(raw_output[grid,1]),
            wp.tanh(raw_output[grid,2]),
            wp.tanh(raw_output[grid,3]),
        )


@wp.kernel
def gather_affine_velocity_residual(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_affine:wp.array(dtype=wp.mat22),
    raw_delta_velocity:wp.array(dtype=wp.vec2),
    total_delta_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    particles_per_sample:int,
    mass_eps:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        delta=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=kernels.grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len,grid_len
                )
                displacement=kernels.periodic_diff(
                    particle_pos[particle],grid_pos[local_grid],1.0,1.0
                )
                normalized=displacement/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])
                    *kernels.interpolation_kernel(normalized[1])
                )
                delta+=weight*grid_affine[
                    grid_base+local_grid
                ]*displacement
                weight_sum+=weight
        delta/=wp.max(weight_sum,mass_eps)
        raw_delta_velocity[particle]=delta
        batch=particle//particles_per_sample
        wp.atomic_add(
            total_delta_momentum,batch,0,particle_mass*delta[0]
        )
        wp.atomic_add(
            total_delta_momentum,batch,1,particle_mass*delta[1]
        )


@wp.kernel
def apply_affine_velocity_residual(
    pic_particle_velocity:wp.array(dtype=wp.vec2),
    raw_delta_velocity:wp.array(dtype=wp.vec2),
    total_delta_momentum:wp.array2d(dtype=float),
    delta_velocity:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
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
        projected_delta=raw_delta_velocity[particle]-mean_delta
        delta_velocity[particle]=projected_delta
        particle_velocity[particle]=(
            pic_particle_velocity[particle]+projected_delta
        )


class Model2:
    name="model2"

    def __init__(self,mlp_factory,device,seed):
        self.device=wp.get_device(device)
        self.decoder=mlp_factory(
            [32,32,32,4],device=self.device,seed=seed
        )
        self.decoder.layers[-1].weight.zero_()
        self.decoder.layers[-1].bias.zero_()

    def parameters(self):
        return self.decoder.parameters()

    def forward(self,context):
        decoder_input=context.concatenate(
            context.grid_latent,context.neighbour_context
        )
        raw_output=self.decoder(decoder_input)
        grid_affine=wp.empty(
            context.num_grids,
            dtype=wp.mat22,
            device=self.device,
            requires_grad=True,
        )
        raw_delta_velocity=wp.empty(
            context.num_particles,
            dtype=wp.vec2,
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
            context.num_particles,
            dtype=wp.vec2,
            device=self.device,
            requires_grad=True,
        )
        particle_velocity=wp.empty(
            context.num_particles,
            dtype=wp.vec2,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            decode_grid_affine,
            dim=context.num_grids,
            inputs=[
                raw_output,
                grid_affine,
                context.affine_scale,
                context.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            gather_affine_velocity_residual,
            dim=context.num_particles,
            inputs=[
                context.state.particle_pos,
                context.state.grid_idx,
                context.state.grid_pos,
                grid_affine,
                raw_delta_velocity,
                total_delta_momentum,
                context.mass,
                context.grid_size,
                context.grid_len,
                context.grids_per_sample,
                context.particles_per_sample,
                context.mass_eps,
                context.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apply_affine_velocity_residual,
            dim=context.num_particles,
            inputs=[
                context.state.pic_particle_velocity,
                raw_delta_velocity,
                total_delta_momentum,
                delta_velocity,
                particle_velocity,
                context.total_mass,
                context.mass_eps,
                context.particles_per_sample,
                context.num_particles,
            ],
            device=self.device,
        )
        return {
            "velocity":particle_velocity,
            "delta_velocity":delta_velocity,
            "raw_delta_velocity":raw_delta_velocity,
            "affine":grid_affine,
            "raw_total_delta_momentum":total_delta_momentum,
        }
