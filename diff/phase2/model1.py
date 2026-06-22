"""Model 1:将grid latent gather到particle后预测动量守恒的速度残差。"""

import warp as wp


@wp.kernel
def decode_particle_velocity(
    raw_output:wp.array2d(dtype=float),
    raw_delta_velocity:wp.array(dtype=wp.vec2),
    total_delta_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    velocity_scale:float,
    particles_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        delta=velocity_scale*wp.vec2(
            wp.tanh(raw_output[particle,0]),
            wp.tanh(raw_output[particle,1]),
        )
        raw_delta_velocity[particle]=delta
        batch=particle//particles_per_sample
        wp.atomic_add(
            total_delta_momentum,batch,0,particle_mass*delta[0]
        )
        wp.atomic_add(
            total_delta_momentum,batch,1,particle_mass*delta[1]
        )


@wp.kernel
def apply_particle_velocity_residual(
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


class Model1:
    name="model1"

    def __init__(self,mlp_factory,device,seed):
        self.device=wp.get_device(device)
        self.decoder=mlp_factory(
            [32,32,32,2],device=self.device,seed=seed
        )
        self.decoder.layers[-1].weight.zero_()
        self.decoder.layers[-1].bias.zero_()

    def parameters(self):
        return self.decoder.parameters()

    def forward(self,context):
        decoder_input=context.particle_decoder_input()
        raw_output=self.decoder(decoder_input)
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
            decode_particle_velocity,
            dim=context.num_particles,
            inputs=[
                raw_output,
                raw_delta_velocity,
                total_delta_momentum,
                context.mass,
                context.delta_velocity_scale,
                context.particles_per_sample,
                context.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apply_particle_velocity_residual,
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
            "raw_total_delta_momentum":total_delta_momentum,
        }
