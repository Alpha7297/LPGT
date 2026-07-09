"""Phase 6 Model 1:APIC transfer on a center grid."""

import warp as wp

from model import green_kernels as kernels


@wp.kernel
def P2G(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=cell//grid_len
        velocity=particle_velocity[particle]
        affine=particle_affine[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=kernels.grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                displacement=kernels.periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])
                    *kernels.interpolation_kernel(normalized[1])
                )
                transfer_velocity=velocity+affine*displacement
                weighted_mass=particle_mass*weight
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    grid_momentum,grid,0,weighted_mass*transfer_velocity[0]
                )
                wp.atomic_add(
                    grid_momentum,grid,1,weighted_mass*transfer_velocity[1]
                )


@wp.kernel
def G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    grid_size:float,
    grid_len:int,
    weight_eps:float,
    lambda_value:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=cell//grid_len
        velocity=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=kernels.grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                normalized=kernels.periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])
                    *kernels.interpolation_kernel(normalized[1])
                )
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        velocity/=wp.max(weight_sum,weight_eps)

        b00=0.0
        b01=0.0
        b10=0.0
        b11=0.0
        d00=lambda_value
        d01=0.0
        d11=lambda_value
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=kernels.grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                displacement=kernels.periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])
                    *kernels.interpolation_kernel(normalized[1])
                )
                delta=wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )-velocity
                b00+=weight*delta[0]*displacement[0]
                b01+=weight*delta[0]*displacement[1]
                b10+=weight*delta[1]*displacement[0]
                b11+=weight*delta[1]*displacement[1]
                d00+=weight*displacement[0]*displacement[0]
                d01+=weight*displacement[0]*displacement[1]
                d11+=weight*displacement[1]*displacement[1]
        moment=wp.mat22(d00,d01,d01,d11)
        covariance=wp.mat22(b00,b01,b10,b11)
        particle_velocity[particle]=velocity
        particle_affine[particle]=covariance*wp.inverse(moment)


class APICModel:
    name="APIC"

    def __init__(self,device,num_particles,lambda_value):
        self.device=wp.get_device(device)
        self.lambda_value=lambda_value
        self.particle_velocity=wp.empty(
            num_particles,dtype=wp.vec2,device=self.device
        )
        self.particle_affine=wp.empty(
            num_particles,dtype=wp.mat22,device=self.device
        )

    def initialize(self,state):
        self.g2p(state)

    def p2g(self,state):
        state.clear_transfer()
        wp.launch(
            P2G,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,self.particle_velocity,
                self.particle_affine,state.grid_idx,state.grid_pos,
                state.grid_mass,state.grid_momentum,state.mass,
                state.grid_size,state.grid_len,state.num_particles,
            ],
            device=self.device,
        )
        state.normalize_transfer()

    def g2p(self,state):
        wp.launch(
            G2P,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,state.grid_idx,state.grid_pos,
                state.grid_velocity,self.particle_velocity,
                self.particle_affine,state.grid_size,state.grid_len,
                state.weight_eps,self.lambda_value,state.num_particles,
            ],
            device=self.device,
        )

    def velocity(self):
        return self.particle_velocity
