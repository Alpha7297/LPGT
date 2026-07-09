"""Phase 6 Model 2:regularized second-order PolyPIC transfer."""

import warp as wp
from warp.fem.linalg import symmetric_eigenvalues_qr

from model import green_kernels as kernels


Vec6=wp.types.vector(length=6,dtype=wp.float32)
Mat26=wp.types.matrix(shape=(2,6),dtype=wp.float32)
Mat66=wp.types.matrix(shape=(6,6),dtype=wp.float32)


@wp.func
def polynomial_basis(position:wp.vec2):
    x=position[0]
    y=position[1]
    return Vec6(1.0,x,y,x*x,x*y,y*y)


@wp.kernel
def P2G(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_coefficients:wp.array(dtype=Mat26),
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
        coefficients=particle_coefficients[particle]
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
                transfer_velocity=coefficients*polynomial_basis(normalized)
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
    particle_coefficients:wp.array(dtype=Mat26),
    grid_size:float,
    grid_len:int,
    eigen_tolerance:float,
    lambda_value:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=cell//grid_len
        moment=Mat66(0.0)
        right=Mat26(0.0)
        for index in range(6):
            moment[index,index]=lambda_value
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
                basis=polynomial_basis(normalized)
                velocity=wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                moment+=weight*wp.outer(basis,basis)
                right+=weight*wp.outer(velocity,basis)
        eigenvalues,eigenvectors=symmetric_eigenvalues_qr(
            moment,eigen_tolerance
        )
        inverse_diagonal=Mat66(0.0)
        for index in range(6):
            value=wp.max(eigenvalues[index],lambda_value)
            inverse_diagonal[index,index]=1.0/value
        inverse_moment=wp.transpose(eigenvectors)*inverse_diagonal*eigenvectors
        coefficients=right*inverse_moment
        particle_coefficients[particle]=coefficients
        particle_velocity[particle]=coefficients*polynomial_basis(
            wp.vec2(0.0,0.0)
        )


class PolyPICModel:
    name="PolyPIC"

    def __init__(self,device,num_particles,lambda_value,eigen_tolerance):
        self.device=wp.get_device(device)
        self.lambda_value=lambda_value
        self.eigen_tolerance=eigen_tolerance
        self.particle_velocity=wp.empty(
            num_particles,dtype=wp.vec2,device=self.device
        )
        self.particle_coefficients=wp.empty(
            num_particles,dtype=Mat26,device=self.device
        )

    def initialize(self,state):
        self.g2p(state)

    def p2g(self,state):
        state.clear_transfer()
        wp.launch(
            P2G,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,self.particle_coefficients,
                state.grid_idx,state.grid_pos,state.grid_mass,
                state.grid_momentum,state.mass,state.grid_size,
                state.grid_len,state.num_particles,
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
                self.particle_coefficients,state.grid_size,state.grid_len,
                self.eigen_tolerance,self.lambda_value,
                state.num_particles,
            ],
            device=self.device,
        )

    def velocity(self):
        return self.particle_velocity
