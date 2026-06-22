"""Model 3:second-order PolyPIC center-grid P2G/G2P kernels."""

import warp as wp
from warp.fem.linalg import symmetric_eigenvalues_qr


Vec6=wp.types.vector(length=6,dtype=wp.float32)
Mat26=wp.types.matrix(shape=(2,6),dtype=wp.float32)
Mat66=wp.types.matrix(shape=(6,6),dtype=wp.float32)


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y+grid_len)%grid_len*grid_len+(x+grid_len)%grid_len


@wp.func
def periodic_diff(a:wp.vec2,b:wp.vec2):
    difference=a-b
    difference[0]-=wp.floor(difference[0]+0.5)
    difference[1]-=wp.floor(difference[1]+0.5)
    return difference


@wp.func
def interpolation_kernel(value:float):
    absolute=wp.abs(value)
    result=0.0
    if absolute<0.5:
        result=0.75-absolute*absolute
    elif absolute<1.5:
        distance=1.5-absolute
        result=0.5*distance*distance
    return result


@wp.func
def polynomial_basis(position:wp.vec2):
    x=position[0]
    y=position[1]
    return Vec6(1.0,x,y,x*x,x*y,y*y)


@wp.kernel(enable_backward=False)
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
        coefficients=particle_coefficients[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                transfer_velocity=coefficients*polynomial_basis(normalized)
                weighted_mass=particle_mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    grid_momentum,grid,0,
                    weighted_mass*transfer_velocity[0],
                )
                wp.atomic_add(
                    grid_momentum,grid,1,
                    weighted_mass*transfer_velocity[1],
                )


@wp.kernel(enable_backward=False)
def normalize_P2G(
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
        grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass


@wp.kernel(enable_backward=False)
def G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_coefficients:wp.array(dtype=Mat26),
    coefficient_rank:wp.array(dtype=int),
    condition_ratio:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    eigen_tolerance:float,
    rank_tolerance:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        moment=Mat66(0.0)
        right=Mat26(0.0)
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                basis=polynomial_basis(normalized)
                grid=grid_base+local_grid
                velocity=wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                moment+=weight*wp.outer(basis,basis)
                right+=weight*wp.outer(velocity,basis)

        eigenvalues,eigenvectors=symmetric_eigenvalues_qr(
            moment,eigen_tolerance
        )
        maximum=0.0
        for index in range(6):
            maximum=wp.max(maximum,eigenvalues[index])
        cutoff=rank_tolerance*maximum
        minimum=maximum
        rank=0
        inverse_diagonal=Mat66(0.0)
        for index in range(6):
            value=eigenvalues[index]
            if value>cutoff and maximum>0.0:
                inverse_diagonal[index,index]=1.0/eigenvalues[index]
                minimum=wp.min(minimum,value)
                rank+=1
        pseudoinverse=wp.transpose(eigenvectors)*inverse_diagonal*eigenvectors
        coefficients=right*pseudoinverse
        particle_coefficients[particle]=coefficients
        particle_velocity[particle]=coefficients*polynomial_basis(
            wp.vec2(0.0,0.0)
        )
        coefficient_rank[particle]=rank
        ratio=0.0
        if maximum>0.0 and rank>0:
            ratio=minimum/maximum
        condition_ratio[particle]=ratio
