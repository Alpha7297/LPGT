"""Model 2:APIC center-grid P2G/G2P kernels."""

import warp as wp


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


@wp.kernel(enable_backward=False)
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
        velocity=particle_velocity[particle]
        affine=particle_affine[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                displacement=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                weighted_mass=particle_mass*weight
                transfer_velocity=velocity+affine*displacement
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
    particle_affine:wp.array(dtype=wp.mat22),
    affine_valid:wp.array(dtype=int),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    weight_eps:float,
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
        velocity=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                displacement=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(displacement[0])
                    *interpolation_kernel(displacement[1])
                )
                grid=grid_base+local_grid
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        velocity/=wp.max(weight_sum,weight_eps)

        b00=0.0
        b01=0.0
        b10=0.0
        b11=0.0
        d00=0.0
        d01=0.0
        d11=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                displacement=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                grid=grid_base+local_grid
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

        determinant=d00*d11-d01*d01
        scale=wp.max(
            d00*d11,
            weight_eps*grid_size*grid_size*grid_size*grid_size,
        )
        valid=determinant>rank_tolerance*scale
        affine=wp.mat22(0.0,0.0,0.0,0.0)
        if valid:
            covariance=wp.mat22(b00,b01,b10,b11)
            moment=wp.mat22(d00,d01,d01,d11)
            affine=covariance*wp.inverse(moment)
            affine_valid[particle]=1
        else:
            affine_valid[particle]=0
        particle_velocity[particle]=velocity
        particle_affine[particle]=affine
