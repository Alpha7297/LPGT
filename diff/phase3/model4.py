"""Model 4:Learned PG transfer kernels for frozen raw decoder outputs."""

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
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    pic_grid_momentum:wp.array2d(dtype=float),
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
                weighted_mass=particle_mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    pic_grid_momentum,grid,0,weighted_mass*velocity[0]
                )
                wp.atomic_add(
                    pic_grid_momentum,grid,1,weighted_mass*velocity[1]
                )


@wp.kernel(enable_backward=False)
def decode_P2G_correction(
    raw_output:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    raw_delta_velocity:wp.array2d(dtype=float),
    total_delta_momentum:wp.array2d(dtype=float),
    velocity_scale:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        delta_x=velocity_scale*wp.tanh(raw_output[grid,0])
        delta_y=velocity_scale*wp.tanh(raw_output[grid,1])
        raw_delta_velocity[grid,0]=delta_x
        raw_delta_velocity[grid,1]=delta_y
        batch=grid//grids_per_sample
        wp.atomic_add(
            total_delta_momentum,batch,0,grid_mass[grid]*delta_x
        )
        wp.atomic_add(
            total_delta_momentum,batch,1,grid_mass[grid]*delta_y
        )


@wp.kernel(enable_backward=False)
def apply_P2G_correction(
    raw_delta_velocity:wp.array2d(dtype=float),
    total_delta_momentum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    pic_grid_momentum:wp.array2d(dtype=float),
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
        momentum_x=pic_grid_momentum[grid,0]+grid_mass[grid]*delta_x
        momentum_y=pic_grid_momentum[grid,1]+grid_mass[grid]*delta_y
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        delta_velocity[grid,0]=delta_x
        delta_velocity[grid,1]=delta_y
        grid_momentum[grid,0]=momentum_x
        grid_momentum[grid,1]=momentum_y
        grid_velocity[grid,0]=momentum_x*inverse_mass
        grid_velocity[grid,1]=momentum_y*inverse_mass


@wp.kernel(enable_backward=False)
def G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    pic_particle_velocity:wp.array(dtype=wp.vec2),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    weight_eps:float,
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
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                grid=grid_base+local_grid
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        pic_particle_velocity[particle]=velocity/wp.max(
            weight_sum,weight_eps
        )


@wp.kernel(enable_backward=False)
def decode_G2P_correction(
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


@wp.kernel(enable_backward=False)
def apply_G2P_correction(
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
            total_delta_momentum[batch,0],
            total_delta_momentum[batch,1],
        )/(total_mass+mass_eps)
        projected_delta=raw_delta_velocity[particle]-mean_delta
        delta_velocity[particle]=projected_delta
        particle_velocity[particle]=(
            pic_particle_velocity[particle]+projected_delta
        )
