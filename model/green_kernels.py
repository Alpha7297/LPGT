import warp as wp
from warp.optim.linear import CG,LinearOperator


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
def periodic_diff(a:wp.vec2,b:wp.vec2):
    difference=a-b
    difference[0]-=wp.floor(difference[0]+0.5)
    difference[1]-=wp.floor(difference[1]+0.5)
    return difference


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y+grid_len)%grid_len*grid_len+(x+grid_len)%grid_len


@wp.func
def wrap_pos(position:wp.vec2):
    return wp.vec2(
        position[0]-wp.floor(position[0]),
        position[1]-wp.floor(position[1]),
    )


@wp.kernel
def compute_grid_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_size:float,
    grid_len:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        x=wp.clamp(
            int(wp.floor(particle_pos[particle][0]/grid_size)),0,grid_len-1
        )
        y=wp.clamp(
            int(wp.floor(particle_pos[particle][1]/grid_size)),0,grid_len-1
        )
        grid_idx[particle]=y*grid_len+x


@wp.kernel
def update_particle_position(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    dt:float,
    grid_size:float,
    grid_len:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        position=wrap_pos(particle_pos[particle]+dt*particle_velocity[particle])
        particle_pos[particle]=position
        x=wp.clamp(int(wp.floor(position[0]/grid_size)),0,grid_len-1)
        y=wp.clamp(int(wp.floor(position[1]/grid_size)),0,grid_len-1)
        grid_idx[particle]=y*grid_len+x


@wp.kernel
def clear_transfer_grid(
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        grid_mass[grid]=0.0
        grid_momentum[grid,0]=0.0
        grid_momentum[grid,1]=0.0
        grid_velocity[grid,0]=0.0
        grid_velocity[grid,1]=0.0
        grid_density[grid]=0.0


@wp.kernel
def normalize_grid_velocity(
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    grid_size:float,
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
        grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass
        grid_density[grid]=grid_mass[grid]/(grid_size*grid_size)


@wp.kernel
def copy_grid_velocity(
    source:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        target[grid,0]=source[grid,0]
        target[grid,1]=source[grid,1]


@wp.kernel
def copy_grid_mass_density(
    source_mass:wp.array(dtype=float),
    target_mass:wp.array(dtype=float),
    target_density:wp.array(dtype=float),
    grid_size:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        mass=source_mass[grid]
        target_mass[grid]=mass
        target_density[grid]=mass/(grid_size*grid_size)


@wp.kernel
def apply_viscosity(
    grid_velocity:wp.array2d(dtype=float),
    old_velocity:wp.array2d(dtype=float),
    dt:float,
    mu:float,
    grid_size:float,
    grid_len:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len)
        right=grid_id(x+1,y,grid_len)
        down=grid_id(x,y-1,grid_len)
        up=grid_id(x,y+1,grid_len)
        inv_h2=1.0/(grid_size*grid_size)
        lap_x=(
            old_velocity[left,0]+old_velocity[right,0]
            +old_velocity[down,0]+old_velocity[up,0]
            -4.0*old_velocity[grid,0]
        )*inv_h2
        lap_y=(
            old_velocity[left,1]+old_velocity[right,1]
            +old_velocity[down,1]+old_velocity[up,1]
            -4.0*old_velocity[grid,1]
        )*inv_h2
        grid_velocity[grid,0]=old_velocity[grid,0]+dt*mu*lap_x
        grid_velocity[grid,1]=old_velocity[grid,1]+dt*mu*lap_y


@wp.kernel
def compute_divergence(
    grid_velocity:wp.array2d(dtype=float),
    divergence:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len)
        right=grid_id(x+1,y,grid_len)
        down=grid_id(x,y-1,grid_len)
        up=grid_id(x,y+1,grid_len)
        divergence[grid]=(
            grid_velocity[right,0]-grid_velocity[left,0]
            +grid_velocity[up,1]-grid_velocity[down,1]
        )/(2.0*grid_size)


@wp.kernel
def clear_scalar(value:wp.array(dtype=float)):
    value[0]=0.0


@wp.kernel
def build_pressure_rhs(
    grid_density:wp.array(dtype=float),
    divergence:wp.array(dtype=float),
    pressure_rhs:wp.array(dtype=float),
    pressure_rhs_mean:wp.array(dtype=float),
    rho0:float,
    dt:float,
    beta:float,
    grid_size:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        rhs=grid_size*grid_size*(
            beta*(grid_density[grid]-rho0)/(dt*dt)
            -rho0*divergence[grid]/dt
        )
        pressure_rhs[grid]=rhs
        wp.atomic_add(pressure_rhs_mean,0,rhs/float(num_grids))


@wp.kernel
def center_pressure_rhs(
    pressure_rhs:wp.array(dtype=float),
    pressure_rhs_mean:wp.array(dtype=float),
    pressure_anchor:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid==pressure_anchor:
            pressure_rhs[grid]=0.0
        else:
            pressure_rhs[grid]-=pressure_rhs_mean[0]


@wp.kernel
def pressure_matvec(
    x_in:wp.array(dtype=float),
    y_in:wp.array(dtype=float),
    z_out:wp.array(dtype=float),
    alpha:float,
    beta:float,
    grid_len:int,
    pressure_anchor:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        value=0.0
        if grid==pressure_anchor:
            value=x_in[grid]
        else:
            x=grid%grid_len
            y=grid//grid_len
            left=grid_id(x-1,y,grid_len)
            right=grid_id(x+1,y,grid_len)
            down=grid_id(x,y-1,grid_len)
            up=grid_id(x,y+1,grid_len)
            value=4.0*x_in[grid]
            if left!=pressure_anchor:
                value-=x_in[left]
            if right!=pressure_anchor:
                value-=x_in[right]
            if down!=pressure_anchor:
                value-=x_in[down]
            if up!=pressure_anchor:
                value-=x_in[up]
        z_out[grid]=alpha*value+beta*y_in[grid]


def create_pressure_operator(grid_len,num_grids,pressure_anchor,device):
    device=wp.get_device(device)

    def matvec(x,y,z,alpha,beta):
        wp.launch(
            pressure_matvec,
            dim=num_grids,
            inputs=[x,y,z,alpha,beta,grid_len,pressure_anchor,num_grids],
            device=device,
        )

    return LinearOperator(
        shape=(num_grids,num_grids),
        dtype=wp.float32,
        device=device,
        matvec=matvec,
    )


def create_pressure_cg(
    grid_pressure,
    pressure_rhs,
    grid_len,
    num_grids,
    pressure_anchor,
    tol,
    atol,
    maxiter,
    check_every,
    use_cuda_graph=False,
):
    operator=create_pressure_operator(
        grid_len,num_grids,pressure_anchor,grid_pressure.device
    )
    return CG(
        operator,
        pressure_rhs,
        grid_pressure,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        check_every=check_every,
        use_cuda_graph=use_cuda_graph,
    )


@wp.kernel
def update_grid_velocity_pressure(
    grid_velocity:wp.array2d(dtype=float),
    grid_pressure:wp.array(dtype=float),
    rho0:float,
    dt:float,
    grid_size:float,
    grid_len:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len)
        right=grid_id(x+1,y,grid_len)
        down=grid_id(x,y-1,grid_len)
        up=grid_id(x,y+1,grid_len)
        grad_x=(grid_pressure[right]-grid_pressure[left])/(2.0*grid_size)
        grad_y=(grid_pressure[up]-grid_pressure[down])/(2.0*grid_size)
        grid_velocity[grid,0]-=dt*grad_x/rho0
        grid_velocity[grid,1]-=dt*grad_y/rho0
