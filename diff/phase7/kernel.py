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
def grid_id(x:int,y:int,grid_len:int):
    return (y+grid_len)%grid_len*grid_len+(x+grid_len)%grid_len


@wp.func
def periodic_diff(a:wp.vec2,b:wp.vec2):
    difference=a-b
    difference[0]-=wp.floor(difference[0]+0.5)
    difference[1]-=wp.floor(difference[1]+0.5)
    return difference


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
def clear_grid(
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
def clear_float_array(values:wp.array(dtype=float),count:int):
    index=wp.tid()
    if index<count:
        values[index]=0.0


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
def normalize_grid(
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
def apic_p2g(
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
                grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                displacement=periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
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
def apic_g2p(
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
                grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                normalized=periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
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
                grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                displacement=periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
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
        particle_velocity[particle]=velocity
        particle_affine[particle]=wp.mat22(b00,b01,b10,b11)*wp.inverse(
            wp.mat22(d00,d01,d01,d11)
        )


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
def apply_viscosity_adjoint(
    grad_viscous:wp.array2d(dtype=float),
    grad_input:wp.array2d(dtype=float),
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
        scale=dt*mu/(grid_size*grid_size)
        lap_grad_x=(
            grad_viscous[left,0]+grad_viscous[right,0]
            +grad_viscous[down,0]+grad_viscous[up,0]
            -4.0*grad_viscous[grid,0]
        )
        lap_grad_y=(
            grad_viscous[left,1]+grad_viscous[right,1]
            +grad_viscous[down,1]+grad_viscous[up,1]
            -4.0*grad_viscous[grid,1]
        )
        grad_input[grid,0]=grad_viscous[grid,0]+scale*lap_grad_x
        grad_input[grid,1]=grad_viscous[grid,1]+scale*lap_grad_y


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
        use_cuda_graph=False,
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


@wp.kernel
def build_pressure_adjoint_rhs(
    grad_projected:wp.array2d(dtype=float),
    adjoint_rhs:wp.array(dtype=float),
    adjoint_rhs_mean:wp.array(dtype=float),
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
        scale=dt/(2.0*rho0*grid_size)
        value=scale*(
            grad_projected[right,0]-grad_projected[left,0]
            +grad_projected[up,1]-grad_projected[down,1]
        )
        adjoint_rhs[grid]=value
        wp.atomic_add(adjoint_rhs_mean,0,value/float(num_grids))


@wp.kernel
def pressure_projection_velocity_adjoint(
    grad_projected:wp.array2d(dtype=float),
    adjoint_pressure:wp.array(dtype=float),
    grad_viscous:wp.array2d(dtype=float),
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
        scale=rho0*grid_size/(2.0*dt)
        grad_viscous[grid,0]=grad_projected[grid,0]+scale*(
            adjoint_pressure[right]-adjoint_pressure[left]
        )
        grad_viscous[grid,1]=grad_projected[grid,1]+scale*(
            adjoint_pressure[up]-adjoint_pressure[down]
        )


@wp.kernel
def downsample_teacher_grid(
    teacher_mass:wp.array(dtype=float),
    teacher_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    target_density:wp.array(dtype=float),
    student_grid_size:float,
    teacher_grid_len:int,
    student_grid_len:int,
    scale:int,
    mass_eps:float,
    num_student_grids:int,
):
    grid=wp.tid()
    if grid<num_student_grids:
        x=grid%student_grid_len
        y=grid//student_grid_len
        mass_sum=0.0
        momentum=wp.vec2(0.0,0.0)
        for oy in range(5):
            for ox in range(5):
                if ox<scale and oy<scale:
                    teacher_x=x*scale+ox
                    teacher_y=y*scale+oy
                    teacher_grid=teacher_y*teacher_grid_len+teacher_x
                    mass=teacher_mass[teacher_grid]
                    mass_sum+=mass
                    momentum+=mass*wp.vec2(
                        teacher_velocity[teacher_grid,0],
                        teacher_velocity[teacher_grid,1],
                    )
        inv_mass=1.0/(mass_sum+mass_eps)
        target_velocity[grid,0]=momentum[0]*inv_mass
        target_velocity[grid,1]=momentum[1]*inv_mass
        target_density[grid]=mass_sum/(student_grid_size*student_grid_size)


@wp.kernel
def sample_grid_to_particles(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_size:float,
    grid_len:int,
    weight_eps:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell_x=wp.clamp(
            int(wp.floor(particle_pos[particle][0]/grid_size)),0,grid_len-1
        )
        cell_y=wp.clamp(
            int(wp.floor(particle_pos[particle][1]/grid_size)),0,grid_len-1
        )
        velocity=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                normalized=periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        particle_velocity[particle]=velocity/wp.max(weight_sum,weight_eps)


@wp.kernel
def accumulate_grid_loss_stats(
    grid_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    target_density:wp.array(dtype=float),
    grid_mass:wp.array(dtype=float),
    divergence:wp.array(dtype=float),
    stats:wp.array(dtype=float),
    rho0:float,
    grid_size:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        du_x=grid_velocity[grid,0]-target_velocity[grid,0]
        du_y=grid_velocity[grid,1]-target_velocity[grid,1]
        target_norm=(
            target_velocity[grid,0]*target_velocity[grid,0]
            +target_velocity[grid,1]*target_velocity[grid,1]
        )
        density_delta=(grid_density[grid]-target_density[grid])/rho0
        density_ref=(target_density[grid]-rho0)/rho0
        wp.atomic_add(stats,0,grid_mass[grid]*(du_x*du_x+du_y*du_y))
        wp.atomic_add(stats,1,grid_mass[grid]*target_norm)
        wp.atomic_add(stats,2,density_delta*density_delta/float(num_grids))
        wp.atomic_add(stats,3,density_ref*density_ref/float(num_grids))
        wp.atomic_add(
            stats,4,grid_size*grid_size*divergence[grid]*divergence[grid]
        )


@wp.kernel
def build_grid_loss_grad(
    grid_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    divergence:wp.array(dtype=float),
    stats:wp.array(dtype=float),
    grad_velocity:wp.array2d(dtype=float),
    lambda_u:float,
    lambda_div:float,
    grid_size:float,
    grid_len:int,
    eps:float,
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
        denom=stats[1]+eps
        grad_x=(
            2.0*lambda_u*grid_mass[grid]
            *(grid_velocity[grid,0]-target_velocity[grid,0])/denom
        )
        grad_y=(
            2.0*lambda_u*grid_mass[grid]
            *(grid_velocity[grid,1]-target_velocity[grid,1])/denom
        )
        grad_x+=lambda_div*grid_size*(divergence[left]-divergence[right])
        grad_y+=lambda_div*grid_size*(divergence[down]-divergence[up])
        grad_velocity[grid,0]=grad_x
        grad_velocity[grid,1]=grad_y


@wp.kernel
def particle_velocity_loss(
    particle_velocity:wp.array(dtype=wp.vec2),
    target_velocity:wp.array(dtype=wp.vec2),
    loss:wp.array(dtype=float),
    particle_mass:float,
    total_mass:float,
    velocity_scale:float,
    weight:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        delta=(particle_velocity[particle]-target_velocity[particle])/velocity_scale
        wp.atomic_add(
            loss,0,
            weight*particle_mass*wp.dot(delta,delta)/total_mass,
        )


@wp.kernel
def momentum_energy_stats(
    grid_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    stats:wp.array(dtype=float),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        vx=grid_velocity[grid,0]
        vy=grid_velocity[grid,1]
        mass=grid_mass[grid]
        wp.atomic_add(stats,0,mass*vx)
        wp.atomic_add(stats,1,mass*vy)
        wp.atomic_add(stats,2,0.5*mass*(vx*vx+vy*vy))
