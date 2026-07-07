import warp as wp
from warp.optim.linear import CG,LinearOperator


@wp.func
def spline_kernel_1d(value:float):
    absolute=wp.abs(value)
    result=0.0
    if absolute<0.5:
        result=0.75-absolute*absolute
    elif absolute<1.5:
        distance=1.5-absolute
        result=0.5*distance*distance
    return result


@wp.func
def spline_kernel_3d(offset:wp.vec3):
    return (
        spline_kernel_1d(offset[0])
        *spline_kernel_1d(offset[1])
        *spline_kernel_1d(offset[2])
    )


@wp.func
def in_bounds(
    x:int,
    y:int,
    z:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
):
    return (
        x>=0 and x<grid_len
        and y>=0 and y<grid_hei
        and z>=0 and z<grid_dep
    )


@wp.func
def grid_id(x:int,y:int,z:int,grid_len:int,grid_hei:int):
    return (z*grid_hei+y)*grid_len+x


@wp.func
def position_to_cell(value:float,grid_size:float,upper:int):
    return wp.clamp(int(wp.floor(value/grid_size)),0,upper-1)


@wp.func
def is_solid_cell(
    grid_type:wp.array(dtype=int),
    x:int,
    y:int,
    z:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    solid_type:int,
):
    result=True
    if in_bounds(x,y,z,grid_len,grid_hei,grid_dep):
        result=grid_type[grid_id(x,y,z,grid_len,grid_hei)]==solid_type
    return result


@wp.func
def neighbor_pressure(
    grid_pressure:wp.array(dtype=float),
    grid_type:wp.array(dtype=int),
    center_pressure:float,
    x:int,
    y:int,
    z:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    liquid_type:int,
    air_type:int,
):
    value=center_pressure
    if in_bounds(x,y,z,grid_len,grid_hei,grid_dep):
        idx=grid_id(x,y,z,grid_len,grid_hei)
        cell_type=grid_type[idx]
        if cell_type==liquid_type:
            value=grid_pressure[idx]
        elif cell_type==air_type:
            value=0.0
    return value


@wp.kernel
def clear_scalar(value:wp.array(dtype=float)):
    value[0]=0.0


@wp.kernel
def clear_particle_count(
    particle_count:wp.array(dtype=int),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        particle_count[grid]=0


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
        grid_momentum[grid,2]=0.0
        grid_velocity[grid,0]=0.0
        grid_velocity[grid,1]=0.0
        grid_velocity[grid,2]=0.0
        grid_density[grid]=0.0


@wp.kernel
def compute_grid_indices(
    particle_pos:wp.array(dtype=wp.vec3),
    grid_idx:wp.array(dtype=int),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        x=position_to_cell(particle_pos[particle][0],grid_size,grid_len)
        y=position_to_cell(particle_pos[particle][1],grid_size,grid_hei)
        z=position_to_cell(particle_pos[particle][2],grid_size,grid_dep)
        grid_idx[particle]=grid_id(x,y,z,grid_len,grid_hei)


@wp.kernel
def mark_particle_cells(
    grid_idx:wp.array(dtype=int),
    particle_count:wp.array(dtype=int),
    num_particles:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        grid=grid_idx[particle]
        if grid>=0 and grid<num_grids:
            wp.atomic_add(particle_count,grid,1)


@wp.kernel
def classify_grid(
    grid_type:wp.array(dtype=int),
    particle_count:wp.array(dtype=int),
    air_type:int,
    liquid_type:int,
    solid_type:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]!=solid_type:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            has_particle=False
            for offset_x in range(-1,2):
                for offset_y in range(-1,2):
                    for offset_z in range(-1,2):
                        nx=x+offset_x
                        ny=y+offset_y
                        nz=z+offset_z
                        if in_bounds(nx,ny,nz,grid_len,grid_hei,grid_dep):
                            idx=grid_id(nx,ny,nz,grid_len,grid_hei)
                            if particle_count[idx]>0:
                                has_particle=True
            if has_particle:
                grid_type[grid]=liquid_type
            else:
                grid_type[grid]=air_type


@wp.kernel
def update_particle_position(
    particle_pos:wp.array(dtype=wp.vec3),
    particle_velocity:wp.array(dtype=wp.vec3),
    grid_idx:wp.array(dtype=int),
    dt:float,
    grid_size:float,
    min_x:float,
    max_x:float,
    min_y:float,
    max_y:float,
    min_z:float,
    max_z:float,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        position=particle_pos[particle]+dt*particle_velocity[particle]
        position[0]=wp.clamp(position[0],min_x,max_x)
        position[1]=wp.clamp(position[1],min_y,max_y)
        position[2]=wp.clamp(position[2],min_z,max_z)
        particle_pos[particle]=position
        x=position_to_cell(position[0],grid_size,grid_len)
        y=position_to_cell(position[1],grid_size,grid_hei)
        z=position_to_cell(position[2],grid_size,grid_dep)
        grid_idx[particle]=grid_id(x,y,z,grid_len,grid_hei)


@wp.kernel
def APIC_P2G(
    particle_pos:wp.array(dtype=wp.vec3),
    particle_velocity:wp.array(dtype=wp.vec3),
    particle_affine:wp.array(dtype=wp.mat33),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec3),
    grid_type:wp.array(dtype=int),
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    solid_type:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=(cell//grid_len)%grid_hei
        cell_z=cell//(grid_len*grid_hei)
        velocity=particle_velocity[particle]
        affine=particle_affine[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                for offset_z in range(-1,2):
                    x=cell_x+offset_x
                    y=cell_y+offset_y
                    z=cell_z+offset_z
                    if in_bounds(x,y,z,grid_len,grid_hei,grid_dep):
                        grid=grid_id(x,y,z,grid_len,grid_hei)
                        if grid_type[grid]!=solid_type:
                            displacement=grid_pos[grid]-particle_pos[particle]
                            normalized=displacement/grid_size
                            weight=spline_kernel_3d(normalized)
                            transfer_velocity=velocity+affine*displacement
                            weighted_mass=particle_mass*weight
                            wp.atomic_add(grid_mass,grid,weighted_mass)
                            wp.atomic_add(
                                grid_momentum,grid,0,
                                weighted_mass*transfer_velocity[0],
                            )
                            wp.atomic_add(
                                grid_momentum,grid,1,
                                weighted_mass*transfer_velocity[1],
                            )
                            wp.atomic_add(
                                grid_momentum,grid,2,
                                weighted_mass*transfer_velocity[2],
                            )


@wp.kernel
def normalize_grid_velocity(
    grid_type:wp.array(dtype=int),
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    grid_size:float,
    mass_eps:float,
    liquid_type:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            inverse_mass=1.0/(grid_mass[grid]+mass_eps)
            grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
            grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass
            grid_velocity[grid,2]=grid_momentum[grid,2]*inverse_mass
            grid_density[grid]=grid_mass[grid]/(grid_size*grid_size*grid_size)
        else:
            grid_velocity[grid,0]=0.0
            grid_velocity[grid,1]=0.0
            grid_velocity[grid,2]=0.0
            grid_density[grid]=0.0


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
        target[grid,2]=source[grid,2]


@wp.kernel
def apply_gravity(
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    gravity:wp.vec3,
    dt:float,
    liquid_type:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            grid_velocity[grid,0]+=dt*gravity[0]
            grid_velocity[grid,1]+=dt*gravity[1]
            grid_velocity[grid,2]+=dt*gravity[2]


@wp.kernel
def apply_viscosity(
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    old_velocity:wp.array2d(dtype=float),
    dt:float,
    mu:float,
    grid_size:float,
    liquid_type:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            left=grid_id(x-1,y,z,grid_len,grid_hei)
            right=grid_id(x+1,y,z,grid_len,grid_hei)
            down=grid_id(x,y-1,z,grid_len,grid_hei)
            up=grid_id(x,y+1,z,grid_len,grid_hei)
            back=grid_id(x,y,z-1,grid_len,grid_hei)
            front=grid_id(x,y,z+1,grid_len,grid_hei)
            inv_h2=1.0/(grid_size*grid_size)
            lap_x=(
                old_velocity[left,0]+old_velocity[right,0]
                +old_velocity[down,0]+old_velocity[up,0]
                +old_velocity[back,0]+old_velocity[front,0]
                -6.0*old_velocity[grid,0]
            )*inv_h2
            lap_y=(
                old_velocity[left,1]+old_velocity[right,1]
                +old_velocity[down,1]+old_velocity[up,1]
                +old_velocity[back,1]+old_velocity[front,1]
                -6.0*old_velocity[grid,1]
            )*inv_h2
            lap_z=(
                old_velocity[left,2]+old_velocity[right,2]
                +old_velocity[down,2]+old_velocity[up,2]
                +old_velocity[back,2]+old_velocity[front,2]
                -6.0*old_velocity[grid,2]
            )*inv_h2
            grid_velocity[grid,0]=old_velocity[grid,0]+dt*mu*lap_x
            grid_velocity[grid,1]=old_velocity[grid,1]+dt*mu*lap_y
            grid_velocity[grid,2]=old_velocity[grid,2]+dt*mu*lap_z


@wp.kernel
def enforce_solid_boundary(
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    air_type:int,
    liquid_type:int,
    solid_type:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        cell_type=grid_type[grid]
        if cell_type!=liquid_type:
            grid_velocity[grid,0]=0.0
            grid_velocity[grid,1]=0.0
            grid_velocity[grid,2]=0.0
        else:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            vx=grid_velocity[grid,0]
            vy=grid_velocity[grid,1]
            vz=grid_velocity[grid,2]
            if is_solid_cell(
                grid_type,x-1,y,z,grid_len,grid_hei,grid_dep,solid_type
            ) and vx<0.0:
                vx=0.0
            if is_solid_cell(
                grid_type,x+1,y,z,grid_len,grid_hei,grid_dep,solid_type
            ) and vx>0.0:
                vx=0.0
            if is_solid_cell(
                grid_type,x,y-1,z,grid_len,grid_hei,grid_dep,solid_type
            ) and vy<0.0:
                vy=0.0
            if is_solid_cell(
                grid_type,x,y+1,z,grid_len,grid_hei,grid_dep,solid_type
            ) and vy>0.0:
                vy=0.0
            if is_solid_cell(
                grid_type,x,y,z-1,grid_len,grid_hei,grid_dep,solid_type
            ) and vz<0.0:
                vz=0.0
            if is_solid_cell(
                grid_type,x,y,z+1,grid_len,grid_hei,grid_dep,solid_type
            ) and vz>0.0:
                vz=0.0
            grid_velocity[grid,0]=vx
            grid_velocity[grid,1]=vy
            grid_velocity[grid,2]=vz


@wp.kernel
def compute_divergence(
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    divergence:wp.array(dtype=float),
    grid_size:float,
    liquid_type:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            left=grid_id(x-1,y,z,grid_len,grid_hei)
            right=grid_id(x+1,y,z,grid_len,grid_hei)
            down=grid_id(x,y-1,z,grid_len,grid_hei)
            up=grid_id(x,y+1,z,grid_len,grid_hei)
            back=grid_id(x,y,z-1,grid_len,grid_hei)
            front=grid_id(x,y,z+1,grid_len,grid_hei)
            divergence[grid]=(
                grid_velocity[right,0]-grid_velocity[left,0]
                +grid_velocity[up,1]-grid_velocity[down,1]
                +grid_velocity[front,2]-grid_velocity[back,2]
            )/(2.0*grid_size)
        else:
            divergence[grid]=0.0


@wp.kernel
def build_pressure_rhs(
    grid_type:wp.array(dtype=int),
    grid_density:wp.array(dtype=float),
    divergence:wp.array(dtype=float),
    pressure_rhs:wp.array(dtype=float),
    rho0:float,
    dt:float,
    beta:float,
    grid_size:float,
    liquid_type:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            pressure_rhs[grid]=grid_size*grid_size*(
                beta*(grid_density[grid]-rho0)/(dt*dt)
                -rho0*divergence[grid]/dt
            )
        else:
            pressure_rhs[grid]=0.0


@wp.kernel
def pressure_matvec(
    x_in:wp.array(dtype=float),
    y_in:wp.array(dtype=float),
    z_out:wp.array(dtype=float),
    grid_type:wp.array(dtype=int),
    alpha:float,
    beta:float,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    air_type:int,
    liquid_type:int,
    solid_type:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]!=liquid_type:
            value=x_in[grid]
        else:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            center=x_in[grid]
            value=0.0
            for axis in range(6):
                nx=x
                ny=y
                nz=z
                if axis==0:
                    nx=x-1
                elif axis==1:
                    nx=x+1
                elif axis==2:
                    ny=y-1
                elif axis==3:
                    ny=y+1
                elif axis==4:
                    nz=z-1
                else:
                    nz=z+1
                if in_bounds(nx,ny,nz,grid_len,grid_hei,grid_dep):
                    nidx=grid_id(nx,ny,nz,grid_len,grid_hei)
                    ntype=grid_type[nidx]
                    if ntype==liquid_type:
                        value+=center-x_in[nidx]
                    elif ntype==air_type:
                        value+=center
                    elif ntype==solid_type:
                        value+=0.0
                else:
                    value+=0.0
        z_out[grid]=alpha*value+beta*y_in[grid]


def create_pressure_operator(
    grid_type,
    grid_len,
    grid_hei,
    grid_dep,
    air_type,
    liquid_type,
    solid_type,
    num_grids,
    device,
):
    device=wp.get_device(device)

    def matvec(x,y,z,alpha,beta):
        wp.launch(
            pressure_matvec,
            dim=num_grids,
            inputs=[
                x,y,z,grid_type,alpha,beta,grid_len,grid_hei,grid_dep,
                air_type,liquid_type,solid_type,num_grids,
            ],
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
    grid_type,
    grid_len,
    grid_hei,
    grid_dep,
    air_type,
    liquid_type,
    solid_type,
    num_grids,
    tol,
    atol,
    maxiter,
    check_every,
    use_cuda_graph,
):
    operator=create_pressure_operator(
        grid_type,grid_len,grid_hei,grid_dep,
        air_type,liquid_type,solid_type,num_grids,grid_pressure.device,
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
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    grid_pressure:wp.array(dtype=float),
    rho0:float,
    dt:float,
    grid_size:float,
    air_type:int,
    liquid_type:int,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        if grid_type[grid]==liquid_type:
            x=grid%grid_len
            y=(grid//grid_len)%grid_hei
            z=grid//(grid_len*grid_hei)
            center_pressure=grid_pressure[grid]
            left=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x-1,y,z,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            right=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x+1,y,z,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            down=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x,y-1,z,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            up=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x,y+1,z,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            back=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x,y,z-1,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            front=neighbor_pressure(
                grid_pressure,grid_type,center_pressure,x,y,z+1,
                grid_len,grid_hei,grid_dep,liquid_type,air_type,
            )
            grad_x=(right-left)/(2.0*grid_size)
            grad_y=(up-down)/(2.0*grid_size)
            grad_z=(front-back)/(2.0*grid_size)
            grid_velocity[grid,0]-=dt*grad_x/rho0
            grid_velocity[grid,1]-=dt*grad_y/rho0
            grid_velocity[grid,2]-=dt*grad_z/rho0


@wp.kernel
def APIC_G2P(
    particle_pos:wp.array(dtype=wp.vec3),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec3),
    grid_type:wp.array(dtype=int),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec3),
    particle_affine:wp.array(dtype=wp.mat33),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    grid_dep:int,
    weight_eps:float,
    lambda_value:float,
    solid_type:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=(cell//grid_len)%grid_hei
        cell_z=cell//(grid_len*grid_hei)
        velocity=wp.vec3(0.0,0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                for offset_z in range(-1,2):
                    x=cell_x+offset_x
                    y=cell_y+offset_y
                    z=cell_z+offset_z
                    if in_bounds(x,y,z,grid_len,grid_hei,grid_dep):
                        grid=grid_id(x,y,z,grid_len,grid_hei)
                        if grid_type[grid]!=solid_type:
                            normalized=(
                                grid_pos[grid]-particle_pos[particle]
                            )/grid_size
                            weight=spline_kernel_3d(normalized)
                            velocity+=weight*wp.vec3(
                                grid_velocity[grid,0],
                                grid_velocity[grid,1],
                                grid_velocity[grid,2],
                            )
                            weight_sum+=weight
        velocity/=wp.max(weight_sum,weight_eps)

        b00=0.0
        b01=0.0
        b02=0.0
        b10=0.0
        b11=0.0
        b12=0.0
        b20=0.0
        b21=0.0
        b22=0.0
        d00=lambda_value
        d01=0.0
        d02=0.0
        d11=lambda_value
        d12=0.0
        d22=lambda_value
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                for offset_z in range(-1,2):
                    x=cell_x+offset_x
                    y=cell_y+offset_y
                    z=cell_z+offset_z
                    if in_bounds(x,y,z,grid_len,grid_hei,grid_dep):
                        grid=grid_id(x,y,z,grid_len,grid_hei)
                        if grid_type[grid]!=solid_type:
                            displacement=grid_pos[grid]-particle_pos[particle]
                            normalized=displacement/grid_size
                            weight=spline_kernel_3d(normalized)
                            delta=wp.vec3(
                                grid_velocity[grid,0],
                                grid_velocity[grid,1],
                                grid_velocity[grid,2],
                            )-velocity
                            b00+=weight*delta[0]*displacement[0]
                            b01+=weight*delta[0]*displacement[1]
                            b02+=weight*delta[0]*displacement[2]
                            b10+=weight*delta[1]*displacement[0]
                            b11+=weight*delta[1]*displacement[1]
                            b12+=weight*delta[1]*displacement[2]
                            b20+=weight*delta[2]*displacement[0]
                            b21+=weight*delta[2]*displacement[1]
                            b22+=weight*delta[2]*displacement[2]
                            d00+=weight*displacement[0]*displacement[0]
                            d01+=weight*displacement[0]*displacement[1]
                            d02+=weight*displacement[0]*displacement[2]
                            d11+=weight*displacement[1]*displacement[1]
                            d12+=weight*displacement[1]*displacement[2]
                            d22+=weight*displacement[2]*displacement[2]
        moment=wp.mat33(d00,d01,d02,d01,d11,d12,d02,d12,d22)
        covariance=wp.mat33(b00,b01,b02,b10,b11,b12,b20,b21,b22)
        particle_velocity[particle]=velocity
        particle_affine[particle]=covariance*wp.inverse(moment)
