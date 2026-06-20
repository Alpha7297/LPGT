import warp as wp
from warp.optim.linear import CG,LinearOperator


@wp.func
def kernel_func(r:float):
    r=wp.abs(r)
    ret=0.0
    if r<0.5:
        ret=0.75-r*r
    elif r<1.5:
        ret=0.5*(1.5-r)*(1.5-r)
    return ret


@wp.func
def dkernel_func(r:float):
    ar=wp.abs(r)
    ret=0.0
    if ar<0.5:
        ret=-2.0*r
    elif ar<1.5:
        if r>0.0:
            ret=-(1.5-r)
        else:
            ret=1.5+r
    return ret


@wp.func
def periodic_diff(a:wp.vec2,b:wp.vec2,domain_x:float,domain_y:float):
    d=a-b
    d[0]-=wp.floor(d[0]/domain_x+0.5)*domain_x
    d[1]-=wp.floor(d[1]/domain_y+0.5)*domain_y
    return d


@wp.func
def wrap_pos(p:wp.vec2,domain_x:float,domain_y:float):
    return wp.vec2(
        p[0]-wp.floor(p[0]/domain_x)*domain_x,
        p[1]-wp.floor(p[1]/domain_y)*domain_y,
    )


@wp.func
def grid_id(x:int,y:int,grid_len:int,grid_hei:int):
    ix=x%grid_len
    iy=y%grid_hei
    if ix<0:
        ix+=grid_len
    if iy<0:
        iy+=grid_hei
    return iy*grid_len+ix


@wp.kernel
def clear_scalar(value:wp.array(dtype=float)):
    value[0]=0.0


@wp.kernel
def clear_grid(
    grid_rho:wp.array(dtype=float),
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_weightx:wp.array(dtype=float),
    grid_weighty:wp.array(dtype=float),
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        grid_rho[i]=0.0
        grid_velx[i]=0.0
        grid_vely[i]=0.0
        grid_weightx[i]=0.0
        grid_weighty[i]=0.0


@wp.kernel
def update_pos(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    dt:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
):
    i=wp.tid()
    if i<num_particles:
        domain_x=grid_size*float(grid_len)
        domain_y=grid_size*float(grid_hei)
        p=wrap_pos(particle_pos[i]+particle_vel[i]*dt,domain_x,domain_y)
        particle_pos[i]=p
        ix=wp.clamp(int(wp.floor(p[0]/grid_size)),0,grid_len-1)
        iy=wp.clamp(int(wp.floor(p[1]/grid_size)),0,grid_hei-1)
        grid_idx[i]=iy*grid_len+ix


@wp.kernel
def P2G(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    particle_C:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_rho:wp.array(dtype=float),
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_weightx:wp.array(dtype=float),
    grid_weighty:wp.array(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_particles:
        domain_x=grid_size*float(grid_len)
        domain_y=grid_size*float(grid_hei)
        cell=grid_idx[i]
        if cell>=0 and cell<num_grids:
            ix=cell%grid_len
            iy=cell//grid_len
            for ox in range(-2,3):
                for oy in range(-2,3):
                    idx=grid_id(ix+ox,iy+oy,grid_len,grid_hei)
                    if idx>=0 and idx<num_grids:
                        center=grid_pos[idx]
                        face_x=center+wp.vec2(0.5*grid_size,0.0)
                        face_y=center+wp.vec2(0.0,0.5*grid_size)
                        r=periodic_diff(center,particle_pos[i],domain_x,domain_y)/grid_size
                        dx1=periodic_diff(face_x,particle_pos[i],domain_x,domain_y)
                        dx2=periodic_diff(face_y,particle_pos[i],domain_x,domain_y)
                        r1=dx1/grid_size
                        r2=dx2/grid_size
                        w=kernel_func(r[0])*kernel_func(r[1])
                        w1=kernel_func(r1[0])*kernel_func(r1[1])
                        w2=kernel_func(r2[0])*kernel_func(r2[1])
                        affine1=particle_vel[i]+particle_C[i]*dx1
                        affine2=particle_vel[i]+particle_C[i]*dx2
                        wp.atomic_add(grid_velx,idx,w1*affine1[0])
                        wp.atomic_add(grid_vely,idx,w2*affine2[1])
                        wp.atomic_add(grid_weightx,idx,w1)
                        wp.atomic_add(grid_weighty,idx,w2)
                        wp.atomic_add(grid_rho,idx,mass*w/(grid_size*grid_size))


@wp.kernel
def normalize_grid(
    grid_rho:wp.array(dtype=float),
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_velx_old:wp.array(dtype=float),
    grid_vely_old:wp.array(dtype=float),
    grid_weightx:wp.array(dtype=float),
    grid_weighty:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        if grid_weightx[i]>0.0:
            grid_velx[i]/=grid_weightx[i]
        if grid_weighty[i]>0.0:
            grid_vely[i]/=grid_weighty[i]
        grid_velx_old[i]=grid_velx[i]
        grid_vely_old[i]=grid_vely[i]
        wp.atomic_add(rho_avg,0,grid_rho[i]/float(num_grids))


@wp.kernel
def compute_divergence(
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_div_v:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        x=i%grid_len
        y=i//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        grid_div_v[i]=(grid_velx[i]-grid_velx[left]+grid_vely[i]-grid_vely[down])/grid_size


@wp.kernel
def apply_viscosity(
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_velx_old:wp.array(dtype=float),
    grid_vely_old:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    dt:float,
    mu:float,
    grid_size:float,
    rho_eps:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        nu=mu/rho0
        inv_h2=1.0/(grid_size*grid_size)
        x=i%grid_len
        y=i//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        right=grid_id(x+1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        lapx=(grid_velx_old[left]+grid_velx_old[right]+grid_velx_old[down]+grid_velx_old[up]-4.0*grid_velx_old[i])*inv_h2
        lapy=(grid_vely_old[left]+grid_vely_old[right]+grid_vely_old[down]+grid_vely_old[up]-4.0*grid_vely_old[i])*inv_h2
        grid_velx[i]=grid_velx_old[i]+dt*nu*lapx
        grid_vely[i]=grid_vely_old[i]+dt*nu*lapy


@wp.kernel
def build_pressure_rhs(
    grid_rho:wp.array(dtype=float),
    grid_div_v:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    pressure_rhs:wp.array(dtype=float),
    pressure_rhs_mean:wp.array(dtype=float),
    dt:float,
    beta:float,
    grid_size:float,
    rho_eps:float,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        rhs=grid_size*grid_size*(beta*(grid_rho[i]-rho0)/(dt*dt)-rho0*grid_div_v[i]/dt)
        pressure_rhs[i]=rhs
        wp.atomic_add(pressure_rhs_mean,0,rhs/float(num_grids))


@wp.kernel
def center_pressure_rhs(
    pressure_rhs:wp.array(dtype=float),
    pressure_rhs_mean:wp.array(dtype=float),
    pressure_anchor:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        if i==pressure_anchor:
            pressure_rhs[i]=0.0
        else:
            pressure_rhs[i]-=pressure_rhs_mean[0]


@wp.kernel
def pressure_matvec(
    x_in:wp.array(dtype=float),
    y_in:wp.array(dtype=float),
    z_out:wp.array(dtype=float),
    alpha:float,
    beta:float,
    grid_len:int,
    grid_hei:int,
    pressure_anchor:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        ax=0.0
        if i==pressure_anchor:
            ax=x_in[i]
        else:
            x=i%grid_len
            y=i//grid_len
            left=grid_id(x-1,y,grid_len,grid_hei)
            right=grid_id(x+1,y,grid_len,grid_hei)
            down=grid_id(x,y-1,grid_len,grid_hei)
            up=grid_id(x,y+1,grid_len,grid_hei)
            ax=4.0*x_in[i]
            if left!=pressure_anchor:
                ax-=x_in[left]
            if right!=pressure_anchor:
                ax-=x_in[right]
            if down!=pressure_anchor:
                ax-=x_in[down]
            if up!=pressure_anchor:
                ax-=x_in[up]
        z_out[i]=alpha*ax+beta*y_in[i]


def create_pressure_operator(grid_len,grid_hei,num_grids,pressure_anchor,device):
    device=wp.get_device(device)

    def matvec(x,y,z,alpha,beta):
        wp.launch(
            kernel=pressure_matvec,
            dim=num_grids,
            inputs=[x,y,z,alpha,beta,grid_len,grid_hei,pressure_anchor,num_grids],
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
    grid_hei,
    num_grids,
    pressure_anchor,
    tol,
    atol,
    maxiter,
    check_every,
    use_cuda_graph,
):
    operator=create_pressure_operator(grid_len,grid_hei,num_grids,pressure_anchor,grid_pressure.device)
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
def update_grid_velocity(
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_pressure:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    dt:float,
    grid_size:float,
    rho_eps:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        x=i%grid_len
        y=i//grid_len
        right=grid_id(x+1,y,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        grid_velx[i]-=dt*(grid_pressure[right]-grid_pressure[i])/(rho0*grid_size)
        grid_vely[i]-=dt*(grid_pressure[up]-grid_pressure[i])/(rho0*grid_size)


@wp.kernel
def G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    particle_vel_old:wp.array(dtype=wp.vec2),
    particle_C:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
):
    i=wp.tid()
    if i<num_particles:
        domain_x=grid_size*float(grid_len)
        domain_y=grid_size*float(grid_hei)
        cell=grid_idx[i]
        if cell>=0 and cell<num_grids:
            ix=cell%grid_len
            iy=cell//grid_len
            wx_sum=0.0
            wy_sum=0.0
            new_velx=0.0
            new_vely=0.0
            c00=0.0
            c01=0.0
            c10=0.0
            c11=0.0
            for ox in range(-2,3):
                for oy in range(-2,3):
                    idx=grid_id(ix+ox,iy+oy,grid_len,grid_hei)
                    if idx>=0 and idx<num_grids:
                        center=grid_pos[idx]
                        face_x=center+wp.vec2(0.5*grid_size,0.0)
                        face_y=center+wp.vec2(0.0,0.5*grid_size)
                        dx1=periodic_diff(face_x,particle_pos[i],domain_x,domain_y)
                        dx2=periodic_diff(face_y,particle_pos[i],domain_x,domain_y)
                        r1=dx1/grid_size
                        r2=dx2/grid_size
                        w1=kernel_func(r1[0])*kernel_func(r1[1])
                        w2=kernel_func(r2[0])*kernel_func(r2[1])
                        velx=grid_velx[idx]
                        vely=grid_vely[idx]
                        new_velx+=w1*velx
                        new_vely+=w2*vely
                        c00+=w1*velx*dx1[0]
                        c01+=w1*velx*dx1[1]
                        c10+=w2*vely*dx2[0]
                        c11+=w2*vely*dx2[1]
                        wx_sum+=w1
                        wy_sum+=w2
            old_vel=particle_vel[i]
            if wx_sum>0.0:
                new_velx/=wx_sum
            else:
                new_velx=old_vel[0]
            if wy_sum>0.0:
                new_vely/=wy_sum
            else:
                new_vely=old_vel[1]
            particle_vel_old[i]=old_vel
            particle_vel[i]=wp.vec2(new_velx,new_vely)
            particle_C[i]=wp.mat22(c00,c01,c10,c11)*(4.0/(grid_size*grid_size))
