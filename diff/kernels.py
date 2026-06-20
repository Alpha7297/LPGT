import warp as wp
from warp.optim.linear import CG,LinearOperator


@wp.kernel
def init_linear_weight(
    weight:wp.array2d(dtype=float),
    in_dim:int,
    out_dim:int,
    bound:float,
    seed:int,
):
    tid=wp.tid()
    if tid<in_dim*out_dim:
        in_id=tid//out_dim
        out_id=tid%out_dim
        state=wp.rand_init(seed,tid)
        weight[in_id,out_id]=wp.randf(state,-bound,bound)


@wp.kernel
def init_conv2d_weight(
    weight:wp.array4d(dtype=float),
    in_channels:int,
    out_channels:int,
    kernel_size:int,
    bound:float,
    seed:int,
):
    tid=wp.tid()
    count=out_channels*kernel_size*kernel_size*in_channels
    if tid<count:
        in_channel=tid%in_channels
        index=tid//in_channels
        kernel_x=index%kernel_size
        index=index//kernel_size
        kernel_y=index%kernel_size
        out_channel=index//kernel_size
        state=wp.rand_init(seed,tid)
        weight[out_channel,kernel_y,kernel_x,in_channel]=wp.randf(state,-bound,bound)


@wp.kernel
def linear_forward(
    inputs:wp.array2d(dtype=float),
    weight:wp.array2d(dtype=float),
    bias:wp.array(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    in_dim:int,
    out_dim:int,
):
    tid=wp.tid()
    if tid<batch_size*out_dim:
        batch_id=tid//out_dim
        out_id=tid%out_dim
        value=bias[out_id]
        for in_id in range(in_dim):
            value+=inputs[batch_id,in_id]*weight[in_id,out_id]
        outputs[batch_id,out_id]=value


@wp.kernel
def silu_2d_forward(
    inputs:wp.array2d(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    feature_dim:int,
):
    tid=wp.tid()
    if tid<batch_size*feature_dim:
        batch_id=tid//feature_dim
        feature_id=tid%feature_dim
        value=inputs[batch_id,feature_id]
        outputs[batch_id,feature_id]=value/(1.0+wp.exp(-value))


@wp.kernel
def concatenate_2d_forward(
    left:wp.array2d(dtype=float),
    right:wp.array2d(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    left_dim:int,
    right_dim:int,
):
    tid=wp.tid()
    out_dim=left_dim+right_dim
    if tid<batch_size*out_dim:
        batch_id=tid//out_dim
        out_id=tid%out_dim
        if out_id<left_dim:
            outputs[batch_id,out_id]=left[batch_id,out_id]
        else:
            outputs[batch_id,out_id]=right[batch_id,out_id-left_dim]


@wp.kernel
def tanh_scale_mat22_forward(
    inputs:wp.array2d(dtype=float),
    outputs:wp.array(dtype=wp.mat22),
    batch_size:int,
    scale:float,
):
    batch_id=wp.tid()
    if batch_id<batch_size:
        outputs[batch_id]=scale*wp.mat22(
            wp.tanh(inputs[batch_id,0]),
            wp.tanh(inputs[batch_id,1]),
            wp.tanh(inputs[batch_id,2]),
            wp.tanh(inputs[batch_id,3]),
        )


@wp.kernel
def tanh_scale_grid_decoder_forward(
    inputs:wp.array2d(dtype=float),
    delta_velocity:wp.array2d(dtype=float),
    affine:wp.array(dtype=wp.mat22),
    batch_size:int,
    velocity_scale:float,
    affine_scale:float,
):
    batch_id=wp.tid()
    if batch_id<batch_size:
        delta_velocity[batch_id,0]=velocity_scale*wp.tanh(inputs[batch_id,0])
        delta_velocity[batch_id,1]=velocity_scale*wp.tanh(inputs[batch_id,1])
        affine[batch_id]=affine_scale*wp.mat22(
            wp.tanh(inputs[batch_id,2]),
            wp.tanh(inputs[batch_id,3]),
            wp.tanh(inputs[batch_id,4]),
            wp.tanh(inputs[batch_id,5]),
        )


@wp.kernel
def tanh_scale_2d_forward(
    inputs:wp.array2d(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    feature_dim:int,
    scale:float,
):
    tid=wp.tid()
    if tid<batch_size*feature_dim:
        batch_id=tid//feature_dim
        feature=tid%feature_dim
        outputs[batch_id,feature]=scale*wp.tanh(inputs[batch_id,feature])


@wp.kernel
def circular_conv2d_forward(
    inputs:wp.array4d(dtype=float),
    weight:wp.array4d(dtype=float),
    bias:wp.array(dtype=float),
    outputs:wp.array4d(dtype=float),
    batch_size:int,
    height:int,
    width:int,
    in_channels:int,
    out_channels:int,
    kernel_size:int,
):
    tid=wp.tid()
    count=batch_size*height*width*out_channels
    if tid<count:
        out_channel=tid%out_channels
        index=tid//out_channels
        x=index%width
        index=index//width
        y=index%height
        batch_id=index//height
        radius=kernel_size//2
        value=bias[out_channel]
        for kernel_y in range(kernel_size):
            sample_y=(y+kernel_y-radius+height)%height
            for kernel_x in range(kernel_size):
                sample_x=(x+kernel_x-radius+width)%width
                for in_channel in range(in_channels):
                    value+=inputs[batch_id,sample_y,sample_x,in_channel]*weight[out_channel,kernel_y,kernel_x,in_channel]
        outputs[batch_id,y,x,out_channel]=value


@wp.kernel
def silu_4d_forward(
    inputs:wp.array4d(dtype=float),
    outputs:wp.array4d(dtype=float),
    batch_size:int,
    height:int,
    width:int,
    channels:int,
):
    tid=wp.tid()
    count=batch_size*height*width*channels
    if tid<count:
        channel=tid%channels
        index=tid//channels
        x=index%width
        index=index//width
        y=index%height
        batch_id=index//height
        value=inputs[batch_id,y,x,channel]
        outputs[batch_id,y,x,channel]=value/(1.0+wp.exp(-value))


@wp.kernel
def add_4d_forward(
    left:wp.array4d(dtype=float),
    right:wp.array4d(dtype=float),
    outputs:wp.array4d(dtype=float),
    batch_size:int,
    height:int,
    width:int,
    channels:int,
):
    tid=wp.tid()
    count=batch_size*height*width*channels
    if tid<count:
        channel=tid%channels
        index=tid//channels
        x=index%width
        index=index//width
        y=index%height
        batch_id=index//height
        outputs[batch_id,y,x,channel]=left[batch_id,y,x,channel]+right[batch_id,y,x,channel]


@wp.func
def interpolation_kernel(r:float):
    r=wp.abs(r)
    value=0.0
    if r<0.5:
        value=0.75-r*r
    elif r<1.5:
        value=0.5*(1.5-r)*(1.5-r)
    return value


@wp.func
def periodic_diff(a:wp.vec2,b:wp.vec2,domain_x:float,domain_y:float):
    difference=a-b
    difference[0]-=wp.floor(difference[0]/domain_x+0.5)*domain_x
    difference[1]-=wp.floor(difference[1]/domain_y+0.5)*domain_y
    return difference


@wp.func
def wrap_pos(position:wp.vec2,domain_x:float,domain_y:float):
    return wp.vec2(
        position[0]-wp.floor(position[0]/domain_x)*domain_x,
        position[1]-wp.floor(position[1]/domain_y)*domain_y,
    )


@wp.func
def grid_id(x:int,y:int,grid_len:int,grid_hei:int):
    wrapped_x=x%grid_len
    wrapped_y=y%grid_hei
    if wrapped_x<0:
        wrapped_x+=grid_len
    if wrapped_y<0:
        wrapped_y+=grid_hei
    return wrapped_y*grid_len+wrapped_x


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
    grid=wp.tid()
    if grid<num_grids:
        grid_rho[grid]=0.0
        grid_velx[grid]=0.0
        grid_vely[grid]=0.0
        grid_weightx[grid]=0.0
        grid_weighty[grid]=0.0


@wp.kernel
def clear_learned_grid(
    grid_rho:wp.array(dtype=float),
    grid_velocity_sum:wp.array2d(dtype=float),
    grid_weight:wp.array(dtype=float),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        grid_rho[grid]=0.0
        grid_velocity_sum[grid,0]=0.0
        grid_velocity_sum[grid,1]=0.0
        grid_weight[grid]=0.0


@wp.kernel
def update_particle_position(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    dt:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        domain_x=grid_size*float(grid_len)
        domain_y=grid_size*float(grid_hei)
        position=wrap_pos(particle_pos[particle]+particle_vel[particle]*dt,domain_x,domain_y)
        particle_pos[particle]=position
        x=wp.clamp(int(wp.floor(position[0]/grid_size)),0,grid_len-1)
        y=wp.clamp(int(wp.floor(position[1]/grid_size)),0,grid_hei-1)
        grid_idx[particle]=y*grid_len+x


@wp.kernel
def PIC_P2G(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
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
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    face_x=center+wp.vec2(0.5*grid_size,0.0)
                    face_y=center+wp.vec2(0.0,0.5*grid_size)
                    center_r=periodic_diff(center,particle_pos[particle],domain_x,domain_y)/grid_size
                    face_x_r=periodic_diff(face_x,particle_pos[particle],domain_x,domain_y)/grid_size
                    face_y_r=periodic_diff(face_y,particle_pos[particle],domain_x,domain_y)/grid_size
                    weight=interpolation_kernel(center_r[0])*interpolation_kernel(center_r[1])
                    weight_x=interpolation_kernel(face_x_r[0])*interpolation_kernel(face_x_r[1])
                    weight_y=interpolation_kernel(face_y_r[0])*interpolation_kernel(face_y_r[1])
                    wp.atomic_add(grid_velx,grid,weight_x*particle_vel[particle][0])
                    wp.atomic_add(grid_vely,grid,weight_y*particle_vel[particle][1])
                    wp.atomic_add(grid_weightx,grid,weight_x)
                    wp.atomic_add(grid_weighty,grid,weight_y)
                    wp.atomic_add(grid_rho,grid,mass*weight/(grid_size*grid_size))


@wp.kernel
def APIC_P2G(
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
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    face_x=center+wp.vec2(0.5*grid_size,0.0)
                    face_y=center+wp.vec2(0.0,0.5*grid_size)
                    center_r=periodic_diff(center,particle_pos[particle],domain_x,domain_y)/grid_size
                    face_x_delta=periodic_diff(face_x,particle_pos[particle],domain_x,domain_y)
                    face_y_delta=periodic_diff(face_y,particle_pos[particle],domain_x,domain_y)
                    face_x_r=face_x_delta/grid_size
                    face_y_r=face_y_delta/grid_size
                    weight=interpolation_kernel(center_r[0])*interpolation_kernel(center_r[1])
                    weight_x=interpolation_kernel(face_x_r[0])*interpolation_kernel(face_x_r[1])
                    weight_y=interpolation_kernel(face_y_r[0])*interpolation_kernel(face_y_r[1])
                    affine_x=particle_vel[particle]+particle_C[particle]*face_x_delta
                    affine_y=particle_vel[particle]+particle_C[particle]*face_y_delta
                    wp.atomic_add(grid_velx,grid,weight_x*affine_x[0])
                    wp.atomic_add(grid_vely,grid,weight_y*affine_y[1])
                    wp.atomic_add(grid_weightx,grid,weight_x)
                    wp.atomic_add(grid_weighty,grid,weight_y)
                    wp.atomic_add(grid_rho,grid,mass*weight/(grid_size*grid_size))


@wp.kernel
def learned_PIC_P2G(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_rho:wp.array(dtype=float),
    grid_velocity_sum:wp.array2d(dtype=float),
    grid_weight:wp.array(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    center_delta=periodic_diff(center,particle_pos[particle],domain_x,domain_y)
                    center_r=center_delta/grid_size
                    weight=interpolation_kernel(center_r[0])*interpolation_kernel(center_r[1])
                    learned_velocity=particle_vel[particle]+particle_affine[particle]*center_delta
                    wp.atomic_add(grid_velocity_sum,grid,0,weight*learned_velocity[0])
                    wp.atomic_add(grid_velocity_sum,grid,1,weight*learned_velocity[1])
                    wp.atomic_add(grid_weight,grid,weight)
                    wp.atomic_add(grid_rho,grid,mass*weight/(grid_size*grid_size))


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
    grid=wp.tid()
    if grid<num_grids:
        if grid_weightx[grid]>0.0:
            grid_velx[grid]/=grid_weightx[grid]
        if grid_weighty[grid]>0.0:
            grid_vely[grid]/=grid_weighty[grid]
        grid_velx_old[grid]=grid_velx[grid]
        grid_vely_old[grid]=grid_vely[grid]
        wp.atomic_add(rho_avg,0,grid_rho[grid]/float(num_grids))


@wp.kernel
def normalize_learned_grid(
    grid_rho:wp.array(dtype=float),
    grid_velocity_sum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_velocity_old:wp.array2d(dtype=float),
    grid_weight:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        velocity_x=0.0
        velocity_y=0.0
        if grid_weight[grid]>0.0:
            velocity_x=grid_velocity_sum[grid,0]/grid_weight[grid]
            velocity_y=grid_velocity_sum[grid,1]/grid_weight[grid]
        grid_velocity[grid,0]=velocity_x
        grid_velocity[grid,1]=velocity_y
        grid_velocity_old[grid,0]=velocity_x
        grid_velocity_old[grid,1]=velocity_y
        wp.atomic_add(rho_avg,0,grid_rho[grid]/float(num_grids))


@wp.kernel
def compute_divergence(
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    grid_divergence:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        grid_divergence[grid]=(grid_velx[grid]-grid_velx[left]+grid_vely[grid]-grid_vely[down])/grid_size


@wp.kernel
def compute_learned_divergence(
    grid_velocity:wp.array2d(dtype=float),
    grid_divergence:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        grid_divergence[grid]=(
            grid_velocity[grid,0]-grid_velocity[left,0]
            +grid_velocity[grid,1]-grid_velocity[down,1]
        )/grid_size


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
    grid=wp.tid()
    if grid<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        nu=mu/rho0
        inv_h2=1.0/(grid_size*grid_size)
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        right=grid_id(x+1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        laplacian_x=(grid_velx_old[left]+grid_velx_old[right]+grid_velx_old[down]+grid_velx_old[up]-4.0*grid_velx_old[grid])*inv_h2
        laplacian_y=(grid_vely_old[left]+grid_vely_old[right]+grid_vely_old[down]+grid_vely_old[up]-4.0*grid_vely_old[grid])*inv_h2
        grid_velx[grid]=grid_velx_old[grid]+dt*nu*laplacian_x
        grid_vely[grid]=grid_vely_old[grid]+dt*nu*laplacian_y


@wp.kernel
def apply_learned_viscosity(
    grid_velocity:wp.array2d(dtype=float),
    grid_velocity_old:wp.array2d(dtype=float),
    rho_avg:wp.array(dtype=float),
    dt:float,
    mu:float,
    grid_size:float,
    rho_eps:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        nu=mu/rho0
        inv_h2=1.0/(grid_size*grid_size)
        x=grid%grid_len
        y=grid//grid_len
        left=grid_id(x-1,y,grid_len,grid_hei)
        right=grid_id(x+1,y,grid_len,grid_hei)
        down=grid_id(x,y-1,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        laplacian_x=(
            grid_velocity_old[left,0]+grid_velocity_old[right,0]
            +grid_velocity_old[down,0]+grid_velocity_old[up,0]
            -4.0*grid_velocity_old[grid,0]
        )*inv_h2
        laplacian_y=(
            grid_velocity_old[left,1]+grid_velocity_old[right,1]
            +grid_velocity_old[down,1]+grid_velocity_old[up,1]
            -4.0*grid_velocity_old[grid,1]
        )*inv_h2
        grid_velocity[grid,0]=grid_velocity_old[grid,0]+dt*nu*laplacian_x
        grid_velocity[grid,1]=grid_velocity_old[grid,1]+dt*nu*laplacian_y


@wp.kernel
def build_pressure_rhs(
    grid_rho:wp.array(dtype=float),
    grid_divergence:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    pressure_rhs:wp.array(dtype=float),
    pressure_rhs_mean:wp.array(dtype=float),
    dt:float,
    beta:float,
    grid_size:float,
    rho_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        rhs=grid_size*grid_size*(beta*(grid_rho[grid]-rho0)/(dt*dt)-rho0*grid_divergence[grid]/dt)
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
    grid_hei:int,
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
            left=grid_id(x-1,y,grid_len,grid_hei)
            right=grid_id(x+1,y,grid_len,grid_hei)
            down=grid_id(x,y-1,grid_len,grid_hei)
            up=grid_id(x,y+1,grid_len,grid_hei)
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


def create_pressure_operator(grid_len,grid_hei,num_grids,pressure_anchor,device):
    device=wp.get_device(device)

    def matvec(x,y,z,alpha,beta):
        wp.launch(
            pressure_matvec,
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
    grid=wp.tid()
    if grid<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        x=grid%grid_len
        y=grid//grid_len
        right=grid_id(x+1,y,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        grid_velx[grid]-=dt*(grid_pressure[right]-grid_pressure[grid])/(rho0*grid_size)
        grid_vely[grid]-=dt*(grid_pressure[up]-grid_pressure[grid])/(rho0*grid_size)


@wp.kernel
def update_learned_grid_velocity(
    grid_velocity:wp.array2d(dtype=float),
    grid_pressure:wp.array(dtype=float),
    rho_avg:wp.array(dtype=float),
    dt:float,
    grid_size:float,
    rho_eps:float,
    grid_len:int,
    grid_hei:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        rho0=wp.max(rho_avg[0],rho_eps)
        x=grid%grid_len
        y=grid//grid_len
        right=grid_id(x+1,y,grid_len,grid_hei)
        up=grid_id(x,y+1,grid_len,grid_hei)
        grid_velocity[grid,0]-=dt*(grid_pressure[right]-grid_pressure[grid])/(rho0*grid_size)
        grid_velocity[grid,1]-=dt*(grid_pressure[up]-grid_pressure[grid])/(rho0*grid_size)


@wp.kernel
def PIC_G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velx:wp.array(dtype=float),
    grid_vely:wp.array(dtype=float),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            velocity_x=0.0
            velocity_y=0.0
            weight_x_sum=0.0
            weight_y_sum=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    face_x=center+wp.vec2(0.5*grid_size,0.0)
                    face_y=center+wp.vec2(0.0,0.5*grid_size)
                    face_x_r=periodic_diff(face_x,particle_pos[particle],domain_x,domain_y)/grid_size
                    face_y_r=periodic_diff(face_y,particle_pos[particle],domain_x,domain_y)/grid_size
                    weight_x=interpolation_kernel(face_x_r[0])*interpolation_kernel(face_x_r[1])
                    weight_y=interpolation_kernel(face_y_r[0])*interpolation_kernel(face_y_r[1])
                    velocity_x+=weight_x*grid_velx[grid]
                    velocity_y+=weight_y*grid_vely[grid]
                    weight_x_sum+=weight_x
                    weight_y_sum+=weight_y
            old_velocity=particle_vel[particle]
            if weight_x_sum>0.0:
                velocity_x/=weight_x_sum
            else:
                velocity_x=old_velocity[0]
            if weight_y_sum>0.0:
                velocity_y/=weight_y_sum
            else:
                velocity_y=old_velocity[1]
            particle_vel[particle]=wp.vec2(velocity_x,velocity_y)


@wp.kernel
def APIC_G2P(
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
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            velocity_x=0.0
            velocity_y=0.0
            weight_x_sum=0.0
            weight_y_sum=0.0
            c00=0.0
            c01=0.0
            c10=0.0
            c11=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    face_x=center+wp.vec2(0.5*grid_size,0.0)
                    face_y=center+wp.vec2(0.0,0.5*grid_size)
                    face_x_delta=periodic_diff(face_x,particle_pos[particle],domain_x,domain_y)
                    face_y_delta=periodic_diff(face_y,particle_pos[particle],domain_x,domain_y)
                    face_x_r=face_x_delta/grid_size
                    face_y_r=face_y_delta/grid_size
                    weight_x=interpolation_kernel(face_x_r[0])*interpolation_kernel(face_x_r[1])
                    weight_y=interpolation_kernel(face_y_r[0])*interpolation_kernel(face_y_r[1])
                    velocity_x+=weight_x*grid_velx[grid]
                    velocity_y+=weight_y*grid_vely[grid]
                    c00+=weight_x*grid_velx[grid]*face_x_delta[0]
                    c01+=weight_x*grid_velx[grid]*face_x_delta[1]
                    c10+=weight_y*grid_vely[grid]*face_y_delta[0]
                    c11+=weight_y*grid_vely[grid]*face_y_delta[1]
                    weight_x_sum+=weight_x
                    weight_y_sum+=weight_y
            old_velocity=particle_vel[particle]
            if weight_x_sum>0.0:
                velocity_x/=weight_x_sum
            else:
                velocity_x=old_velocity[0]
            if weight_y_sum>0.0:
                velocity_y/=weight_y_sum
            else:
                velocity_y=old_velocity[1]
            particle_vel_old[particle]=old_velocity
            particle_vel[particle]=wp.vec2(velocity_x,velocity_y)
            particle_C[particle]=wp.mat22(c00,c01,c10,c11)*(4.0/(grid_size*grid_size))


@wp.kernel
def learned_PIC_G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    grid_delta_velocity:wp.array2d(dtype=float),
    grid_affine:wp.array(dtype=wp.mat22),
    particle_grid_velocity:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            velocity=wp.vec2(0.0,0.0)
            weight_sum=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    center=grid_pos[grid]
                    center_delta=periodic_diff(particle_pos[particle],center,domain_x,domain_y)
                    center_r=center_delta/grid_size
                    weight=interpolation_kernel(center_r[0])*interpolation_kernel(center_r[1])
                    center_velocity=wp.vec2(
                        grid_velocity[grid,0]+grid_delta_velocity[grid,0],
                        grid_velocity[grid,1]+grid_delta_velocity[grid,1],
                    )
                    velocity+=weight*(center_velocity+grid_affine[grid]*center_delta)
                    weight_sum+=weight
            if weight_sum>0.0:
                velocity/=weight_sum
            particle_grid_velocity[particle,0]=velocity[0]
            particle_grid_velocity[particle,1]=velocity[1]


@wp.kernel
def sum_particle_delta_velocity(
    particle_delta_velocity:wp.array2d(dtype=float),
    momentum_x:wp.array(dtype=float),
    momentum_y:wp.array(dtype=float),
    mass:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        wp.atomic_add(momentum_x,0,mass*particle_delta_velocity[particle,0])
        wp.atomic_add(momentum_y,0,mass*particle_delta_velocity[particle,1])


@wp.kernel
def apply_learned_PIC_G2P(
    particle_grid_velocity:wp.array2d(dtype=float),
    particle_delta_velocity:wp.array2d(dtype=float),
    particle_vel:wp.array(dtype=wp.vec2),
    momentum_x:wp.array(dtype=float),
    momentum_y:wp.array(dtype=float),
    total_mass:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        mean_delta=wp.vec2(momentum_x[0]/total_mass,momentum_y[0]/total_mass)
        grid_velocity=wp.vec2(
            particle_grid_velocity[particle,0],
            particle_grid_velocity[particle,1],
        )
        delta_velocity=wp.vec2(
            particle_delta_velocity[particle,0],
            particle_delta_velocity[particle,1],
        )
        particle_vel[particle]=grid_velocity+delta_velocity-mean_delta


@wp.kernel
def clear_grid_latent(
    grid_latent_sum:wp.array2d(dtype=float),
    grid_latent_weight:wp.array(dtype=float),
    num_grids:int,
    latent_dim:int,
):
    tid=wp.tid()
    if tid<num_grids*latent_dim:
        grid=tid//latent_dim
        feature=tid%latent_dim
        grid_latent_sum[grid,feature]=0.0
        if feature==0:
            grid_latent_weight[grid]=0.0


@wp.kernel
def scatter_particle_latent(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_latent_sum:wp.array2d(dtype=float),
    grid_latent_weight:wp.array(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
    latent_dim:int,
):
    tid=wp.tid()
    if tid<num_particles*latent_dim:
        particle=tid//latent_dim
        feature=tid%latent_dim
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    distance=periodic_diff(grid_pos[grid],particle_pos[particle],domain_x,domain_y)/grid_size
                    weight=interpolation_kernel(distance[0])*interpolation_kernel(distance[1])*mass
                    wp.atomic_add(grid_latent_sum,grid,feature,weight*particle_latent[particle,feature])
                    if feature==0:
                        wp.atomic_add(grid_latent_weight,grid,weight)


@wp.kernel
def normalize_grid_latent(
    grid_latent_sum:wp.array2d(dtype=float),
    grid_latent_weight:wp.array(dtype=float),
    grid_latent:wp.array2d(dtype=float),
    weight_eps:float,
    num_grids:int,
    latent_dim:int,
):
    tid=wp.tid()
    if tid<num_grids*latent_dim:
        grid=tid//latent_dim
        feature=tid%latent_dim
        grid_latent[grid,feature]=grid_latent_sum[grid,feature]/wp.max(grid_latent_weight[grid],weight_eps)


@wp.kernel
def gather_grid_context(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_context:wp.array2d(dtype=float),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    particle_context:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    num_grids:int,
    context_dim:int,
):
    tid=wp.tid()
    if tid<num_particles*context_dim:
        particle=tid//context_dim
        feature=tid%context_dim
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=cell%grid_len
            cell_y=cell//grid_len
            value=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    grid=grid_id(cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei)
                    distance=periodic_diff(grid_pos[grid],particle_pos[particle],domain_x,domain_y)/grid_size
                    weight=interpolation_kernel(distance[0])*interpolation_kernel(distance[1])
                    value+=weight*grid_context[grid,feature]
            particle_context[particle,feature]=value
