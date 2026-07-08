import warp as wp

from model import model2


FIT_LAMBDA=1.0e-5

Vec6=wp.types.vector(length=6,dtype=float)
Mat66=wp.types.matrix(shape=(6,6),dtype=float)


@wp.func
def solve6(matrix:Mat66,rhs:Vec6):
    a=matrix
    b=rhs
    ok=bool(True)
    for pivot in range(6):
        best=pivot
        best_abs=wp.abs(a[pivot,pivot])
        for row in range(6):
            if row>pivot:
                value_abs=wp.abs(a[row,pivot])
                if value_abs>best_abs:
                    best_abs=value_abs
                    best=row
        if best_abs<1.0e-20:
            ok=bool(False)
        if best!=pivot:
            for col in range(6):
                temporary=a[pivot,col]
                a[pivot,col]=a[best,col]
                a[best,col]=temporary
            temporary_rhs=b[pivot]
            b[pivot]=b[best]
            b[best]=temporary_rhs
        pivot_value=a[pivot,pivot]
        if wp.abs(pivot_value)>1.0e-20:
            inv_pivot=1.0/pivot_value
            for col in range(6):
                a[pivot,col]=a[pivot,col]*inv_pivot
            b[pivot]=b[pivot]*inv_pivot
            for row in range(6):
                if row!=pivot:
                    factor=a[row,pivot]
                    for col in range(6):
                        a[row,col]=a[row,col]-factor*a[pivot,col]
                    b[row]=b[row]-factor*b[pivot]
    return b,ok


@wp.func
def basis_value(index:int,dx:float,dy:float):
    value=float(1.0)
    if index==1:
        value=dx
    elif index==2:
        value=dy
    elif index==3:
        value=0.5*dx*dx
    elif index==4:
        value=dx*dy
    elif index==5:
        value=0.5*dy*dy
    return value


@wp.kernel
def polypic_g2p_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    hessian:wp.array4d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    fit_lambda:float,
):
    particle=wp.tid()
    point=particle_pos[particle]
    point_h=point*float(grid_len)
    base_x=int(0)
    base_y=int(0)
    if component==0:
        base_x=int(wp.floor(point_h[0]))
        base_y=int(wp.floor(point_h[1]-0.5))
    else:
        base_x=int(wp.floor(point_h[0]-0.5))
        base_y=int(wp.floor(point_h[1]))
    search=int(wp.ceil(radius))+1
    matrix=Mat66(0.0)
    rhs=Vec6(0.0)
    for oy in range(-search,search+1):
        gy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            gx=(base_x+ox)%grid_len
            center_x=model2.face_center_x(gx,component)/float(grid_len)
            center_y=model2.face_center_y(gy,component)/float(grid_len)
            dx=model2.periodic_delta(center_x,point[0])
            dy=model2.periodic_delta(center_y,point[1])
            weight=model2.kernel_weight(dx*float(grid_len),dy*float(grid_len),radius)
            if weight>0.0:
                value=face_values[model2.grid_id(gx,gy,grid_len)]
                for i in range(6):
                    bi=basis_value(i,dx,dy)
                    rhs[i]+=weight*bi*value
                    for j in range(6):
                        bj=basis_value(j,dx,dy)
                        matrix[i,j]+=weight*bi*bj
    for index in range(3,6):
        matrix[index,index]+=fit_lambda
    coeff,ok=solve6(matrix,rhs)
    if ok:
        particle_velocity[particle,component]=coeff[0]
        affine[particle,component,0]=coeff[1]
        affine[particle,component,1]=coeff[2]
        hessian[particle,component,0,0]=coeff[3]
        hessian[particle,component,0,1]=coeff[4]
        hessian[particle,component,1,0]=coeff[4]
        hessian[particle,component,1,1]=coeff[5]
    else:
        particle_velocity[particle,component]=0.0
        affine[particle,component,0]=0.0
        affine[particle,component,1]=0.0
        hessian[particle,component,0,0]=0.0
        hessian[particle,component,0,1]=0.0
        hessian[particle,component,1,0]=0.0
        hessian[particle,component,1,1]=0.0


@wp.kernel
def polypic_p2g_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    hessian:wp.array4d(dtype=float),
    face_values:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
):
    face=wp.tid()
    gx=face%grid_len
    gy=face//grid_len
    center_x=model2.face_center_x(gx,component)/float(grid_len)
    center_y=model2.face_center_y(gy,component)/float(grid_len)
    numerator=float(0.0)
    denominator=float(0.0)
    for particle in range(particle_count):
        point=particle_pos[particle]
        dx=model2.periodic_delta(center_x,point[0])
        dy=model2.periodic_delta(center_y,point[1])
        weight=model2.kernel_weight(dx*float(grid_len),dy*float(grid_len),radius)*particle_mass[particle]
        if weight>0.0:
            reconstructed=(
                particle_velocity[particle,component]+
                affine[particle,component,0]*dx+
                affine[particle,component,1]*dy+
                0.5*hessian[particle,component,0,0]*dx*dx+
                hessian[particle,component,0,1]*dx*dy+
                0.5*hessian[particle,component,1,1]*dy*dy
            )
            numerator+=weight*reconstructed
            denominator+=weight
    if denominator>1.0e-12:
        face_values[face]=numerator/denominator
    else:
        face_values[face]=0.0


def g2p_warp(inputs):
    particle_velocity=wp.empty(
        (inputs["particle_count"],2),
        dtype=float,
        device=inputs["device"],
    )
    affine=wp.empty(
        (inputs["particle_count"],2,2),
        dtype=float,
        device=inputs["device"],
    )
    hessian=wp.empty(
        (inputs["particle_count"],2,2,2),
        dtype=float,
        device=inputs["device"],
    )
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            polypic_g2p_component_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,affine,hessian,
                inputs["particle_count"],inputs["grid_len"],int(component),
                float(model2.KERNEL_RADIUS),float(FIT_LAMBDA)
            ],
            device=inputs["device"],
        )
    return particle_velocity,affine,hessian


def p2g_faces_warp(inputs,particle_velocity,affine,hessian):
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            polypic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_mass"],particle_velocity,
                affine,hessian,face_values,inputs["particle_count"],
                inputs["grid_len"],int(component),float(model2.KERNEL_RADIUS)
            ],
            device=inputs["device"],
        )
    grid_output=model2.make_grid_output(
        face_u,face_v,inputs["density"],inputs["grid_len"],inputs["device"]
    )
    return face_u,face_v,grid_output


def p2g_warp(inputs,particle_velocity,affine,hessian):
    _,_,grid_output=p2g_faces_warp(inputs,particle_velocity,affine,hessian)
    return grid_output


def roundtrip_warp(sample,device=None):
    inputs=model2.to_warp_inputs(sample,device)
    particle_velocity,affine,hessian=g2p_warp(inputs)
    grid_output=p2g_warp(inputs,particle_velocity,affine,hessian)
    return particle_velocity,grid_output


def roundtrip(sample,device=None):
    particle_velocity,grid_output=roundtrip_warp(sample,device)
    return particle_velocity.numpy(),grid_output.numpy()
