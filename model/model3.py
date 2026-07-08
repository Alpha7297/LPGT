import warp as wp

from model import model2


FIT_LAMBDA=1.0e-6


@wp.kernel
def apic_g2p_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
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
    m00=float(0.0)
    m01=float(0.0)
    m02=float(0.0)
    m11=float(0.0)
    m12=float(0.0)
    m22=float(0.0)
    b0=float(0.0)
    b1=float(0.0)
    b2=float(0.0)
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
                m00+=weight
                m01+=weight*dx
                m02+=weight*dy
                m11+=weight*dx*dx
                m12+=weight*dx*dy
                m22+=weight*dy*dy
                b0+=weight*value
                b1+=weight*dx*value
                b2+=weight*dy*value
    m11+=fit_lambda
    m22+=fit_lambda
    det=(
        m00*(m11*m22-m12*m12)-
        m01*(m01*m22-m12*m02)+
        m02*(m01*m12-m11*m02)
    )
    if wp.abs(det)>1.0e-20:
        inv00=(m11*m22-m12*m12)/det
        inv01=(m02*m12-m01*m22)/det
        inv02=(m01*m12-m02*m11)/det
        inv11=(m00*m22-m02*m02)/det
        inv12=(m01*m02-m00*m12)/det
        inv22=(m00*m11-m01*m01)/det
        c0=inv00*b0+inv01*b1+inv02*b2
        c1=inv01*b0+inv11*b1+inv12*b2
        c2=inv02*b0+inv12*b1+inv22*b2
        particle_velocity[particle,component]=c0
        affine[particle,component,0]=c1
        affine[particle,component,1]=c2
    else:
        particle_velocity[particle,component]=0.0
        affine[particle,component,0]=0.0
        affine[particle,component,1]=0.0


@wp.kernel
def apic_p2g_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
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
                affine[particle,component,1]*dy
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
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            apic_g2p_component_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,affine,
                inputs["particle_count"],inputs["grid_len"],int(component),
                float(model2.KERNEL_RADIUS),float(FIT_LAMBDA)
            ],
            device=inputs["device"],
        )
    return particle_velocity,affine


def p2g_faces_warp(inputs,particle_velocity,affine):
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_mass"],particle_velocity,
                affine,face_values,inputs["particle_count"],inputs["grid_len"],
                int(component),float(model2.KERNEL_RADIUS)
            ],
            device=inputs["device"],
        )
    grid_output=model2.make_grid_output(
        face_u,face_v,inputs["density"],inputs["grid_len"],inputs["device"]
    )
    return face_u,face_v,grid_output


def p2g_warp(inputs,particle_velocity,affine):
    _,_,grid_output=p2g_faces_warp(inputs,particle_velocity,affine)
    return grid_output


def roundtrip_warp(sample,device=None):
    inputs=model2.to_warp_inputs(sample,device)
    particle_velocity,affine=g2p_warp(inputs)
    grid_output=p2g_warp(inputs,particle_velocity,affine)
    return particle_velocity,grid_output


def roundtrip(sample,device=None):
    particle_velocity,grid_output=roundtrip_warp(sample,device)
    return particle_velocity.numpy(),grid_output.numpy()
