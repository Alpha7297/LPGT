import os
import sys

import numpy as np
import warp as wp


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

from model import train


KERNEL_NAME="biweight"
KERNEL_RADIUS=2.5


@wp.func
def periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def kernel_1d(value:float,radius:float):
    absolute=wp.abs(value)
    if absolute>=radius:
        return 0.0
    normalized=value/radius
    base=1.0-normalized*normalized
    return (15.0/16.0)*base*base/radius


@wp.func
def kernel_weight(dx:float,dy:float,radius:float):
    return kernel_1d(dx,radius)*kernel_1d(dy,radius)


@wp.func
def face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)
    return float(gx)+0.5


@wp.func
def face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)


@wp.kernel
def pic_g2p_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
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
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        gy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            gx=(base_x+ox)%grid_len
            center_x=face_center_x(gx,component)/float(grid_len)
            center_y=face_center_y(gy,component)/float(grid_len)
            dx=periodic_delta(center_x,point[0])*float(grid_len)
            dy=periodic_delta(center_y,point[1])*float(grid_len)
            weight=kernel_weight(dx,dy,radius)
            if weight>0.0:
                numerator+=weight*face_values[grid_id(gx,gy,grid_len)]
                denominator+=weight
    if denominator>1.0e-12:
        particle_velocity[particle,component]=numerator/denominator
    else:
        particle_velocity[particle,component]=0.0


@wp.kernel
def pic_p2g_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    face_values:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
):
    face=wp.tid()
    gx=face%grid_len
    gy=face//grid_len
    center_x=face_center_x(gx,component)/float(grid_len)
    center_y=face_center_y(gy,component)/float(grid_len)
    numerator=float(0.0)
    denominator=float(0.0)
    for particle in range(particle_count):
        point=particle_pos[particle]
        dx=periodic_delta(center_x,point[0])*float(grid_len)
        dy=periodic_delta(center_y,point[1])*float(grid_len)
        weight=kernel_weight(dx,dy,radius)*particle_mass[particle]
        if weight>0.0:
            numerator+=weight*particle_velocity[particle,component]
            denominator+=weight
    if denominator>1.0e-12:
        face_values[face]=numerator/denominator
    else:
        face_values[face]=0.0


@wp.kernel
def grid_output_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_output[grid,0]=face_u[grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[grid_id(x,y+1,grid_len)]
    grid_output[grid,2]=density[grid]


def device_from_sample(sample,device=None):
    if device is not None:
        return wp.get_device(device)
    return wp.get_device(train.DEVICE)


def to_warp_inputs(sample,device=None):
    use_device=device_from_sample(sample,device)
    return {
        "device":use_device,
        "grid_len":int(sample["grid_len"]),
        "grid_count":int(sample["grid_count"]),
        "particle_count":int(sample["particle_count"]),
        "particle_pos":wp.array(sample["points"],dtype=wp.vec2,device=use_device),
        "particle_mass":wp.array(sample["masses"],dtype=float,device=use_device),
        "face_u":wp.array(np.asarray(sample["face_u"],dtype=np.float32).reshape(-1),dtype=float,device=use_device),
        "face_v":wp.array(np.asarray(sample["face_v"],dtype=np.float32).reshape(-1),dtype=float,device=use_device),
        "density":wp.array(np.asarray(sample["density"],dtype=np.float32).reshape(-1),dtype=float,device=use_device),
    }


def make_grid_output(face_u,face_v,density,grid_len,device):
    grid_count=int(grid_len)*int(grid_len)
    grid_output=wp.empty((grid_count,3),dtype=float,device=device)
    wp.launch(
        grid_output_kernel,
        dim=grid_count,
        inputs=[face_u,face_v,density,grid_output,int(grid_len)],
        device=device,
    )
    return grid_output


def g2p_warp(inputs):
    particle_velocity=wp.empty(
        (inputs["particle_count"],2),
        dtype=float,
        device=inputs["device"],
    )
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            pic_g2p_component_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,
                inputs["particle_count"],inputs["grid_len"],int(component),
                float(KERNEL_RADIUS)
            ],
            device=inputs["device"],
        )
    return particle_velocity


def p2g_faces_warp(inputs,particle_velocity):
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            pic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_mass"],particle_velocity,
                face_values,inputs["particle_count"],inputs["grid_len"],
                int(component),float(KERNEL_RADIUS)
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["density"],inputs["grid_len"],inputs["device"]
    )
    return face_u,face_v,grid_output


def p2g_warp(inputs,particle_velocity):
    _,_,grid_output=p2g_faces_warp(inputs,particle_velocity)
    return grid_output


def roundtrip_warp(sample,device=None):
    inputs=to_warp_inputs(sample,device)
    particle_velocity=g2p_warp(inputs)
    grid_output=p2g_warp(inputs,particle_velocity)
    return particle_velocity,grid_output


def roundtrip(sample,device=None):
    particle_velocity,grid_output=roundtrip_warp(sample,device)
    return particle_velocity.numpy(),grid_output.numpy()
