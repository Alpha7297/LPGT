import json
import math
import os
import sys
import time
from contextlib import contextmanager

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
WARP_CACHE_DIR=os.path.join(ROOT,"outputs","warp_cache")
os.environ.setdefault("WARP_CACHE_PATH",WARP_CACHE_DIR)

import warp as wp
from warp.optim.linear import CG,LinearOperator


if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
try:
    wp.config.kernel_cache_dir=WARP_CACHE_DIR
except AttributeError:
    pass

from random_points.generate import SET_COUNT,load_point_sets
from model.kernel import AttentionTransferModel,GpuNeighborTables,build_particle_cell_table


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","model")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
LOSS_WEIGHT_REPORT_PATH=os.path.join(OUTPUT_DIR,"loss_weights.json")
GROUND_TRUTH_DIR=os.path.join(ROOT,"outputs","ground_truth")
GROUND_TRUTH_MANIFEST_PATH=os.path.join(GROUND_TRUTH_DIR,"manifest.json")
TRAIN_RESOLUTIONS=(40,48,56,64,72)
SEED=20260707
MAX_EPOCHS=10000
CHECKPOINT_INTERVAL=500
LOG_INTERVAL=10
LR_INITIAL=3.0e-4
LR_AFTER_SWITCH=5.0e-5
LR_SWITCH_EPOCH=5000
WEIGHT_DECAY=1.0e-5
ADAM_BETA1=0.9
ADAM_BETA2=0.999
ADAM_EPS=1.0e-8
GRADIENT_CLIP=1.0
LOSS_WEIGHTS=(1.0,1.0,1.0)
ROLLOUT_STEPS=5
WARMUP_EPOCHS=1000
WARMUP_ROLLOUT_STEPS=2
MINIBATCH_SIZE=1
TEACHER_SCALE=5
DT=0.01
RHO0=1.0
RHO_NOISE_STD=RHO0/10.0
MAX_CELL_PARTICLES=64
PRESSURE_CG_TOL=1.0e-6
PRESSURE_CG_ATOL=1.0e-8
PRESSURE_CG_MAXITER=1000
MASS_MEAN=1.5
MASS_STD=1.0/6.0
MASS_MIN=1.0
MASS_MAX=2.0
UNIFORM_VELOCITY_AMPLITUDE=0.25
FOURIER_MODE_COUNT_LOW=4
FOURIER_MODE_COUNT_HIGH=4
FOURIER_NORMALIZATION_GRID=128
ATTENTION_RADIUS_H=2.5
P2G_MAX_CONTEXT=192
G2P_MAX_CONTEXT=64
PARTICLE_FEATURE_DIM=5
GRID_FEATURE_DIM=5
LATENT_DIM=16
HIDDEN_DIM=32
HEAD_COUNT=2
KEY_DIM=8
VALUE_DIM=8
PARTICLE_OUTPUT_DIM=2
GRID_OUTPUT_DIM=3
DENSITY_KERNELS=(
    ("biweight",2.5),
    ("tent",2.5),
    ("quadratic_bspline",2.5),
    ("epanechnikov",2.0),
    ("tent",2.0),
)
KERNEL_KIND_BY_NAME={
    "tent":0,
    "epanechnikov":1,
    "biweight":2,
    "quadratic_bspline":3,
}


@contextmanager
def disabled_tape():
    runtime=wp._src.context.runtime
    active_tape=runtime.tape
    runtime.tape=None
    try:
        yield
    finally:
        runtime.tape=active_tape


@wp.kernel
def particle_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array(dtype=wp.vec2),
    mass:wp.array(dtype=float),
    loss_terms:wp.array(dtype=float),
):
    particle=wp.tid()
    dx=pred[particle,0]-target[particle][0]
    dy=pred[particle,1]-target[particle][1]
    wp.atomic_add(loss_terms,0,mass[particle]*(dx*dx+dy*dy))


@wp.kernel
def particle_matrix_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    mass:wp.array(dtype=float),
    loss_terms:wp.array(dtype=float),
):
    particle=wp.tid()
    dx=pred[particle,0]-target[particle,0]
    dy=pred[particle,1]-target[particle,1]
    wp.atomic_add(loss_terms,0,mass[particle]*(dx*dx+dy*dy))


@wp.kernel
def grid_velocity_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    loss_terms:wp.array(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    scale=1.0/float(grid_count)
    du=pred[grid,0]-target[grid,0]
    dv=pred[grid,1]-target[grid,1]
    wp.atomic_add(loss_terms,1,scale*(du*du+dv*dv))


@wp.kernel
def grid_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    loss_terms:wp.array(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    scale=1.0/float(grid_count)
    du=pred[grid,0]-target[grid,0]
    dv=pred[grid,1]-target[grid,1]
    drho=pred[grid,2]-target[grid,2]
    wp.atomic_add(loss_terms,1,scale*(du*du+dv*dv))
    wp.atomic_add(loss_terms,2,scale*(drho*drho))


@wp.func
def train_periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def train_wrap(value:float):
    return value-wp.floor(value)


@wp.func
def train_grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def train_face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)
    return float(gx)+0.5


@wp.func
def train_face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)


@wp.func
def train_kernel_1d(value:float,radius:float,kernel_kind:int):
    absolute=wp.abs(value)
    if absolute>=radius:
        return 0.0
    normalized=value/radius
    if kernel_kind==0:
        return (1.0-absolute/radius)/radius
    if kernel_kind==1:
        return 0.75*(1.0-normalized*normalized)/radius
    if kernel_kind==2:
        base=1.0-normalized*normalized
        return (15.0/16.0)*base*base/radius
    scaled=1.5*value/radius
    scaled_abs=wp.abs(scaled)
    base=float(0.0)
    if scaled_abs<0.5:
        base=0.75-scaled*scaled
    elif scaled_abs<1.5:
        base=0.5*(1.5-scaled_abs)*(1.5-scaled_abs)
    return 1.5*base/radius


@wp.func
def train_kernel_weight(dx:float,dy:float,radius:float,kernel_kind:int):
    return train_kernel_1d(dx,radius,kernel_kind)*train_kernel_1d(dy,radius,kernel_kind)


@wp.kernel
def face_vector_to_matrix_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    face_u_matrix:wp.array2d(dtype=float),
    face_v_matrix:wp.array2d(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        face_u_matrix[grid,0]=face_u[grid]
        face_v_matrix[grid,0]=face_v[grid]


@wp.kernel
def grid_output_to_faces_kernel(
    grid_output:wp.array2d(dtype=float),
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    face_u_matrix:wp.array2d(dtype=float),
    face_v_matrix:wp.array2d(dtype=float),
    density:wp.array(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    u_face=train_grid_id(x+1,y,grid_len)
    v_face=train_grid_id(x,y+1,grid_len)
    face_u[u_face]=grid_output[grid,0]
    face_v[v_face]=grid_output[grid,1]
    face_u_matrix[u_face,0]=grid_output[grid,0]
    face_v_matrix[v_face,0]=grid_output[grid,1]
    density[grid]=grid_output[grid,2]


@wp.kernel
def grid_output_to_face_vectors_kernel(
    grid_output:wp.array2d(dtype=float),
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    face_u[train_grid_id(x+1,y,grid_len)]=grid_output[grid,0]
    face_v[train_grid_id(x,y+1,grid_len)]=grid_output[grid,1]
    density[grid]=grid_output[grid,2]


@wp.kernel
def faces_to_grid_output_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_output[grid,0]=face_u[train_grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[train_grid_id(x,y+1,grid_len)]
    grid_output[grid,2]=density[grid]


@wp.kernel
def faces_to_grid_output_batch_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
    grid_count_per_sample:int,
):
    grid=wp.tid()
    local_grid=grid%grid_count_per_sample
    sample_base=grid-local_grid
    x=local_grid%grid_len
    y=local_grid//grid_len
    grid_output[grid,0]=face_u[sample_base+train_grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[sample_base+train_grid_id(x,y+1,grid_len)]
    grid_output[grid,2]=density[grid]


@wp.kernel
def scatter_density_weight_sum_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    weight_sum:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    radius:float,
    kernel_kind:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        scaled_x=point[0]*float(grid_len)-0.5
        scaled_y=point[1]*float(grid_len)-0.5
        base_x=int(wp.floor(scaled_x))
        base_y=int(wp.floor(scaled_y))
        frac_x=scaled_x-float(base_x)
        frac_y=scaled_y-float(base_y)
        search=int(wp.ceil(radius))+1
        total=float(0.0)
        for oy in range(-search,search+1):
            wy=train_kernel_1d(frac_y-float(oy),radius,kernel_kind)
            for ox in range(-search,search+1):
                wx=train_kernel_1d(frac_x-float(ox),radius,kernel_kind)
                total+=wx*wy
        weight_sum[particle]=total


@wp.kernel
def scatter_density_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    weight_sum:wp.array(dtype=float),
    grid_mass:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    radius:float,
    kernel_kind:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        scaled_x=point[0]*float(grid_len)-0.5
        scaled_y=point[1]*float(grid_len)-0.5
        base_x=int(wp.floor(scaled_x))
        base_y=int(wp.floor(scaled_y))
        frac_x=scaled_x-float(base_x)
        frac_y=scaled_y-float(base_y)
        search=int(wp.ceil(radius))+1
        inverse_weight=1.0/wp.max(weight_sum[particle],1.0e-20)
        for oy in range(-search,search+1):
            wy=train_kernel_1d(frac_y-float(oy),radius,kernel_kind)
            gy=base_y+oy
            for ox in range(-search,search+1):
                wx=train_kernel_1d(frac_x-float(ox),radius,kernel_kind)
                weight=wx*wy
                if weight>0.0:
                    gx=base_x+ox
                    grid=train_grid_id(gx,gy,grid_len)
                    wp.atomic_add(
                        grid_mass,grid,
                        particle_mass[particle]*weight*inverse_weight
                    )


@wp.kernel
def normalize_density_kernel(
    grid_mass:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        density[grid]=grid_mass[grid]*float(grid_count)


@wp.kernel
def kernel_g2p_component_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
):
    particle=wp.tid()
    if particle<particle_count:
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
                center_x=train_face_center_x(gx,component)/float(grid_len)
                center_y=train_face_center_y(gy,component)/float(grid_len)
                dx=train_periodic_delta(center_x,point[0])*float(grid_len)
                dy=train_periodic_delta(center_y,point[1])*float(grid_len)
                weight=train_kernel_weight(dx,dy,radius,kernel_kind)
                if weight>0.0:
                    numerator+=weight*face_values[train_grid_id(gx,gy,grid_len)]
                    denominator+=weight
        if denominator>1.0e-12:
            particle_velocity[particle,component]=numerator/denominator
        else:
            particle_velocity[particle,component]=0.0


@wp.kernel
def kernel_g2p_component_batch_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    particle_count_per_sample:int,
    grid_count_per_sample:int,
):
    particle=wp.tid()
    if particle<particle_count:
        sample=particle//particle_count_per_sample
        grid_base=sample*grid_count_per_sample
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
                center_x=train_face_center_x(gx,component)/float(grid_len)
                center_y=train_face_center_y(gy,component)/float(grid_len)
                dx=train_periodic_delta(center_x,point[0])*float(grid_len)
                dy=train_periodic_delta(center_y,point[1])*float(grid_len)
                weight=train_kernel_weight(dx,dy,radius,kernel_kind)
                if weight>0.0:
                    numerator+=weight*face_values[
                        grid_base+train_grid_id(gx,gy,grid_len)
                    ]
                    denominator+=weight
        if denominator>1.0e-12:
            particle_velocity[particle,component]=numerator/denominator
        else:
            particle_velocity[particle,component]=0.0


@wp.kernel
def apic_g2p_component_train_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    fit_lambda:float,
):
    particle=wp.tid()
    if particle<particle_count:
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
                center_x=train_face_center_x(gx,component)/float(grid_len)
                center_y=train_face_center_y(gy,component)/float(grid_len)
                dx=train_periodic_delta(center_x,point[0])
                dy=train_periodic_delta(center_y,point[1])
                weight=train_kernel_weight(
                    dx*float(grid_len),dy*float(grid_len),
                    radius,kernel_kind
                )
                if weight>0.0:
                    value=face_values[train_grid_id(gx,gy,grid_len)]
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
def apic_g2p_component_train_batch_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    face_values:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    fit_lambda:float,
    particle_count_per_sample:int,
    grid_count_per_sample:int,
):
    particle=wp.tid()
    if particle<particle_count:
        sample=particle//particle_count_per_sample
        grid_base=sample*grid_count_per_sample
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
                center_x=train_face_center_x(gx,component)/float(grid_len)
                center_y=train_face_center_y(gy,component)/float(grid_len)
                dx=train_periodic_delta(center_x,point[0])
                dy=train_periodic_delta(center_y,point[1])
                weight=train_kernel_weight(
                    dx*float(grid_len),dy*float(grid_len),
                    radius,kernel_kind
                )
                if weight>0.0:
                    value=face_values[grid_base+train_grid_id(gx,gy,grid_len)]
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
def apic_p2g_component_train_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    face_values:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
):
    face=wp.tid()
    gx=face%grid_len
    gy=face//grid_len
    center_x=train_face_center_x(gx,component)/float(grid_len)
    center_y=train_face_center_y(gy,component)/float(grid_len)
    numerator=float(0.0)
    denominator=float(0.0)
    for particle in range(particle_count):
        point=particle_pos[particle]
        dx=train_periodic_delta(center_x,point[0])
        dy=train_periodic_delta(center_y,point[1])
        weight=(
            train_kernel_weight(
                dx*float(grid_len),dy*float(grid_len),
                radius,kernel_kind
            )*
            particle_mass[particle]
        )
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


@wp.kernel
def build_particle_cell_table_batch_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    cell_overflow:wp.array(dtype=int),
    particle_count:int,
    grid_len:int,
    max_cell_particles:int,
    particle_count_per_sample:int,
    grid_count_per_sample:int,
):
    particle=wp.tid()
    if particle<particle_count:
        sample=particle//particle_count_per_sample
        point=particle_pos[particle]
        x=int(wp.floor(point[0]*float(grid_len)))%grid_len
        y=int(wp.floor(point[1]*float(grid_len)))%grid_len
        cell=sample*grid_count_per_sample+train_grid_id(x,y,grid_len)
        slot=wp.atomic_add(cell_counts,cell,1)
        if slot<max_cell_particles:
            cell_particles[cell,slot]=particle
        else:
            wp.atomic_add(cell_overflow,0,1)


@wp.kernel
def apic_p2g_component_cell_train_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    face_values:wp.array(dtype=float),
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    max_cell_particles:int,
):
    face=wp.tid()
    gx=face%grid_len
    gy=face//grid_len
    center_x=train_face_center_x(gx,component)/float(grid_len)
    center_y=train_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))+1
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=train_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=train_periodic_delta(center_x,point[0])
                    dy=train_periodic_delta(center_y,point[1])
                    weight=(
                        train_kernel_weight(
                            dx*float(grid_len),dy*float(grid_len),
                            radius,kernel_kind
                        )*
                        particle_mass[particle]
                    )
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


@wp.kernel
def apic_p2g_component_cell_train_batch_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    face_values:wp.array(dtype=float),
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    max_cell_particles:int,
    grid_count_per_sample:int,
):
    face=wp.tid()
    local_face=face%grid_count_per_sample
    grid_base=face-local_face
    gx=local_face%grid_len
    gy=local_face//grid_len
    center_x=train_face_center_x(gx,component)/float(grid_len)
    center_y=train_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))+1
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=grid_base+train_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=train_periodic_delta(center_x,point[0])
                    dy=train_periodic_delta(center_y,point[1])
                    weight=(
                        train_kernel_weight(
                            dx*float(grid_len),dy*float(grid_len),
                            radius,kernel_kind
                        )*
                        particle_mass[particle]
                    )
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


@wp.kernel
def kernel_p2g_component_cell_train_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    face_values:wp.array(dtype=float),
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    max_cell_particles:int,
):
    face=wp.tid()
    gx=face%grid_len
    gy=face//grid_len
    center_x=train_face_center_x(gx,component)/float(grid_len)
    center_y=train_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))+1
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=train_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=train_periodic_delta(center_x,point[0])
                    dy=train_periodic_delta(center_y,point[1])
                    weight=(
                        train_kernel_weight(
                            dx*float(grid_len),dy*float(grid_len),
                            radius,kernel_kind
                        )*
                        particle_mass[particle]
                    )
                    if weight>0.0:
                        numerator+=weight*particle_velocity[particle,component]
                        denominator+=weight
    if denominator>1.0e-12:
        face_values[face]=numerator/denominator
    else:
        face_values[face]=0.0


@wp.kernel
def kernel_p2g_component_cell_train_batch_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    particle_velocity:wp.array2d(dtype=float),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    face_values:wp.array(dtype=float),
    grid_len:int,
    component:int,
    radius:float,
    kernel_kind:int,
    max_cell_particles:int,
    grid_count_per_sample:int,
):
    face=wp.tid()
    local_face=face%grid_count_per_sample
    grid_base=face-local_face
    gx=local_face%grid_len
    gy=local_face//grid_len
    center_x=train_face_center_x(gx,component)/float(grid_len)
    center_y=train_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))+1
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=grid_base+train_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=train_periodic_delta(center_x,point[0])
                    dy=train_periodic_delta(center_y,point[1])
                    weight=(
                        train_kernel_weight(
                            dx*float(grid_len),dy*float(grid_len),
                            radius,kernel_kind
                        )*
                        particle_mass[particle]
                    )
                    if weight>0.0:
                        numerator+=weight*particle_velocity[particle,component]
                        denominator+=weight
    if denominator>1.0e-12:
        face_values[face]=numerator/denominator
    else:
        face_values[face]=0.0


@wp.kernel
def advect_particles_train_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array2d(dtype=float),
    next_particle_pos:wp.array(dtype=wp.vec2),
    dt:float,
    particle_count:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        next_particle_pos[particle]=wp.vec2(
            train_wrap(point[0]+dt*particle_velocity[particle,0]),
            train_wrap(point[1]+dt*particle_velocity[particle,1]),
        )


@wp.kernel
def restrict_teacher_faces_kernel(
    teacher_face_u:wp.array(dtype=float),
    teacher_face_v:wp.array(dtype=float),
    teacher_density:wp.array(dtype=float),
    target_grid:wp.array2d(dtype=float),
    student_grid_len:int,
    teacher_grid_len:int,
    scale:int,
):
    grid=wp.tid()
    x=grid%student_grid_len
    y=grid//student_grid_len
    total_u=float(0.0)
    total_v=float(0.0)
    total_rho=float(0.0)
    for oy in range(scale):
        for ox in range(scale):
            tx=x*scale+ox
            ty=y*scale+oy
            total_rho+=teacher_density[train_grid_id(tx,ty,teacher_grid_len)]
            total_u+=teacher_face_u[
                train_grid_id(x*scale+scale,y*scale+oy,teacher_grid_len)
            ]
            total_v+=teacher_face_v[
                train_grid_id(x*scale+ox,y*scale+scale,teacher_grid_len)
            ]
    inverse=1.0/float(scale*scale)
    target_grid[grid,0]=total_u*inverse
    target_grid[grid,1]=total_v*inverse
    target_grid[grid,2]=total_rho*inverse


@wp.kernel
def clear_scalar_train_kernel(value:wp.array(dtype=float)):
    value[0]=0.0


@wp.kernel
def sum_array_mean_kernel(
    values:wp.array(dtype=float),
    mean:wp.array(dtype=float),
    count:int,
):
    index=wp.tid()
    if index<count:
        wp.atomic_add(mean,0,values[index]/float(count))


@wp.kernel
def pressure_rhs_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    rhs:wp.array(dtype=float),
    rhs_mean:wp.array(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    h=1.0/float(grid_len)
    divergence=(
        face_u[train_grid_id(x+1,y,grid_len)]-
        face_u[train_grid_id(x,y,grid_len)]+
        face_v[train_grid_id(x,y+1,grid_len)]-
        face_v[train_grid_id(x,y,grid_len)]
    )/h
    value=-rho0*divergence/dt
    rhs[grid]=value
    wp.atomic_add(rhs_mean,0,value/float(grid_len*grid_len))


@wp.kernel
def center_rhs_kernel(
    rhs:wp.array(dtype=float),
    rhs_mean:wp.array(dtype=float),
    anchor:int,
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        if grid==anchor:
            rhs[grid]=0.0
        else:
            rhs[grid]-=rhs_mean[0]


@wp.kernel
def pressure_matvec_train_kernel(
    x_in:wp.array(dtype=float),
    y_in:wp.array(dtype=float),
    z_out:wp.array(dtype=float),
    alpha:float,
    beta:float,
    grid_len:int,
    anchor:int,
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        if grid==anchor:
            value=x_in[grid]
        else:
            x=grid%grid_len
            y=grid//grid_len
            h=1.0/float(grid_len)
            inv_h2=1.0/(h*h)
            value=4.0*x_in[grid]
            left=train_grid_id(x-1,y,grid_len)
            right=train_grid_id(x+1,y,grid_len)
            down=train_grid_id(x,y-1,grid_len)
            up=train_grid_id(x,y+1,grid_len)
            if left!=anchor:
                value-=x_in[left]
            if right!=anchor:
                value-=x_in[right]
            if down!=anchor:
                value-=x_in[down]
            if up!=anchor:
                value-=x_in[up]
            value=value*inv_h2
        z_out[grid]=alpha*value+beta*y_in[grid]


@wp.kernel
def project_faces_train_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    pressure:wp.array(dtype=float),
    projected_face_u:wp.array(dtype=float),
    projected_face_v:wp.array(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    face=wp.tid()
    x=face%grid_len
    y=face//grid_len
    h=1.0/float(grid_len)
    left=train_grid_id(x-1,y,grid_len)
    right=train_grid_id(x,y,grid_len)
    down=train_grid_id(x,y-1,grid_len)
    up=train_grid_id(x,y,grid_len)
    projected_face_u[face]=face_u[face]-dt*(pressure[right]-pressure[left])/(rho0*h)
    projected_face_v[face]=face_v[face]-dt*(pressure[up]-pressure[down])/(rho0*h)


@wp.kernel
def projection_output_and_grad_kernel(
    projected_face_u:wp.array(dtype=float),
    projected_face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    target:wp.array2d(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_output_grad:wp.array2d(dtype=float),
    loss_terms:wp.array(dtype=float),
    grid_len:int,
    weight_grid_velocity:float,
    weight_grid_density:float,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    scale=1.0/float(grid_len*grid_len)
    u_value=projected_face_u[train_grid_id(x+1,y,grid_len)]
    v_value=projected_face_v[train_grid_id(x,y+1,grid_len)]
    rho_value=density[grid]
    grid_output[grid,0]=u_value
    grid_output[grid,1]=v_value
    grid_output[grid,2]=rho_value
    du=u_value-target[grid,0]
    dv=v_value-target[grid,1]
    drho=rho_value-target[grid,2]
    wp.atomic_add(loss_terms,1,scale*(du*du+dv*dv))
    wp.atomic_add(loss_terms,2,scale*(drho*drho))
    grid_output_grad[grid,0]=2.0*weight_grid_velocity*scale*du
    grid_output_grad[grid,1]=2.0*weight_grid_velocity*scale*dv
    grid_output_grad[grid,2]=2.0*weight_grid_density*scale*drho


@wp.kernel
def particle_rollout_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    mass:wp.array(dtype=float),
    pred_grad:wp.array2d(dtype=float),
    loss_terms:wp.array(dtype=float),
    particle_count:int,
    weight_particle:float,
):
    particle=wp.tid()
    if particle<particle_count:
        dx=pred[particle,0]-target[particle,0]
        dy=pred[particle,1]-target[particle,1]
        weight=mass[particle]
        wp.atomic_add(loss_terms,0,weight*(dx*dx+dy*dy))
        pred_grad[particle,0]=2.0*weight_particle*weight*dx
        pred_grad[particle,1]=2.0*weight_particle*weight*dy


@wp.kernel
def output_grad_to_face_grads_kernel(
    grid_output_grad:wp.array2d(dtype=float),
    projected_face_u_grad:wp.array(dtype=float),
    projected_face_v_grad:wp.array(dtype=float),
    density_grad:wp.array(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    projected_face_u_grad[train_grid_id(x+1,y,grid_len)]=grid_output_grad[grid,0]
    projected_face_v_grad[train_grid_id(x,y+1,grid_len)]=grid_output_grad[grid,1]
    density_grad[grid]=grid_output_grad[grid,2]


@wp.kernel
def pressure_adjoint_rhs_kernel(
    projected_face_u_grad:wp.array(dtype=float),
    projected_face_v_grad:wp.array(dtype=float),
    pressure_grad_rhs:wp.array(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    h=1.0/float(grid_len)
    value=(
        projected_face_u_grad[train_grid_id(x+1,y,grid_len)]-
        projected_face_u_grad[train_grid_id(x,y,grid_len)]+
        projected_face_v_grad[train_grid_id(x,y+1,grid_len)]-
        projected_face_v_grad[train_grid_id(x,y,grid_len)]
    )*dt/(rho0*h)
    pressure_grad_rhs[grid]=value


@wp.kernel
def accumulate_projection_input_grads_kernel(
    projected_face_u_grad:wp.array(dtype=float),
    projected_face_v_grad:wp.array(dtype=float),
    density_grad:wp.array(dtype=float),
    adjoint_pressure:wp.array(dtype=float),
    face_u_grad:wp.array(dtype=float),
    face_v_grad:wp.array(dtype=float),
    grid_output_grad:wp.array2d(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    face=wp.tid()
    x=face%grid_len
    y=face//grid_len
    h=1.0/float(grid_len)
    left=train_grid_id(x-1,y,grid_len)
    right=train_grid_id(x,y,grid_len)
    down=train_grid_id(x,y-1,grid_len)
    up=train_grid_id(x,y,grid_len)
    face_u_grad[face]=(
        projected_face_u_grad[face]+
        rho0*(adjoint_pressure[right]-adjoint_pressure[left])/(dt*h)
    )
    face_v_grad[face]=(
        projected_face_v_grad[face]+
        rho0*(adjoint_pressure[up]-adjoint_pressure[down])/(dt*h)
    )
    grid=face
    gx=grid%grid_len
    gy=grid//grid_len
    grid_output_grad[grid,0]=face_u_grad[train_grid_id(gx+1,gy,grid_len)]
    grid_output_grad[grid,1]=face_v_grad[train_grid_id(gx,gy+1,grid_len)]
    grid_output_grad[grid,2]=density_grad[grid]


@wp.kernel
def total_rollout_loss_kernel(
    loss_terms:wp.array(dtype=float),
    total_loss:wp.array(dtype=float),
    weight_particle:float,
    weight_grid_velocity:float,
    weight_grid_density:float,
):
    total_loss[0]=(
        weight_particle*loss_terms[0]+
        weight_grid_velocity*loss_terms[1]+
        weight_grid_density*loss_terms[2]
    )


@wp.kernel
def total_loss_kernel(
    loss_terms:wp.array(dtype=float),
    total_loss:wp.array(dtype=float),
    weight_particle:float,
    weight_grid_velocity:float,
    weight_grid_density:float,
):
    total_loss[0]=(
        weight_particle*loss_terms[0]+
        weight_grid_velocity*loss_terms[1]+
        weight_grid_density*loss_terms[2]
    )


@wp.kernel
def adamw_step_1d(
    param:wp.array(dtype=float),
    grad:wp.array(dtype=float),
    first_moment:wp.array(dtype=float),
    second_moment:wp.array(dtype=float),
    lr:float,
    beta1:float,
    beta2:float,
    weight_decay:float,
    eps:float,
    gradient_clip:float,
    bias_correction1:float,
    bias_correction2:float,
):
    i=wp.tid()
    g=grad[i]
    if gradient_clip>0.0:
        g=wp.min(wp.max(g,-gradient_clip),gradient_clip)
    m=beta1*first_moment[i]+(1.0-beta1)*g
    v=beta2*second_moment[i]+(1.0-beta2)*g*g
    first_moment[i]=m
    second_moment[i]=v
    m_hat=m/bias_correction1
    v_hat=v/bias_correction2
    update=m_hat/(wp.sqrt(v_hat)+eps)+weight_decay*param[i]
    param[i]=param[i]-lr*update


@wp.kernel
def adamw_step_2d(
    param:wp.array2d(dtype=float),
    grad:wp.array2d(dtype=float),
    first_moment:wp.array2d(dtype=float),
    second_moment:wp.array2d(dtype=float),
    lr:float,
    beta1:float,
    beta2:float,
    weight_decay:float,
    eps:float,
    gradient_clip:float,
    bias_correction1:float,
    bias_correction2:float,
    width:int,
):
    tid=wp.tid()
    row=tid//width
    col=tid-row*width
    g=grad[row,col]
    if gradient_clip>0.0:
        g=wp.min(wp.max(g,-gradient_clip),gradient_clip)
    m=beta1*first_moment[row,col]+(1.0-beta1)*g
    v=beta2*second_moment[row,col]+(1.0-beta2)*g*g
    first_moment[row,col]=m
    second_moment[row,col]=v
    m_hat=m/bias_correction1
    v_hat=v/bias_correction2
    update=m_hat/(wp.sqrt(v_hat)+eps)+weight_decay*param[row,col]
    param[row,col]=param[row,col]-lr*update


def kernel_tent(value,radius):
    absolute=np.abs(value)
    normalized=absolute/radius
    return np.where(absolute<radius,(1.0-normalized)/radius,0.0)


def kernel_epanechnikov(value,radius):
    absolute=np.abs(value)
    normalized=value/radius
    return np.where(absolute<radius,0.75*(1.0-normalized*normalized)/radius,0.0)


def kernel_biweight(value,radius):
    absolute=np.abs(value)
    normalized=value/radius
    base=1.0-normalized*normalized
    return np.where(absolute<radius,(15.0/16.0)*base*base/radius,0.0)


def standard_quadratic_bspline(value):
    absolute=np.abs(value)
    inside=absolute<0.5
    shoulder=(absolute>=0.5)&(absolute<1.5)
    result=np.zeros_like(value,dtype=np.float64)
    result[inside]=0.75-value[inside]*value[inside]
    result[shoulder]=0.5*(1.5-absolute[shoulder])**2
    return result


def kernel_quadratic_bspline(value,radius):
    scaled=1.5*value/radius
    return 1.5*standard_quadratic_bspline(scaled)/radius


KERNELS={
    "tent":kernel_tent,
    "epanechnikov":kernel_epanechnikov,
    "biweight":kernel_biweight,
    "quadratic_bspline":kernel_quadratic_bspline,
}


def sample_truncated_normal(rng,count):
    values=np.empty(count,dtype=np.float64)
    filled=0
    while filled<count:
        draw=rng.normal(MASS_MEAN,MASS_STD,size=count-filled)
        draw=draw[(draw>=MASS_MIN)&(draw<=MASS_MAX)]
        take=min(draw.shape[0],count-filled)
        if take>0:
            values[filled:filled+take]=draw[:take]
            filled+=take
    return values


def sample_masses(rng,count):
    eta=sample_truncated_normal(rng,count)
    masses=eta/np.sum(eta)
    mass_feature=masses*float(count)
    return masses.astype(np.float32),mass_feature.astype(np.float32)


def scatter_density(points,masses,grid_len,kernel_name,radius):
    kernel=KERNELS[kernel_name]
    grid_mass=np.zeros(grid_len*grid_len,dtype=np.float64)
    scaled=points.astype(np.float64)*float(grid_len)-0.5
    base_x=np.floor(scaled[:,0]).astype(np.int64)
    base_y=np.floor(scaled[:,1]).astype(np.int64)
    frac_x=scaled[:,0]-base_x
    frac_y=scaled[:,1]-base_y
    max_offset=int(np.ceil(radius))+1
    offsets=range(-max_offset,max_offset+1)
    weight_sum=np.zeros(points.shape[0],dtype=np.float64)
    for offset_y in offsets:
        dy=frac_y-float(offset_y)
        wy=kernel(dy,radius)
        if not np.any(wy):
            continue
        for offset_x in offsets:
            dx=frac_x-float(offset_x)
            wx=kernel(dx,radius)
            weight=wx*wy
            valid=weight>0.0
            if not np.any(valid):
                continue
            weight_sum[valid]+=weight[valid]
    inverse_weight=np.zeros_like(weight_sum)
    valid_weight=weight_sum>0.0
    inverse_weight[valid_weight]=1.0/weight_sum[valid_weight]
    for offset_y in offsets:
        dy=frac_y-float(offset_y)
        wy=kernel(dy,radius)
        if not np.any(wy):
            continue
        gy=(base_y+offset_y)%grid_len
        for offset_x in offsets:
            dx=frac_x-float(offset_x)
            wx=kernel(dx,radius)
            weight=wx*wy
            valid=weight>0.0
            if not np.any(valid):
                continue
            gx=(base_x[valid]+offset_x)%grid_len
            grid_id=gy[valid]*grid_len+gx
            normalized_weight=weight[valid]*inverse_weight[valid]
            np.add.at(grid_mass,grid_id,masses[valid]*normalized_weight)
    return (grid_mass*float(grid_len*grid_len)).astype(np.float32)


def build_wave_mode_table():
    low=[]
    high=[]
    for ky in range(-16,17):
        for kx in range(-16,17):
            if kx==0 and ky==0:
                continue
            radius=math.sqrt(float(kx*kx+ky*ky))
            if radius>=1.0 and radius<=4.0:
                low.append((kx,ky,radius))
            elif radius>=5.0 and radius<=16.0:
                high.append((kx,ky,radius))
    return np.asarray(low,dtype=np.float64),np.asarray(high,dtype=np.float64)


LOW_MODES,HIGH_MODES=build_wave_mode_table()


def evaluate_velocity_raw(field,points):
    modes=field["modes"]
    amplitude=field["amplitude"]
    phase=field["phase"]
    uniform=field["uniform"]
    argument=2.0*np.pi*(points@modes[:,:2].T)+phase
    sinus=np.sin(argument)
    ux=np.sum((-2.0*np.pi*amplitude*modes[:,1])*sinus,axis=1)+uniform[0]
    uy=np.sum((2.0*np.pi*amplitude*modes[:,0])*sinus,axis=1)+uniform[1]
    return np.stack((ux,uy),axis=-1)


def evaluate_velocity(field,points):
    return (evaluate_velocity_raw(field,points)*field["scale"]).astype(np.float32)


def sample_velocity_field(rng):
    low_indices=rng.choice(LOW_MODES.shape[0],size=FOURIER_MODE_COUNT_LOW,replace=False)
    high_indices=rng.choice(HIGH_MODES.shape[0],size=FOURIER_MODE_COUNT_HIGH,replace=False)
    modes=np.concatenate((LOW_MODES[low_indices],HIGH_MODES[high_indices]),axis=0)
    xi=rng.uniform(0.5,1.0,size=modes.shape[0])
    amplitude=xi/(2.0*np.pi*modes[:,2])
    phase=rng.uniform(0.0,2.0*np.pi,size=modes.shape[0])
    uniform=rng.uniform(
        -UNIFORM_VELOCITY_AMPLITUDE,
        UNIFORM_VELOCITY_AMPLITUDE,
        size=2,
    )
    field={
        "modes":modes,
        "amplitude":amplitude,
        "phase":phase,
        "uniform":uniform,
        "scale":1.0,
    }
    coord=(np.arange(FOURIER_NORMALIZATION_GRID,dtype=np.float64)+0.5)/float(FOURIER_NORMALIZATION_GRID)
    xx,yy=np.meshgrid(coord,coord,indexing="xy")
    probe=np.stack((xx.reshape(-1),yy.reshape(-1)),axis=-1)
    velocity=evaluate_velocity_raw(field,probe)
    rms=math.sqrt(float(np.mean(np.sum(velocity*velocity,axis=1))))
    field["scale"]=1.0/max(rms,1.0e-12)
    return field


def sample_staggered_faces(field,grid_len):
    coord=np.arange(grid_len,dtype=np.float64)/float(grid_len)
    center=(np.arange(grid_len,dtype=np.float64)+0.5)/float(grid_len)
    ux_x,ux_y=np.meshgrid(coord,center,indexing="xy")
    vy_x,vy_y=np.meshgrid(center,coord,indexing="xy")
    ux_points=np.stack((ux_x.reshape(-1),ux_y.reshape(-1)),axis=-1)
    vy_points=np.stack((vy_x.reshape(-1),vy_y.reshape(-1)),axis=-1)
    face_u=evaluate_velocity(field,ux_points)[:,0]
    face_v=evaluate_velocity(field,vy_points)[:,1]
    return face_u.astype(np.float32),face_v.astype(np.float32)


def make_grid_target(face_u,face_v,density,grid_len):
    face_u_grid=face_u.reshape(grid_len,grid_len)
    face_v_grid=face_v.reshape(grid_len,grid_len)
    target=np.empty((grid_len*grid_len,3),dtype=np.float32)
    target[:,0]=np.roll(face_u_grid,-1,axis=1).reshape(-1)
    target[:,1]=np.roll(face_v_grid,-1,axis=0).reshape(-1)
    target[:,2]=density.reshape(-1)
    return target


def build_cell_lists(points,grid_len):
    cell_x=np.floor(points[:,0]*float(grid_len)).astype(np.int64)%grid_len
    cell_y=np.floor(points[:,1]*float(grid_len)).astype(np.int64)%grid_len
    lists=[[] for _ in range(grid_len*grid_len)]
    for particle in range(points.shape[0]):
        lists[int(cell_y[particle])*grid_len+int(cell_x[particle])].append(particle)
    return lists


def periodic_delta(value):
    return value-np.rint(value)


def build_p2g_neighbor_indices(points,grid_len,radius_h,max_context):
    cell_lists=build_cell_lists(points,grid_len)
    grid_count=grid_len*grid_len
    neighbors=np.full((grid_count,max_context),-1,dtype=np.int32)
    search=int(np.ceil(radius_h))+1
    radius2=radius_h*radius_h
    total=0
    maximum=0
    overflow=0
    for gy in range(grid_len):
        center_y=(float(gy)+0.5)/float(grid_len)
        for gx in range(grid_len):
            center_x=(float(gx)+0.5)/float(grid_len)
            grid=gy*grid_len+gx
            found=[]
            for oy in range(-search,search+1):
                cy=(gy+oy)%grid_len
                for ox in range(-search,search+1):
                    cx=(gx+ox)%grid_len
                    for particle in cell_lists[cy*grid_len+cx]:
                        dx=periodic_delta(float(points[particle,0])-center_x)*float(grid_len)
                        dy=periodic_delta(float(points[particle,1])-center_y)*float(grid_len)
                        if dx*dx+dy*dy<radius2:
                            found.append(particle)
            count=len(found)
            total+=count
            maximum=max(maximum,count)
            take=min(count,max_context)
            if take>0:
                neighbors[grid,:take]=np.asarray(found[:take],dtype=np.int32)
            if count>max_context:
                overflow+=count-max_context
    return neighbors,{
        "average":float(total)/float(grid_count),
        "maximum":int(maximum),
        "overflow":int(overflow),
    }


def build_g2p_neighbor_indices(points,grid_len,radius_h,max_context):
    particle_count=points.shape[0]
    neighbors=np.full((particle_count,max_context),-1,dtype=np.int32)
    search=int(np.ceil(radius_h))+1
    radius2=radius_h*radius_h
    total=0
    maximum=0
    overflow=0
    for particle in range(particle_count):
        base_x=int(np.floor(points[particle,0]*float(grid_len)))%grid_len
        base_y=int(np.floor(points[particle,1]*float(grid_len)))%grid_len
        found=[]
        for oy in range(-search,search+1):
            gy=(base_y+oy)%grid_len
            center_y=(float(gy)+0.5)/float(grid_len)
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=(float(gx)+0.5)/float(grid_len)
                dx=periodic_delta(center_x-float(points[particle,0]))*float(grid_len)
                dy=periodic_delta(center_y-float(points[particle,1]))*float(grid_len)
                if dx*dx+dy*dy<radius2:
                    found.append(gy*grid_len+gx)
        count=len(found)
        total+=count
        maximum=max(maximum,count)
        take=min(count,max_context)
        if take>0:
            neighbors[particle,:take]=np.asarray(found[:take],dtype=np.int32)
        if count>max_context:
            overflow+=count-max_context
    return neighbors,{
        "average":float(total)/float(particle_count),
        "maximum":int(maximum),
        "overflow":int(overflow),
    }


class DensityScatterGpu:
    def __init__(self,device,particle_count,grid_count,grid_len,radius,kernel_kind):
        self.device=wp.get_device(device)
        self.particle_count=int(particle_count)
        self.grid_count=int(grid_count)
        self.grid_len=int(grid_len)
        self.radius=float(radius)
        self.kernel_kind=int(kernel_kind)
        self.weight_sum=wp.empty(
            self.particle_count,dtype=float,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.grid_count,dtype=float,device=self.device
        )

    def compute(self,particle_pos,particle_mass,density):
        self.grid_mass.zero_()
        wp.launch(
            scatter_density_weight_sum_kernel,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.weight_sum,self.particle_count,self.grid_len,
                self.radius,self.kernel_kind,
            ],
            device=self.device,
        )
        wp.launch(
            scatter_density_kernel,
            dim=self.particle_count,
            inputs=[
                particle_pos,particle_mass,self.weight_sum,self.grid_mass,
                self.particle_count,self.grid_len,self.radius,self.kernel_kind,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_density_kernel,
            dim=self.grid_count,
            inputs=[self.grid_mass,density,self.grid_count],
            device=self.device,
        )


class PressureProjectionTrain:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=int(grid_len)
        self.grid_count=self.grid_len*self.grid_len
        self.anchor=self.grid_count-1
        self.pressure=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.rhs=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.adjoint=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.adjoint_rhs=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.adjoint_mean=wp.zeros(1,dtype=float,device=self.device)
        self.operator=self.create_operator()
        self.solver=CG(
            self.operator,
            self.rhs,
            self.pressure,
            tol=PRESSURE_CG_TOL,
            atol=PRESSURE_CG_ATOL,
            maxiter=PRESSURE_CG_MAXITER,
            check_every=10,
            use_cuda_graph=False,
        )
        self.adjoint_solver=CG(
            self.operator,
            self.adjoint_rhs,
            self.adjoint,
            tol=PRESSURE_CG_TOL,
            atol=PRESSURE_CG_ATOL,
            maxiter=PRESSURE_CG_MAXITER,
            check_every=10,
            use_cuda_graph=False,
        )

    def create_operator(self):
        grid_len=self.grid_len
        grid_count=self.grid_count
        anchor=self.anchor
        device=self.device

        def matvec(x,y,z,alpha,beta):
            wp.launch(
                pressure_matvec_train_kernel,
                dim=grid_count,
                inputs=[x,y,z,alpha,beta,grid_len,anchor,grid_count],
                device=device,
            )

        return LinearOperator(
            shape=(grid_count,grid_count),
            dtype=wp.float32,
            device=self.device,
            matvec=matvec,
        )

    def solve_pressure(self,face_u,face_v,density):
        wp.launch(
            clear_scalar_train_kernel,
            dim=1,
            inputs=[self.rhs_mean],
            device=self.device,
        )
        wp.launch(
            pressure_rhs_kernel,
            dim=self.grid_count,
            inputs=[
                face_u,face_v,density,self.rhs,self.rhs_mean,self.grid_len,
                float(RHO0),float(DT),
            ],
            device=self.device,
        )
        wp.launch(
            center_rhs_kernel,
            dim=self.grid_count,
            inputs=[self.rhs,self.rhs_mean,self.anchor,self.grid_count],
            device=self.device,
        )
        self.pressure.zero_()
        self.solver()
        return self.pressure

    def project(self,face_u,face_v,density):
        pressure=self.solve_pressure(face_u,face_v,density)
        projected_face_u=wp.empty(self.grid_count,dtype=float,device=self.device)
        projected_face_v=wp.empty(self.grid_count,dtype=float,device=self.device)
        wp.launch(
            project_faces_train_kernel,
            dim=self.grid_count,
            inputs=[
                face_u,face_v,pressure,projected_face_u,projected_face_v,
                self.grid_len,float(RHO0),float(DT),
            ],
            device=self.device,
        )
        return projected_face_u,projected_face_v,pressure

    def grid_output_adjoint(self,grid_output_grad):
        projected_face_u_grad=wp.zeros(
            self.grid_count,dtype=float,device=self.device
        )
        projected_face_v_grad=wp.zeros(
            self.grid_count,dtype=float,device=self.device
        )
        density_grad=wp.zeros(self.grid_count,dtype=float,device=self.device)
        wp.launch(
            output_grad_to_face_grads_kernel,
            dim=self.grid_count,
            inputs=[
                grid_output_grad,projected_face_u_grad,projected_face_v_grad,
                density_grad,self.grid_len,
            ],
            device=self.device,
        )
        wp.launch(
            pressure_adjoint_rhs_kernel,
            dim=self.grid_count,
            inputs=[
                projected_face_u_grad,projected_face_v_grad,self.adjoint_rhs,
                self.grid_len,float(RHO0),float(DT),
            ],
            device=self.device,
        )
        wp.launch(
            clear_scalar_train_kernel,
            dim=1,
            inputs=[self.adjoint_mean],
            device=self.device,
        )
        wp.launch(
            sum_array_mean_kernel,
            dim=self.grid_count,
            inputs=[self.adjoint_rhs,self.adjoint_mean,self.grid_count],
            device=self.device,
        )
        wp.launch(
            center_rhs_kernel,
            dim=self.grid_count,
            inputs=[self.adjoint_rhs,self.adjoint_mean,self.anchor,self.grid_count],
            device=self.device,
        )
        self.adjoint.zero_()
        self.adjoint_solver()
        input_grad=wp.empty(
            (self.grid_count,3),dtype=float,device=self.device
        )
        face_u_grad=wp.empty(self.grid_count,dtype=float,device=self.device)
        face_v_grad=wp.empty(self.grid_count,dtype=float,device=self.device)
        wp.launch(
            accumulate_projection_input_grads_kernel,
            dim=self.grid_count,
            inputs=[
                projected_face_u_grad,projected_face_v_grad,density_grad,
                self.adjoint,face_u_grad,face_v_grad,input_grad,self.grid_len,
                float(RHO0),float(DT),
            ],
            device=self.device,
        )
        return input_grad


class ParticleCellTable:
    def __init__(self,device,particle_count,grid_count,grid_len):
        self.device=wp.get_device(device)
        self.particle_count=int(particle_count)
        self.grid_count=int(grid_count)
        self.grid_len=int(grid_len)
        self.cell_counts=wp.zeros(self.grid_count,dtype=int,device=self.device)
        self.cell_particles=wp.empty(
            (self.grid_count,MAX_CELL_PARTICLES),dtype=int,device=self.device
        )
        self.cell_overflow=wp.zeros(1,dtype=int,device=self.device)

    def rebuild(self,particle_pos):
        self.cell_counts.zero_()
        self.cell_overflow.zero_()
        wp.launch(
            build_particle_cell_table,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.cell_counts,self.cell_particles,
                self.cell_overflow,self.particle_count,self.grid_len,
                MAX_CELL_PARTICLES,
            ],
            device=self.device,
        )


class ParticleCellTableBatch:
    def __init__(
        self,
        device,
        particle_count,
        grid_count,
        grid_len,
        particle_count_per_sample,
        grid_count_per_sample,
    ):
        self.device=wp.get_device(device)
        self.particle_count=int(particle_count)
        self.grid_count=int(grid_count)
        self.grid_len=int(grid_len)
        self.particle_count_per_sample=int(particle_count_per_sample)
        self.grid_count_per_sample=int(grid_count_per_sample)
        self.cell_counts=wp.zeros(self.grid_count,dtype=int,device=self.device)
        self.cell_particles=wp.empty(
            (self.grid_count,MAX_CELL_PARTICLES),dtype=int,device=self.device
        )
        self.cell_overflow=wp.zeros(1,dtype=int,device=self.device)

    def rebuild(self,particle_pos):
        self.cell_counts.zero_()
        self.cell_overflow.zero_()
        wp.launch(
            build_particle_cell_table_batch_kernel,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.cell_counts,self.cell_particles,
                self.cell_overflow,self.particle_count,self.grid_len,
                MAX_CELL_PARTICLES,self.particle_count_per_sample,
                self.grid_count_per_sample,
            ],
            device=self.device,
        )


def launch_kernel_g2p(particle_pos,face_u,face_v,particle_count,grid_len,radius,kernel_kind,device):
    particle_velocity=wp.empty((particle_count,2),dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            kernel_g2p_component_kernel,
            dim=particle_count,
            inputs=[
                particle_pos,face_values,particle_velocity,particle_count,
                grid_len,int(component),float(radius),int(kernel_kind),
            ],
            device=device,
        )
    return particle_velocity


def launch_kernel_g2p_batch(
    particle_pos,
    face_u,
    face_v,
    particle_count,
    grid_len,
    radius,
    kernel_kind,
    particle_count_per_sample,
    grid_count_per_sample,
    device,
):
    particle_velocity=wp.empty((particle_count,2),dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            kernel_g2p_component_batch_kernel,
            dim=particle_count,
            inputs=[
                particle_pos,face_values,particle_velocity,particle_count,
                grid_len,int(component),float(radius),int(kernel_kind),
                particle_count_per_sample,grid_count_per_sample,
            ],
            device=device,
        )
    return particle_velocity


def launch_apic_g2p(particle_pos,face_u,face_v,particle_count,grid_len,radius,kernel_kind,device):
    particle_velocity=wp.empty((particle_count,2),dtype=float,device=device)
    affine=wp.empty((particle_count,2,2),dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_g2p_component_train_kernel,
            dim=particle_count,
            inputs=[
                particle_pos,face_values,particle_velocity,affine,
                particle_count,grid_len,int(component),float(radius),
                int(kernel_kind),1.0e-6,
            ],
            device=device,
        )
    return particle_velocity,affine


def launch_apic_g2p_batch(
    particle_pos,
    face_u,
    face_v,
    particle_count,
    grid_len,
    radius,
    kernel_kind,
    particle_count_per_sample,
    grid_count_per_sample,
    device,
):
    particle_velocity=wp.empty((particle_count,2),dtype=float,device=device)
    affine=wp.empty((particle_count,2,2),dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_g2p_component_train_batch_kernel,
            dim=particle_count,
            inputs=[
                particle_pos,face_values,particle_velocity,affine,
                particle_count,grid_len,int(component),float(radius),
                int(kernel_kind),1.0e-6,particle_count_per_sample,
                grid_count_per_sample,
            ],
            device=device,
        )
    return particle_velocity,affine


def launch_apic_p2g_faces(
    particle_pos,
    particle_mass,
    particle_velocity,
    affine,
    cell_table,
    grid_count,
    grid_len,
    radius,
    kernel_kind,
    device,
):
    cell_table.rebuild(particle_pos)
    face_u=wp.empty(grid_count,dtype=float,device=device)
    face_v=wp.empty(grid_count,dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_p2g_component_cell_train_kernel,
            dim=grid_count,
            inputs=[
                particle_pos,particle_mass,particle_velocity,affine,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                grid_len,int(component),float(radius),int(kernel_kind),
                MAX_CELL_PARTICLES,
            ],
            device=device,
        )
    return face_u,face_v


def launch_apic_p2g_faces_batch(
    particle_pos,
    particle_mass,
    particle_velocity,
    affine,
    cell_table,
    grid_count,
    grid_len,
    radius,
    kernel_kind,
    grid_count_per_sample,
    device,
):
    cell_table.rebuild(particle_pos)
    face_u=wp.empty(grid_count,dtype=float,device=device)
    face_v=wp.empty(grid_count,dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_p2g_component_cell_train_batch_kernel,
            dim=grid_count,
            inputs=[
                particle_pos,particle_mass,particle_velocity,affine,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                grid_len,int(component),float(radius),int(kernel_kind),
                MAX_CELL_PARTICLES,grid_count_per_sample,
            ],
            device=device,
        )
    return face_u,face_v


def launch_kernel_p2g_faces(
    particle_pos,
    particle_mass,
    particle_velocity,
    cell_table,
    grid_count,
    grid_len,
    radius,
    kernel_kind,
    device,
):
    cell_table.rebuild(particle_pos)
    face_u=wp.empty(grid_count,dtype=float,device=device)
    face_v=wp.empty(grid_count,dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            kernel_p2g_component_cell_train_kernel,
            dim=grid_count,
            inputs=[
                particle_pos,particle_mass,particle_velocity,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                grid_len,int(component),float(radius),int(kernel_kind),
                MAX_CELL_PARTICLES,
            ],
            device=device,
        )
    return face_u,face_v


def launch_kernel_p2g_faces_batch(
    particle_pos,
    particle_mass,
    particle_velocity,
    cell_table,
    grid_count,
    grid_len,
    radius,
    kernel_kind,
    grid_count_per_sample,
    device,
):
    cell_table.rebuild(particle_pos)
    face_u=wp.empty(grid_count,dtype=float,device=device)
    face_v=wp.empty(grid_count,dtype=float,device=device)
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            kernel_p2g_component_cell_train_batch_kernel,
            dim=grid_count,
            inputs=[
                particle_pos,particle_mass,particle_velocity,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                grid_len,int(component),float(radius),int(kernel_kind),
                MAX_CELL_PARTICLES,grid_count_per_sample,
            ],
            device=device,
        )
    return face_u,face_v


def faces_to_matrices(face_u,face_v,grid_count,device):
    face_u_matrix=wp.empty((grid_count,1),dtype=float,device=device)
    face_v_matrix=wp.empty((grid_count,1),dtype=float,device=device)
    wp.launch(
        face_vector_to_matrix_kernel,
        dim=grid_count,
        inputs=[face_u,face_v,face_u_matrix,face_v_matrix,grid_count],
        device=device,
    )
    return face_u_matrix,face_v_matrix


def make_grid_output_from_faces(face_u,face_v,density,grid_count,grid_len,device):
    grid_output=wp.empty((grid_count,3),dtype=float,device=device)
    wp.launch(
        faces_to_grid_output_kernel,
        dim=grid_count,
        inputs=[face_u,face_v,density,grid_output,grid_len],
        device=device,
    )
    return grid_output


def make_grid_output_from_faces_batch(
    face_u,
    face_v,
    density,
    grid_count,
    grid_len,
    grid_count_per_sample,
    device,
):
    grid_output=wp.empty((grid_count,3),dtype=float,device=device)
    wp.launch(
        faces_to_grid_output_batch_kernel,
        dim=grid_count,
        inputs=[
            face_u,face_v,density,grid_output,grid_len,
            grid_count_per_sample,
        ],
        device=device,
    )
    return grid_output


def create_rollout_sample(rng,grid_len=None):
    if grid_len is None:
        grid_len=int(rng.choice(np.asarray(TRAIN_RESOLUTIONS,dtype=np.int32)))
    teacher_grid_len=int(grid_len)*TEACHER_SCALE
    student_sets=load_point_sets(grid_len)
    teacher_sets=load_point_sets(teacher_grid_len)
    student_count=min(SET_COUNT,student_sets.shape[0])
    teacher_count=min(SET_COUNT,teacher_sets.shape[0])
    student_set_id=int(rng.integers(0,student_count))
    teacher_set_id=int(rng.integers(0,teacher_count))
    student_translation=rng.random(2).astype(np.float64)
    teacher_translation=rng.random(2).astype(np.float64)
    points=np.mod(
        np.asarray(student_sets[student_set_id],dtype=np.float64)+
        student_translation,1.0
    ).astype(np.float32)
    teacher_points=np.mod(
        np.asarray(teacher_sets[teacher_set_id],dtype=np.float64)+
        teacher_translation,1.0
    ).astype(np.float32)
    particle_count=points.shape[0]
    teacher_particle_count=teacher_points.shape[0]
    masses,mass_feature=sample_masses(rng,particle_count)
    teacher_masses,teacher_mass_feature=sample_masses(rng,teacher_particle_count)
    kernel_index=int(rng.integers(0,len(DENSITY_KERNELS)))
    kernel_name,kernel_radius=DENSITY_KERNELS[kernel_index]
    kernel_kind=KERNEL_KIND_BY_NAME[kernel_name]
    teacher_kernel_radius=float(kernel_radius)*float(TEACHER_SCALE)
    field=sample_velocity_field(rng)
    face_u,face_v=sample_staggered_faces(field,grid_len)
    teacher_face_u,teacher_face_v=sample_staggered_faces(field,teacher_grid_len)
    density=scatter_density(points,masses,grid_len,kernel_name,kernel_radius)
    teacher_density=scatter_density(
        teacher_points,teacher_masses,teacher_grid_len,
        kernel_name,teacher_kernel_radius
    )
    return {
        "grid_len":grid_len,
        "grid_count":grid_len*grid_len,
        "particle_count":particle_count,
        "teacher_grid_len":teacher_grid_len,
        "teacher_grid_count":teacher_grid_len*teacher_grid_len,
        "teacher_particle_count":teacher_particle_count,
        "set_id":student_set_id,
        "teacher_set_id":teacher_set_id,
        "translation":student_translation.astype(np.float32),
        "teacher_translation":teacher_translation.astype(np.float32),
        "kernel_name":kernel_name,
        "kernel_radius":float(kernel_radius),
        "teacher_kernel_radius":float(teacher_kernel_radius),
        "kernel_kind":int(kernel_kind),
        "points":points,
        "teacher_points":teacher_points,
        "masses":masses,
        "mass_feature":mass_feature,
        "teacher_masses":teacher_masses,
        "teacher_mass_feature":teacher_mass_feature,
        "face_u":face_u,
        "face_v":face_v,
        "teacher_face_u":teacher_face_u,
        "teacher_face_v":teacher_face_v,
        "density":density,
        "teacher_density":teacher_density,
        "field_modes":field["modes"].astype(np.float32),
        "field_amplitude":field["amplitude"].astype(np.float32),
        "field_phase":field["phase"].astype(np.float32),
        "field_uniform":field["uniform"].astype(np.float32),
        "field_scale":np.asarray([field["scale"]],dtype=np.float32),
    }


def to_warp_rollout_sample(sample,device):
    return {
        "grid_len":sample["grid_len"],
        "grid_count":sample["grid_count"],
        "particle_count":sample["particle_count"],
        "teacher_grid_len":sample["teacher_grid_len"],
        "teacher_grid_count":sample["teacher_grid_count"],
        "teacher_particle_count":sample["teacher_particle_count"],
        "kernel_kind":sample["kernel_kind"],
        "kernel_radius":sample["kernel_radius"],
        "teacher_kernel_radius":sample["teacher_kernel_radius"],
        "particle_pos0":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "teacher_particle_pos0":wp.array(
            sample["teacher_points"],dtype=wp.vec2,device=device
        ),
        "particle_mass":wp.array(sample["masses"],dtype=float,device=device),
        "particle_mass_feature":wp.array(
            sample["mass_feature"],dtype=float,device=device
        ),
        "teacher_particle_mass":wp.array(
            sample["teacher_masses"],dtype=float,device=device
        ),
        "teacher_particle_mass_feature":wp.array(
            sample["teacher_mass_feature"],dtype=float,device=device
        ),
        "face_u0":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v0":wp.array(sample["face_v"],dtype=float,device=device),
        "teacher_face_u0":wp.array(
            sample["teacher_face_u"],dtype=float,device=device
        ),
        "teacher_face_v0":wp.array(
            sample["teacher_face_v"],dtype=float,device=device
        ),
        "density0":wp.array(sample["density"],dtype=float,device=device),
        "teacher_density0":wp.array(
            sample["teacher_density"],dtype=float,device=device
        ),
    }


def load_ground_truth_manifest(path=GROUND_TRUTH_MANIFEST_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path};run python generate.py first"
        )
    with open(path,"r",encoding="utf-8") as file:
        return json.load(file)


def available_ground_truth_entries(manifest):
    entries=[]
    train_resolution_set=set(int(item) for item in TRAIN_RESOLUTIONS)
    for entry in manifest.get("resolutions",[]):
        grid_len=int(entry["grid_len"])
        sample_count=int(entry["sample_count"])
        if grid_len in train_resolution_set and sample_count>0:
            entries.append(entry)
    if not entries:
        raise ValueError(
            "Ground truth manifest contains no usable training resolution"
        )
    return entries


def ground_truth_sample_path(entry,sample_id):
    pattern=entry["file_pattern"]
    relative_path=pattern.format(sample_id=int(sample_id))
    return os.path.join(GROUND_TRUTH_DIR,relative_path)


def load_ground_truth_sample(rng,entries):
    entry=entries[int(rng.integers(0,len(entries)))]
    sample_count=int(entry["sample_count"])
    sample_id=int(rng.integers(0,sample_count))
    path=ground_truth_sample_path(entry,sample_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing ground truth sample {path}")
    with np.load(path) as data:
        teacher_face_u_steps=np.asarray(
            data["teacher_face_u_steps"],dtype=np.float32
        )
        teacher_face_v_steps=np.asarray(
            data["teacher_face_v_steps"],dtype=np.float32
        )
        teacher_grid_targets=np.asarray(
            data["teacher_grid_targets"],dtype=np.float32
        )
        sample={
            "path":path,
            "sample_id":int(np.asarray(data["sample_id"]).reshape(-1)[0]),
            "grid_len":int(np.asarray(data["grid_len"]).reshape(-1)[0]),
            "grid_count":int(np.asarray(data["grid_count"]).reshape(-1)[0]),
            "particle_count":int(
                np.asarray(data["particle_count"]).reshape(-1)[0]
            ),
            "teacher_grid_len":int(
                np.asarray(data["teacher_grid_len"]).reshape(-1)[0]
            ),
            "teacher_grid_count":int(
                np.asarray(data["teacher_grid_count"]).reshape(-1)[0]
            ),
            "teacher_particle_count":int(
                np.asarray(data["teacher_particle_count"]).reshape(-1)[0]
            ),
            "set_id":int(np.asarray(data["set_id"]).reshape(-1)[0]),
            "teacher_set_id":int(
                np.asarray(data["teacher_set_id"]).reshape(-1)[0]
            ),
            "translation":np.asarray(data["translation"],dtype=np.float32),
            "teacher_translation":np.asarray(
                data["teacher_translation"],dtype=np.float32
            ),
            "kernel_name":str(np.asarray(data["kernel_name"]).item()),
            "kernel_radius":float(
                np.asarray(data["kernel_radius"]).reshape(-1)[0]
            ),
            "teacher_kernel_radius":float(
                np.asarray(data["teacher_kernel_radius"]).reshape(-1)[0]
            ),
            "kernel_kind":int(
                np.asarray(data["kernel_kind"]).reshape(-1)[0]
            ),
            "points":np.asarray(data["points"],dtype=np.float32),
            "teacher_points":np.asarray(data["teacher_points"],dtype=np.float32),
            "masses":np.asarray(data["masses"],dtype=np.float32),
            "mass_feature":np.asarray(data["mass_feature"],dtype=np.float32),
            "teacher_masses":np.asarray(
                data["teacher_masses"],dtype=np.float32
            ),
            "teacher_mass_feature":np.asarray(
                data["teacher_mass_feature"],dtype=np.float32
            ),
            "face_u":np.asarray(data["face_u0"],dtype=np.float32),
            "face_v":np.asarray(data["face_v0"],dtype=np.float32),
            "teacher_face_u":teacher_face_u_steps[0],
            "teacher_face_v":teacher_face_v_steps[0],
            "density":np.asarray(data["density0"],dtype=np.float32),
            "teacher_density":np.asarray(
                data["teacher_density0"],dtype=np.float32
            ),
            "teacher_face_u_steps":teacher_face_u_steps,
            "teacher_face_v_steps":teacher_face_v_steps,
            "teacher_grid_targets":teacher_grid_targets,
        }
    return sample


def to_warp_ground_truth_sample(sample,device):
    warp_sample=to_warp_rollout_sample(sample,device)
    teacher_face_u_steps=[
        wp.array(item,dtype=float,device=device)
        for item in sample["teacher_face_u_steps"]
    ]
    teacher_face_v_steps=[
        wp.array(item,dtype=float,device=device)
        for item in sample["teacher_face_v_steps"]
    ]
    teacher_grid_targets=[
        wp.array(item,dtype=float,device=device)
        for item in sample["teacher_grid_targets"]
    ]
    return warp_sample,teacher_face_u_steps,teacher_face_v_steps,teacher_grid_targets


def compute_teacher_states(sample,device,rollout_steps=ROLLOUT_STEPS):
    grid_len=sample["grid_len"]
    grid_count=sample["grid_count"]
    particle_count=sample["particle_count"]
    teacher_grid_len=sample["teacher_grid_len"]
    teacher_grid_count=sample["teacher_grid_count"]
    teacher_particle_count=sample["teacher_particle_count"]
    kernel_kind=sample["kernel_kind"]
    kernel_radius=sample["kernel_radius"]
    teacher_kernel_radius=sample["teacher_kernel_radius"]
    teacher_particle_pos=sample["teacher_particle_pos0"]
    face_u=sample["teacher_face_u0"]
    face_v=sample["teacher_face_v0"]
    density=wp.empty(teacher_grid_count,dtype=float,device=device)
    density_scatter=DensityScatterGpu(
        device,teacher_particle_count,teacher_grid_count,teacher_grid_len,
        teacher_kernel_radius,kernel_kind,
    )
    pressure=PressureProjectionTrain(device,teacher_grid_len)
    cell_table=ParticleCellTable(
        device,teacher_particle_count,teacher_grid_count,teacher_grid_len
    )
    grid_targets=[]
    teacher_face_u_steps=[]
    teacher_face_v_steps=[]
    for step in range(int(rollout_steps)+1):
        density_scatter.compute(
            teacher_particle_pos,sample["teacher_particle_mass"],density
        )
        teacher_face_u_steps.append(face_u)
        teacher_face_v_steps.append(face_v)
        target_grid=wp.empty((grid_count,3),dtype=float,device=device)
        wp.launch(
            restrict_teacher_faces_kernel,
            dim=grid_count,
            inputs=[
                face_u,face_v,density,target_grid,grid_len,teacher_grid_len,
                TEACHER_SCALE,
            ],
            device=device,
        )
        grid_targets.append(target_grid)
        if step==int(rollout_steps):
            break
        teacher_particle_velocity,affine=launch_apic_g2p(
            teacher_particle_pos,face_u,face_v,teacher_particle_count,
            teacher_grid_len,teacher_kernel_radius,kernel_kind,device
        )
        next_teacher_pos=wp.empty(
            teacher_particle_count,dtype=wp.vec2,device=device
        )
        wp.launch(
            advect_particles_train_kernel,
            dim=teacher_particle_count,
            inputs=[
                teacher_particle_pos,teacher_particle_velocity,next_teacher_pos,
                float(DT),teacher_particle_count,
            ],
            device=device,
        )
        teacher_particle_pos=next_teacher_pos
        density_scatter.compute(
            teacher_particle_pos,sample["teacher_particle_mass"],density
        )
        face_u_raw,face_v_raw=launch_apic_p2g_faces(
            teacher_particle_pos,sample["teacher_particle_mass"],
            teacher_particle_velocity,affine,cell_table,teacher_grid_count,
            teacher_grid_len,teacher_kernel_radius,kernel_kind,device
        )
        face_u,face_v,_=pressure.project(face_u_raw,face_v_raw,density)
    return teacher_face_u_steps,teacher_face_v_steps,grid_targets


def rollout_steps_for_epoch(epoch):
    if int(epoch)<=WARMUP_EPOCHS:
        return WARMUP_ROLLOUT_STEPS
    return ROLLOUT_STEPS


def compute_projected_loss_and_adjoint(
    pressure,
    face_u,
    face_v,
    density,
    target_grid,
    loss_terms,
    loss_weights,
    grid_count,
    grid_len,
    device,
):
    projected_face_u,projected_face_v,_=pressure.project(face_u,face_v,density)
    projected_grid=wp.empty((grid_count,3),dtype=float,device=device)
    projected_grid_grad=wp.empty((grid_count,3),dtype=float,device=device)
    wp.launch(
        projection_output_and_grad_kernel,
        dim=grid_count,
        inputs=[
            projected_face_u,projected_face_v,density,target_grid,
            projected_grid,projected_grid_grad,loss_terms,grid_len,
            float(loss_weights[1]),float(loss_weights[2]),
        ],
        device=device,
    )
    p2g_output_grad=pressure.grid_output_adjoint(projected_grid_grad)
    return projected_face_u,projected_face_v,projected_grid,p2g_output_grad


def run_rollout_training_step(
    model,
    sample,
    teacher_face_u_steps,
    teacher_face_v_steps,
    teacher_grid_targets,
    loss_weights,
    device,
    rollout_steps=ROLLOUT_STEPS,
):
    grid_len=sample["grid_len"]
    grid_count=sample["grid_count"]
    particle_count=sample["particle_count"]
    kernel_kind=sample["kernel_kind"]
    kernel_radius=sample["kernel_radius"]
    particle_pos=sample["particle_pos0"]
    face_u=sample["face_u0"]
    face_v=sample["face_v0"]
    density=wp.empty(grid_count,dtype=float,device=device)
    density_scatter=DensityScatterGpu(
        device,particle_count,grid_count,grid_len,kernel_radius,kernel_kind
    )
    density_scatter.compute(particle_pos,sample["particle_mass"],density)
    particle_velocity=launch_kernel_g2p(
        particle_pos,face_u,face_v,particle_count,grid_len,
        kernel_radius,kernel_kind,device
    )
    face_u_matrix,face_v_matrix=faces_to_matrices(face_u,face_v,grid_count,device)
    pressure=PressureProjectionTrain(device,grid_len)
    neighbor_tables=GpuNeighborTables(
        device,particle_count,grid_count,grid_len,ATTENTION_RADIUS_H,
        P2G_MAX_CONTEXT,G2P_MAX_CONTEXT,MAX_CELL_PARTICLES,
    )
    loss_terms=wp.zeros(3,dtype=float,device=device,requires_grad=True)
    incoming_grads={}
    pred_particles=[]
    pred_grids=[]
    for step in range(1,int(rollout_steps)+1):
        with disabled_tape():
            _,g2p_neighbors=neighbor_tables.rebuild(particle_pos)
        pred_particle=model.g2p_with_neighbors_matrix_velocity(
            particle_pos,particle_velocity,sample["particle_mass_feature"],
            face_u_matrix,face_v_matrix,density,g2p_neighbors,
            particle_count,grid_count,grid_len,G2P_MAX_CONTEXT,
        )
        with disabled_tape():
            target_particle=launch_kernel_g2p(
                particle_pos,teacher_face_u_steps[step-1],
                teacher_face_v_steps[step-1],particle_count,
                sample["teacher_grid_len"],sample["teacher_kernel_radius"],
                kernel_kind,device
            )
            particle_grad=wp.empty((particle_count,2),dtype=float,device=device)
            wp.launch(
                particle_rollout_loss_kernel,
                dim=particle_count,
                inputs=[
                    pred_particle,target_particle,
                    sample["particle_mass"],particle_grad,loss_terms,
                    particle_count,float(loss_weights[0]),
                ],
                device=device,
            )
        incoming_grads[pred_particle]=particle_grad
        with disabled_tape():
            next_particle_pos=wp.empty(particle_count,dtype=wp.vec2,device=device)
            wp.launch(
                advect_particles_train_kernel,
                dim=particle_count,
                inputs=[
                    particle_pos,pred_particle,next_particle_pos,float(DT),
                    particle_count,
                ],
                device=device,
            )
            particle_pos=next_particle_pos
            particle_velocity=pred_particle
            density_scatter.compute(particle_pos,sample["particle_mass"],density)
            p2g_neighbors,_=neighbor_tables.rebuild(particle_pos)
        pred_grid=model.p2g_with_neighbors_matrix_velocity(
            particle_pos,particle_velocity,sample["particle_mass_feature"],
            face_u_matrix,face_v_matrix,density,p2g_neighbors,
            particle_count,grid_count,grid_len,P2G_MAX_CONTEXT,
        )
        with disabled_tape():
            raw_face_u=wp.empty(grid_count,dtype=float,device=device)
            raw_face_v=wp.empty(grid_count,dtype=float,device=device)
            wp.launch(
                grid_output_to_face_vectors_kernel,
                dim=grid_count,
                inputs=[
                    pred_grid,raw_face_u,raw_face_v,density,grid_len,
                ],
                device=device,
            )
            projected_face_u,projected_face_v,projected_grid,p2g_grad=(
                compute_projected_loss_and_adjoint(
                    pressure,raw_face_u,raw_face_v,density,
                    teacher_grid_targets[step],loss_terms,loss_weights,
                    grid_count,grid_len,device
                )
            )
        incoming_grads[pred_grid]=p2g_grad
        with disabled_tape():
            face_u=projected_face_u
            face_v=projected_face_v
            face_u_matrix,face_v_matrix=faces_to_matrices(
                face_u,face_v,grid_count,device
            )
        pred_particles.append(pred_particle)
        pred_grids.append(projected_grid)
    total_loss=wp.zeros(1,dtype=float,device=device,requires_grad=True)
    with disabled_tape():
        wp.launch(
            total_rollout_loss_kernel,
            dim=1,
            inputs=[
                loss_terms,total_loss,float(loss_weights[0]),float(loss_weights[1]),
                float(loss_weights[2]),
            ],
            device=device,
        )
    return loss_terms,total_loss,incoming_grads,pred_particles,pred_grids


def create_sample(rng,grid_len=None):
    if grid_len is None:
        grid_len=int(rng.choice(np.asarray(TRAIN_RESOLUTIONS,dtype=np.int32)))
    point_sets=load_point_sets(grid_len)
    set_count=min(SET_COUNT,point_sets.shape[0])
    set_id=int(rng.integers(0,set_count))
    translation=rng.random(2).astype(np.float64)
    points=np.mod(np.asarray(point_sets[set_id],dtype=np.float64)+translation,1.0).astype(np.float32)
    particle_count=points.shape[0]
    masses,mass_feature=sample_masses(rng,particle_count)
    kernel_index=int(rng.integers(0,len(DENSITY_KERNELS)))
    kernel_name,kernel_radius=DENSITY_KERNELS[kernel_index]
    density=scatter_density(points,masses,grid_len,kernel_name,kernel_radius)
    field=sample_velocity_field(rng)
    particle_velocity=evaluate_velocity(field,points.astype(np.float64))
    face_u,face_v=sample_staggered_faces(field,grid_len)
    grid_target=make_grid_target(face_u,face_v,density,grid_len)
    p2g_neighbors,p2g_stats=build_p2g_neighbor_indices(
        points,grid_len,ATTENTION_RADIUS_H,P2G_MAX_CONTEXT
    )
    g2p_neighbors,g2p_stats=build_g2p_neighbor_indices(
        points,grid_len,ATTENTION_RADIUS_H,G2P_MAX_CONTEXT
    )
    return {
        "grid_len":grid_len,
        "grid_count":grid_len*grid_len,
        "particle_count":particle_count,
        "set_id":set_id,
        "translation":translation.astype(np.float32),
        "kernel_name":kernel_name,
        "kernel_radius":float(kernel_radius),
        "points":points,
        "masses":masses,
        "mass_feature":mass_feature,
        "particle_velocity":particle_velocity,
        "face_u":face_u.reshape(-1,1),
        "face_v":face_v.reshape(-1,1),
        "density":density,
        "grid_target":grid_target,
        "p2g_neighbors":p2g_neighbors,
        "g2p_neighbors":g2p_neighbors,
        "p2g_stats":p2g_stats,
        "g2p_stats":g2p_stats,
    }


def to_warp_sample(sample,device):
    return {
        "grid_len":sample["grid_len"],
        "grid_count":sample["grid_count"],
        "particle_count":sample["particle_count"],
        "particle_pos":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "particle_velocity":wp.array(sample["particle_velocity"],dtype=wp.vec2,device=device),
        "particle_mass":wp.array(sample["masses"],dtype=float,device=device),
        "particle_mass_feature":wp.array(sample["mass_feature"],dtype=float,device=device),
        "face_u":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v":wp.array(sample["face_v"],dtype=float,device=device),
        "grid_density":wp.array(sample["density"],dtype=float,device=device),
        "grid_target":wp.array(sample["grid_target"],dtype=float,device=device),
        "p2g_neighbors":wp.array(sample["p2g_neighbors"],dtype=int,device=device),
        "g2p_neighbors":wp.array(sample["g2p_neighbors"],dtype=int,device=device),
    }


def create_one_step_sample(rng,grid_len=None,kernel_choice=None):
    if grid_len is None:
        grid_len=int(rng.choice(np.asarray(TRAIN_RESOLUTIONS,dtype=np.int32)))
    point_sets=load_point_sets(grid_len)
    set_count=min(SET_COUNT,point_sets.shape[0])
    set_id=int(rng.integers(0,set_count))
    translation=rng.random(2).astype(np.float64)
    points=np.mod(
        np.asarray(point_sets[set_id],dtype=np.float64)+translation,1.0
    ).astype(np.float32)
    particle_count=points.shape[0]
    masses,mass_feature=sample_masses(rng,particle_count)
    if kernel_choice is None:
        kernel_index=int(rng.integers(0,len(DENSITY_KERNELS)))
        kernel_name,kernel_radius=DENSITY_KERNELS[kernel_index]
    else:
        kernel_name,kernel_radius=kernel_choice
    kernel_kind=KERNEL_KIND_BY_NAME[kernel_name]
    field=sample_velocity_field(rng)
    face_u,face_v=sample_staggered_faces(field,grid_len)
    particle_velocity_exact=evaluate_velocity(field,points.astype(np.float64))
    grid_density=scatter_density(points,masses,grid_len,kernel_name,kernel_radius)
    p2g_density_input=(
        grid_density.astype(np.float64)+
        rng.normal(0.0,RHO_NOISE_STD,size=grid_density.shape)
    ).astype(np.float32)
    return {
        "grid_len":grid_len,
        "grid_count":grid_len*grid_len,
        "particle_count":particle_count,
        "set_id":set_id,
        "translation":translation.astype(np.float32),
        "kernel_name":kernel_name,
        "kernel_radius":float(kernel_radius),
        "kernel_kind":int(kernel_kind),
        "points":points,
        "masses":masses,
        "mass_feature":mass_feature,
        "particle_velocity_exact":particle_velocity_exact,
        "face_u":face_u,
        "face_v":face_v,
        "grid_density":grid_density,
        "p2g_density_input":p2g_density_input,
    }


def create_one_step_batch_sample(rng,batch_count,grid_len=None):
    batch_count=int(batch_count)
    if batch_count<=0:
        raise ValueError("batch_count must be positive")
    if grid_len is None:
        grid_len=int(rng.choice(np.asarray(TRAIN_RESOLUTIONS,dtype=np.int32)))
    kernel_index=int(rng.integers(0,len(DENSITY_KERNELS)))
    kernel_choice=DENSITY_KERNELS[kernel_index]
    samples=[
        create_one_step_sample(rng,grid_len,kernel_choice)
        for _ in range(batch_count)
    ]
    grid_count_per_sample=grid_len*grid_len
    particle_count_per_sample=samples[0]["particle_count"]
    points=[]
    masses=[]
    mass_feature=[]
    particle_velocity_exact=[]
    face_u=[]
    face_v=[]
    grid_density=[]
    p2g_density_input=[]
    p2g_neighbors=[]
    g2p_neighbors=[]
    p2g_stats=[]
    g2p_stats=[]
    set_ids=[]
    translations=[]
    for batch_index,sample in enumerate(samples):
        if sample["particle_count"]!=particle_count_per_sample:
            raise ValueError("All batch samples must have the same particle count")
        particle_offset=batch_index*particle_count_per_sample
        grid_offset=batch_index*grid_count_per_sample
        local_p2g,local_p2g_stats=build_p2g_neighbor_indices(
            sample["points"],grid_len,ATTENTION_RADIUS_H,P2G_MAX_CONTEXT
        )
        local_g2p,local_g2p_stats=build_g2p_neighbor_indices(
            sample["points"],grid_len,ATTENTION_RADIUS_H,G2P_MAX_CONTEXT
        )
        local_p2g=local_p2g.copy()
        local_g2p=local_g2p.copy()
        p2g_valid=local_p2g>=0
        g2p_valid=local_g2p>=0
        local_p2g[p2g_valid]+=particle_offset
        local_g2p[g2p_valid]+=grid_offset
        points.append(sample["points"])
        masses.append(sample["masses"])
        mass_feature.append(sample["mass_feature"])
        particle_velocity_exact.append(sample["particle_velocity_exact"])
        face_u.append(sample["face_u"])
        face_v.append(sample["face_v"])
        grid_density.append(sample["grid_density"])
        p2g_density_input.append(sample["p2g_density_input"])
        p2g_neighbors.append(local_p2g)
        g2p_neighbors.append(local_g2p)
        p2g_stats.append(local_p2g_stats)
        g2p_stats.append(local_g2p_stats)
        set_ids.append(sample["set_id"])
        translations.append(sample["translation"])
    kernel_name,kernel_radius=kernel_choice
    return {
        "batch_count":batch_count,
        "grid_len":grid_len,
        "grid_count_per_sample":grid_count_per_sample,
        "particle_count_per_sample":particle_count_per_sample,
        "grid_count":grid_count_per_sample*batch_count,
        "particle_count":particle_count_per_sample*batch_count,
        "set_ids":set_ids,
        "translations":np.stack(translations,axis=0),
        "kernel_name":kernel_name,
        "kernel_radius":float(kernel_radius),
        "kernel_kind":int(KERNEL_KIND_BY_NAME[kernel_name]),
        "points":np.concatenate(points,axis=0).astype(np.float32),
        "masses":np.concatenate(masses,axis=0).astype(np.float32),
        "mass_feature":np.concatenate(mass_feature,axis=0).astype(np.float32),
        "particle_velocity_exact":np.concatenate(
            particle_velocity_exact,axis=0
        ).astype(np.float32),
        "face_u":np.concatenate(face_u,axis=0).astype(np.float32),
        "face_v":np.concatenate(face_v,axis=0).astype(np.float32),
        "grid_density":np.concatenate(grid_density,axis=0).astype(np.float32),
        "p2g_density_input":np.concatenate(
            p2g_density_input,axis=0
        ).astype(np.float32),
        "p2g_neighbors":np.concatenate(p2g_neighbors,axis=0).astype(np.int32),
        "g2p_neighbors":np.concatenate(g2p_neighbors,axis=0).astype(np.int32),
        "p2g_stats":p2g_stats,
        "g2p_stats":g2p_stats,
    }


def to_warp_one_step_sample(sample,device):
    grid_count=sample["grid_count"]
    particle_count=sample["particle_count"]
    grid_len=sample["grid_len"]
    kernel_radius=sample["kernel_radius"]
    kernel_kind=sample["kernel_kind"]
    warp_sample={
        "grid_len":grid_len,
        "grid_count":grid_count,
        "particle_count":particle_count,
        "kernel_kind":kernel_kind,
        "kernel_radius":kernel_radius,
        "particle_pos0":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "particle_mass":wp.array(sample["masses"],dtype=float,device=device),
        "particle_mass_feature":wp.array(
            sample["mass_feature"],dtype=float,device=device
        ),
        "particle_velocity_exact":wp.array(
            sample["particle_velocity_exact"],dtype=float,device=device
        ),
        "face_u0":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v0":wp.array(sample["face_v"],dtype=float,device=device),
        "p2g_density_input":wp.array(
            sample["p2g_density_input"],dtype=float,device=device
        ),
        "density_target":wp.array(sample["grid_density"],dtype=float,device=device),
    }
    particle_velocity0=launch_kernel_g2p(
        warp_sample["particle_pos0"],
        warp_sample["face_u0"],
        warp_sample["face_v0"],
        particle_count,
        grid_len,
        kernel_radius,
        kernel_kind,
        device,
    )
    cell_table=ParticleCellTable(device,particle_count,grid_count,grid_len)
    p2g_face_u,p2g_face_v=launch_kernel_p2g_faces(
        warp_sample["particle_pos0"],
        warp_sample["particle_mass"],
        warp_sample["particle_velocity_exact"],
        cell_table,
        grid_count,
        grid_len,
        kernel_radius,
        kernel_kind,
        device,
    )
    p2g_grid0=make_grid_output_from_faces(
        p2g_face_u,p2g_face_v,warp_sample["density_target"],
        grid_count,grid_len,device
    )
    grid_target=make_grid_target(
        sample["face_u"],sample["face_v"],sample["grid_density"],grid_len
    )
    p2g_neighbors,p2g_stats=build_p2g_neighbor_indices(
        sample["points"],grid_len,ATTENTION_RADIUS_H,P2G_MAX_CONTEXT
    )
    g2p_neighbors,g2p_stats=build_g2p_neighbor_indices(
        sample["points"],grid_len,ATTENTION_RADIUS_H,G2P_MAX_CONTEXT
    )
    face_u_matrix,face_v_matrix=faces_to_matrices(
        warp_sample["face_u0"],warp_sample["face_v0"],grid_count,device
    )
    p2g_face_u_matrix,p2g_face_v_matrix=faces_to_matrices(
        p2g_face_u,p2g_face_v,grid_count,device
    )
    warp_sample.update({
        "particle_velocity0":particle_velocity0,
        "particle_target":warp_sample["particle_velocity_exact"],
        "p2g_grid0":p2g_grid0,
        "g2p_density0":warp_sample["density_target"],
        "p2g_density0":warp_sample["p2g_density_input"],
        "grid_target":wp.array(grid_target,dtype=float,device=device),
        "face_u_matrix":face_u_matrix,
        "face_v_matrix":face_v_matrix,
        "p2g_face_u_matrix":p2g_face_u_matrix,
        "p2g_face_v_matrix":p2g_face_v_matrix,
        "p2g_neighbors":wp.array(p2g_neighbors,dtype=int,device=device),
        "g2p_neighbors":wp.array(g2p_neighbors,dtype=int,device=device),
    })
    sample["p2g_stats"]=p2g_stats
    sample["g2p_stats"]=g2p_stats
    return warp_sample


def to_warp_one_step_batch_sample(sample,device):
    grid_count=sample["grid_count"]
    particle_count=sample["particle_count"]
    grid_len=sample["grid_len"]
    grid_count_per_sample=sample["grid_count_per_sample"]
    particle_count_per_sample=sample["particle_count_per_sample"]
    kernel_radius=sample["kernel_radius"]
    kernel_kind=sample["kernel_kind"]
    warp_sample={
        "batch_count":sample["batch_count"],
        "grid_len":grid_len,
        "grid_count":grid_count,
        "particle_count":particle_count,
        "grid_count_per_sample":grid_count_per_sample,
        "particle_count_per_sample":particle_count_per_sample,
        "kernel_kind":kernel_kind,
        "kernel_radius":kernel_radius,
        "particle_pos0":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "particle_mass":wp.array(sample["masses"],dtype=float,device=device),
        "particle_mass_feature":wp.array(
            sample["mass_feature"],dtype=float,device=device
        ),
        "particle_velocity_exact":wp.array(
            sample["particle_velocity_exact"],dtype=float,device=device
        ),
        "face_u0":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v0":wp.array(sample["face_v"],dtype=float,device=device),
        "p2g_density_input":wp.array(
            sample["p2g_density_input"],dtype=float,device=device
        ),
        "density_target":wp.array(sample["grid_density"],dtype=float,device=device),
        "p2g_neighbors":wp.array(sample["p2g_neighbors"],dtype=int,device=device),
        "g2p_neighbors":wp.array(sample["g2p_neighbors"],dtype=int,device=device),
    }
    particle_velocity0=launch_kernel_g2p_batch(
        warp_sample["particle_pos0"],
        warp_sample["face_u0"],
        warp_sample["face_v0"],
        particle_count,
        grid_len,
        kernel_radius,
        kernel_kind,
        particle_count_per_sample,
        grid_count_per_sample,
        device,
    )
    cell_table=ParticleCellTableBatch(
        device,particle_count,grid_count,grid_len,
        particle_count_per_sample,grid_count_per_sample
    )
    p2g_face_u,p2g_face_v=launch_kernel_p2g_faces_batch(
        warp_sample["particle_pos0"],
        warp_sample["particle_mass"],
        warp_sample["particle_velocity_exact"],
        cell_table,
        grid_count,
        grid_len,
        kernel_radius,
        kernel_kind,
        grid_count_per_sample,
        device,
    )
    p2g_grid0=make_grid_output_from_faces_batch(
        p2g_face_u,p2g_face_v,warp_sample["density_target"],
        grid_count,grid_len,grid_count_per_sample,device
    )
    grid_targets=[]
    for batch_index in range(sample["batch_count"]):
        start=batch_index*grid_count_per_sample
        end=start+grid_count_per_sample
        grid_targets.append(
            make_grid_target(
                sample["face_u"][start:end],
                sample["face_v"][start:end],
                sample["grid_density"][start:end],
                grid_len,
            )
        )
    face_u_matrix,face_v_matrix=faces_to_matrices(
        warp_sample["face_u0"],warp_sample["face_v0"],grid_count,device
    )
    p2g_face_u_matrix,p2g_face_v_matrix=faces_to_matrices(
        p2g_face_u,p2g_face_v,grid_count,device
    )
    warp_sample.update({
        "particle_velocity0":particle_velocity0,
        "particle_target":warp_sample["particle_velocity_exact"],
        "p2g_grid0":p2g_grid0,
        "g2p_density0":warp_sample["density_target"],
        "p2g_density0":warp_sample["p2g_density_input"],
        "grid_target":wp.array(
            np.concatenate(grid_targets,axis=0).astype(np.float32),
            dtype=float,
            device=device,
        ),
        "face_u_matrix":face_u_matrix,
        "face_v_matrix":face_v_matrix,
        "p2g_face_u_matrix":p2g_face_u_matrix,
        "p2g_face_v_matrix":p2g_face_v_matrix,
    })
    return warp_sample


def create_model(device=DEVICE,rng=None):
    if rng is None:
        rng=np.random.default_rng(SEED+1)
    return AttentionTransferModel(
        device,
        PARTICLE_FEATURE_DIM,
        GRID_FEATURE_DIM,
        LATENT_DIM,
        HIDDEN_DIM,
        HEAD_COUNT,
        KEY_DIM,
        VALUE_DIM,
        PARTICLE_OUTPUT_DIM,
        GRID_OUTPUT_DIM,
        rng=rng,
    )


def run_one_step(model,sample):
    pred_particle=model.g2p_with_neighbors_matrix_velocity(
        sample["particle_pos0"],
        sample["particle_velocity0"],
        sample["particle_mass_feature"],
        sample["face_u_matrix"],
        sample["face_v_matrix"],
        sample["g2p_density0"],
        sample["g2p_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        G2P_MAX_CONTEXT,
    )
    pred_grid=model.p2g_with_neighbors_matrix_velocity(
        sample["particle_pos0"],
        sample["particle_target"],
        sample["particle_mass_feature"],
        sample["p2g_face_u_matrix"],
        sample["p2g_face_v_matrix"],
        sample["p2g_density0"],
        sample["p2g_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        P2G_MAX_CONTEXT,
    )
    return pred_particle,pred_grid


def run_one_step_batch(model,sample):
    pred_particle=model.g2p_with_neighbors_matrix_velocity_batched(
        sample["particle_pos0"],
        sample["particle_velocity0"],
        sample["particle_mass_feature"],
        sample["face_u_matrix"],
        sample["face_v_matrix"],
        sample["g2p_density0"],
        sample["g2p_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        G2P_MAX_CONTEXT,
        sample["grid_count_per_sample"],
    )
    pred_grid=model.p2g_with_neighbors_matrix_velocity_batched(
        sample["particle_pos0"],
        sample["particle_target"],
        sample["particle_mass_feature"],
        sample["p2g_face_u_matrix"],
        sample["p2g_face_v_matrix"],
        sample["p2g_density0"],
        sample["p2g_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        P2G_MAX_CONTEXT,
        sample["grid_count_per_sample"],
    )
    return pred_particle,pred_grid


def compute_one_step_loss(pred_particle,pred_grid,sample,loss_weights,device):
    loss_terms=wp.zeros(3,dtype=float,device=device,requires_grad=True)
    total_loss=wp.zeros(1,dtype=float,device=device,requires_grad=True)
    wp.launch(
        particle_matrix_loss_kernel,
        dim=sample["particle_count"],
        inputs=[
            pred_particle,
            sample["particle_target"],
            sample["particle_mass"],
            loss_terms,
        ],
        device=device,
    )
    wp.launch(
        grid_loss_kernel,
        dim=sample["grid_count"],
        inputs=[pred_grid,sample["grid_target"],loss_terms,sample["grid_count"]],
        device=device,
    )
    wp.launch(
        total_loss_kernel,
        dim=1,
        inputs=[
            loss_terms,total_loss,
            float(loss_weights[0]),float(loss_weights[1]),
            float(loss_weights[2]),
        ],
        device=device,
    )
    return loss_terms,total_loss


def run_roundtrip(model,sample):
    pred_particle=model.g2p_with_neighbors(
        sample["particle_pos"],
        sample["particle_velocity"],
        sample["particle_mass_feature"],
        sample["face_u"],
        sample["face_v"],
        sample["grid_density"],
        sample["g2p_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        G2P_MAX_CONTEXT,
    )
    pred_grid=model.p2g_with_neighbors_matrix_velocity(
        sample["particle_pos"],
        pred_particle,
        sample["particle_mass_feature"],
        sample["face_u"],
        sample["face_v"],
        sample["grid_density"],
        sample["p2g_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        P2G_MAX_CONTEXT,
    )
    return pred_particle,pred_grid


def compute_loss(pred_particle,pred_grid,sample,loss_weights,device):
    loss_terms=wp.zeros(3,dtype=float,device=device,requires_grad=True)
    total_loss=wp.zeros(1,dtype=float,device=device,requires_grad=True)
    wp.launch(
        particle_loss_kernel,
        dim=sample["particle_count"],
        inputs=[
            pred_particle,
            sample["particle_velocity"],
            sample["particle_mass"],
            loss_terms,
        ],
        device=device,
    )
    wp.launch(
        grid_loss_kernel,
        dim=sample["grid_count"],
        inputs=[pred_grid,sample["grid_target"],loss_terms,sample["grid_count"]],
        device=device,
    )
    wp.launch(
        total_loss_kernel,
        dim=1,
        inputs=[
            loss_terms,total_loss,
            float(loss_weights[0]),float(loss_weights[1]),float(loss_weights[2]),
        ],
        device=device,
    )
    return loss_terms,total_loss


def create_optimizer_state(params,device):
    states=[]
    for param in params:
        states.append((
            wp.zeros(param.shape,dtype=float,device=device),
            wp.zeros(param.shape,dtype=float,device=device),
        ))
    return states


def adamw_step(params,states,lr,step,device):
    bias_correction1=1.0-ADAM_BETA1**int(step)
    bias_correction2=1.0-ADAM_BETA2**int(step)
    for param,(first_moment,second_moment) in zip(params,states):
        if param.grad is None:
            continue
        shape=param.shape
        if len(shape)==1:
            wp.launch(
                adamw_step_1d,
                dim=int(shape[0]),
                inputs=[
                    param,param.grad,first_moment,second_moment,
                    float(lr),ADAM_BETA1,ADAM_BETA2,WEIGHT_DECAY,ADAM_EPS,
                    GRADIENT_CLIP,bias_correction1,bias_correction2,
                ],
                device=device,
            )
        elif len(shape)==2:
            wp.launch(
                adamw_step_2d,
                dim=int(shape[0])*int(shape[1]),
                inputs=[
                    param,param.grad,first_moment,second_moment,
                    float(lr),ADAM_BETA1,ADAM_BETA2,WEIGHT_DECAY,ADAM_EPS,
                    GRADIENT_CLIP,bias_correction1,bias_correction2,int(shape[1]),
                ],
                device=device,
            )
        else:
            raise ValueError(f"Unsupported parameter shape {shape}")


def save_checkpoint(model,epoch,loss_weights,path=None):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    if path is None:
        path=os.path.join(CHECKPOINT_DIR,f"model_epoch_{int(epoch):05d}.npz")
    arrays={}
    for index,param in enumerate(model.parameters()):
        arrays[f"param_{index:03d}"]=param.numpy()
    arrays["epoch"]=np.asarray([int(epoch)],dtype=np.int64)
    arrays["loss_weights"]=np.asarray(loss_weights,dtype=np.float32)
    arrays["train_resolutions"]=np.asarray(TRAIN_RESOLUTIONS,dtype=np.int32)
    arrays["architecture"]=np.asarray(
        [
            PARTICLE_FEATURE_DIM,GRID_FEATURE_DIM,LATENT_DIM,HIDDEN_DIM,
            HEAD_COUNT,KEY_DIM,VALUE_DIM,PARTICLE_OUTPUT_DIM,GRID_OUTPUT_DIM,
        ],
        dtype=np.int32,
    )
    np.savez(path,**arrays)
    return path


def calibrate_loss_weights(sample_count=3,grid_len=None,seed=SEED,device=DEVICE):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    model=create_model(device,np.random.default_rng(seed+1))
    rows=[]
    details=[]
    start=time.perf_counter()
    for sample_id in range(int(sample_count)):
        use_grid_len=None
        if grid_len is not None:
            use_grid_len=int(grid_len)
        sample=create_sample(rng,use_grid_len)
        warp_sample=to_warp_sample(sample,device)
        pred_particle,pred_grid=run_roundtrip(model,warp_sample)
        loss_terms,total_loss=compute_loss(
            pred_particle,pred_grid,warp_sample,(1.0,1.0,1.0),device
        )
        terms=loss_terms.numpy().astype(np.float64)
        rows.append(terms)
        details.append({
            "sample_id":sample_id,
            "grid_len":sample["grid_len"],
            "set_id":sample["set_id"],
            "kernel":sample["kernel_name"],
            "kernel_radius":sample["kernel_radius"],
            "particle_loss":float(terms[0]),
            "grid_velocity_loss":float(terms[1]),
            "grid_density_loss":float(terms[2]),
            "unweighted_total":float(total_loss.numpy()[0]),
            "p2g_neighbor_max":sample["p2g_stats"]["maximum"],
            "p2g_neighbor_avg":sample["p2g_stats"]["average"],
            "p2g_neighbor_overflow":sample["p2g_stats"]["overflow"],
            "g2p_neighbor_max":sample["g2p_stats"]["maximum"],
            "g2p_neighbor_avg":sample["g2p_stats"]["average"],
            "g2p_neighbor_overflow":sample["g2p_stats"]["overflow"],
        })
    means=np.mean(np.stack(rows,axis=0),axis=0)
    safe_means=np.maximum(means,1.0e-12)
    target=float(np.exp(np.mean(np.log(safe_means))))
    weights=(target/safe_means).astype(np.float64)
    report={
        "sample_count":int(sample_count),
        "grid_len":None if grid_len is None else int(grid_len),
        "raw_loss_mean":{
            "particle":float(means[0]),
            "grid_velocity":float(means[1]),
            "grid_density":float(means[2]),
        },
        "target_weighted_scale":target,
        "loss_weights":{
            "particle":float(weights[0]),
            "grid_velocity":float(weights[1]),
            "grid_density":float(weights[2]),
        },
        "details":details,
        "elapsed_seconds":time.perf_counter()-start,
    }
    with open(LOSS_WEIGHT_REPORT_PATH,"w",encoding="utf-8") as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
        file.write("\n")
    print(json.dumps(report["raw_loss_mean"],ensure_ascii=False))
    print(json.dumps(report["loss_weights"],ensure_ascii=False))
    print(f"loss_weight_report={LOSS_WEIGHT_REPORT_PATH}")
    return report


def train_roundtrip(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    model=create_model(device,np.random.default_rng(seed+1))
    params=model.parameters()
    optimizer_state=create_optimizer_state(params,device)
    start=time.perf_counter()
    for epoch in range(1,int(max_epochs)+1):
        sample=create_sample(rng)
        warp_sample=to_warp_sample(sample,device)
        with wp.Tape() as tape:
            pred_particle,pred_grid=run_roundtrip(model,warp_sample)
            loss_terms,total_loss=compute_loss(
                pred_particle,pred_grid,warp_sample,loss_weights,device
            )
        tape.backward(loss=total_loss)
        lr=LR_INITIAL
        if epoch>LR_SWITCH_EPOCH:
            lr=LR_AFTER_SWITCH
        adamw_step(params,optimizer_state,lr,epoch,device)
        terms=loss_terms.numpy()
        total=float(total_loss.numpy()[0])
        tape.zero()
        if epoch==1 or epoch%LOG_INTERVAL==0:
            elapsed=time.perf_counter()-start
            print(
                f"epoch={epoch},lr={lr:.1e},total={total:.6e},"
                f"Lp={float(terms[0]):.6e},Lu={float(terms[1]):.6e},"
                f"Lrho={float(terms[2]):.6e},N={sample['grid_len']},"
                f"kernel={sample['kernel_name']}_R{sample['kernel_radius']:.1f},"
                f"elapsed={elapsed:.1f}s"
            )
        if epoch%int(save_interval)==0:
            path=save_checkpoint(model,epoch,loss_weights)
            print(f"checkpoint={path}")
    if int(max_epochs)>=int(save_interval):
        final_path=save_checkpoint(
            model,int(max_epochs),loss_weights,
            os.path.join(CHECKPOINT_DIR,"model_latest.npz"),
        )
        print(f"latest_checkpoint={final_path}")
    return model


def train_rollout(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE,minibatch_size=MINIBATCH_SIZE):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    manifest=load_ground_truth_manifest()
    entries=available_ground_truth_entries(manifest)
    model=create_model(device,np.random.default_rng(seed+1))
    params=model.parameters()
    optimizer_state=create_optimizer_state(params,device)
    start=time.perf_counter()
    for epoch in range(1,int(max_epochs)+1):
        rollout_steps=rollout_steps_for_epoch(epoch)
        batch_count=int(minibatch_size)
        if batch_count<=0:
            raise ValueError("minibatch_size must be positive")
        scaled_loss_weights=(
            float(loss_weights[0])/float(batch_count),
            float(loss_weights[1]),
            float(loss_weights[2]),
        )
        batch_records=[]
        batch_incoming_grads={}
        with wp.Tape() as tape:
            for batch_index in range(batch_count):
                sample_np=load_ground_truth_sample(rng,entries)
                sample,teacher_face_u_steps,teacher_face_v_steps,teacher_grid_targets=(
                    to_warp_ground_truth_sample(sample_np,device)
                )
                loss_terms,total_loss,incoming_grads,_,_=run_rollout_training_step(
                    model,sample,teacher_face_u_steps,teacher_face_v_steps,
                    teacher_grid_targets,scaled_loss_weights,device,rollout_steps
                )
                batch_incoming_grads.update(incoming_grads)
                batch_records.append((sample_np,loss_terms,total_loss))
        tape.backward(grads=batch_incoming_grads)
        lr=LR_INITIAL
        if epoch>LR_SWITCH_EPOCH:
            lr=LR_AFTER_SWITCH
        adamw_step(params,optimizer_state,lr,epoch,device)
        terms=np.zeros(3,dtype=np.float64)
        total=0.0
        batch_summary=[]
        for sample_np,loss_terms,total_loss in batch_records:
            sample_terms=loss_terms.numpy().astype(np.float64)
            terms+=sample_terms
            total+=float(total_loss.numpy()[0])
            batch_summary.append(
                f"{sample_np['grid_len']}:{sample_np['sample_id']}"
            )
        terms=terms/float(batch_count)
        tape.zero()
        if epoch==1 or epoch%LOG_INTERVAL==0:
            elapsed=time.perf_counter()-start
            print(
                f"epoch={epoch},lr={lr:.1e},total={total:.6e},"
                f"Lp={float(terms[0]):.6e},Lu={float(terms[1]):.6e},"
                f"Lrho={float(terms[2]):.6e},steps={rollout_steps},"
                f"minibatch={batch_count},samples={';'.join(batch_summary)},"
                f"elapsed={elapsed:.1f}s"
            )
        if epoch%int(save_interval)==0:
            path=save_checkpoint(model,epoch,loss_weights)
            print(f"checkpoint={path}")
    if int(max_epochs)>=int(save_interval):
        final_path=save_checkpoint(
            model,int(max_epochs),loss_weights,
            os.path.join(CHECKPOINT_DIR,"model_latest.npz"),
        )
        print(f"latest_checkpoint={final_path}")
    return model


def train(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE,minibatch_size=MINIBATCH_SIZE):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    model=create_model(device,np.random.default_rng(seed+1))
    params=model.parameters()
    optimizer_state=create_optimizer_state(params,device)
    start=time.perf_counter()
    for epoch in range(1,int(max_epochs)+1):
        batch_count=int(minibatch_size)
        if batch_count<=0:
            raise ValueError("minibatch_size must be positive")
        scaled_loss_weights=(
            float(loss_weights[0])/float(batch_count),
            float(loss_weights[1]),
            float(loss_weights[2]),
        )
        sample_np=create_one_step_batch_sample(rng,batch_count)
        sample=to_warp_one_step_batch_sample(sample_np,device)
        with wp.Tape() as tape:
            pred_particle,pred_grid=run_one_step_batch(model,sample)
            loss_terms,total_loss=compute_one_step_loss(
                pred_particle,pred_grid,sample,scaled_loss_weights,device
            )
        tape.backward(loss=total_loss)
        lr=LR_INITIAL
        if epoch>LR_SWITCH_EPOCH:
            lr=LR_AFTER_SWITCH
        adamw_step(params,optimizer_state,lr,epoch,device)
        raw_terms=loss_terms.numpy().astype(np.float64)
        terms=np.asarray(
            [
                raw_terms[0]/float(batch_count),
                raw_terms[1],
                raw_terms[2],
            ],
            dtype=np.float64,
        )
        total=float(total_loss.numpy()[0])
        batch_summary=[
            f"{sample_np['grid_len']}:{set_id}"
            for set_id in sample_np["set_ids"]
        ]
        tape.zero()
        if epoch==1 or epoch%LOG_INTERVAL==0:
            elapsed=time.perf_counter()-start
            print(
                f"epoch={epoch},lr={lr:.1e},total={total:.6e},"
                f"Lp={float(terms[0]):.6e},Lu={float(terms[1]):.6e},"
                f"Lrho={float(terms[2]):.6e},steps=1,minibatch={batch_count},"
                f"samples={';'.join(batch_summary)},elapsed={elapsed:.1f}s"
            )
        if epoch%int(save_interval)==0:
            path=save_checkpoint(model,epoch,loss_weights)
            print(f"checkpoint={path}")
    if int(max_epochs)>=int(save_interval):
        final_path=save_checkpoint(
            model,int(max_epochs),loss_weights,
            os.path.join(CHECKPOINT_DIR,"model_latest.npz"),
        )
        print(f"latest_checkpoint={final_path}")
    return model


if __name__=="__main__":
    train()
