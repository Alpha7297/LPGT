import json
import math
import os
import sys
import time

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
WARP_CACHE_DIR=os.path.join(ROOT,"outputs","warp_cache")
os.environ.setdefault("WARP_CACHE_PATH",WARP_CACHE_DIR)

import warp as wp


if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
try:
    wp.config.kernel_cache_dir=WARP_CACHE_DIR
except AttributeError:
    pass

from random_points.generate import SET_COUNT,load_point_sets
from model.kernel import AttentionTransferModel


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","phase2")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
RESUME_CHECKPOINT=None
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
LOSS_WEIGHTS=(1.0,1.0)
UNIFORM_VELOCITY_AMPLITUDE=0.25
FOURIER_MODE_COUNT_LOW=4
FOURIER_MODE_COUNT_HIGH=4
FOURIER_NORMALIZATION_GRID=128
KERNEL_RADIUS_H=1.5
P2G_MAX_CONTEXT=192
G2P_MAX_CONTEXT=64
MAX_CELL_PARTICLES=64
TRANSFER_KERNELS=(
    ("biweight",KERNEL_RADIUS_H),
    ("tent",KERNEL_RADIUS_H),
    ("quadratic_bspline",KERNEL_RADIUS_H),
    ("epanechnikov",KERNEL_RADIUS_H),
)
KERNEL_KIND_BY_NAME={
    "tent":0,
    "epanechnikov":1,
    "biweight":2,
    "quadratic_bspline":3,
}


@wp.kernel
def particle_loss_kernel(
    pred:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    loss_terms:wp.array(dtype=float),
    particle_count:int,
):
    particle=wp.tid()
    scale=1.0/float(particle_count)
    dx=pred[particle,0]-target[particle,0]
    dy=pred[particle,1]-target[particle,1]
    wp.atomic_add(loss_terms,0,scale*(dx*dx+dy*dy))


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
def total_loss_kernel(
    loss_terms:wp.array(dtype=float),
    total_loss:wp.array(dtype=float),
    weight_particle:float,
    weight_grid_velocity:float,
):
    total_loss[0]=weight_particle*loss_terms[0]+weight_grid_velocity*loss_terms[1]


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
    grad_clip:float,
    bias_correction1:float,
    bias_correction2:float,
):
    i=wp.tid()
    g=wp.clamp(grad[i],-grad_clip,grad_clip)
    first_moment[i]=beta1*first_moment[i]+(1.0-beta1)*g
    second_moment[i]=beta2*second_moment[i]+(1.0-beta2)*g*g
    m_hat=first_moment[i]/bias_correction1
    v_hat=second_moment[i]/bias_correction2
    param[i]=param[i]-lr*(m_hat/(wp.sqrt(v_hat)+eps)+weight_decay*param[i])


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
    grad_clip:float,
    bias_correction1:float,
    bias_correction2:float,
    width:int,
):
    tid=wp.tid()
    row=tid//width
    col=tid-row*width
    g=wp.clamp(grad[row,col],-grad_clip,grad_clip)
    first_moment[row,col]=beta1*first_moment[row,col]+(1.0-beta1)*g
    second_moment[row,col]=beta2*second_moment[row,col]+(1.0-beta2)*g*g
    m_hat=first_moment[row,col]/bias_correction1
    v_hat=second_moment[row,col]/bias_correction2
    param[row,col]=param[row,col]-lr*(m_hat/(wp.sqrt(v_hat)+eps)+weight_decay*param[row,col])


@wp.func
def transfer_periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def transfer_grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def transfer_kernel_1d(value:float,radius:float,kernel_kind:int):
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
def transfer_kernel_weight(dx:float,dy:float,radius:float,kernel_kind:int):
    return (
        transfer_kernel_1d(dx,radius,kernel_kind)*
        transfer_kernel_1d(dy,radius,kernel_kind)
    )


@wp.func
def transfer_pic_face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)
    return float(gx)+0.5


@wp.func
def transfer_pic_face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)


@wp.func
def transfer_attention_face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)+1.0
    return float(gx)+0.5


@wp.func
def transfer_attention_face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)+1.0


@wp.kernel
def build_particle_cell_table_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    cell_overflow:wp.array(dtype=int),
    particle_count:int,
    grid_len:int,
    max_cell_particles:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        x=int(wp.floor(point[0]*float(grid_len)))%grid_len
        y=int(wp.floor(point[1]*float(grid_len)))%grid_len
        cell=transfer_grid_id(x,y,grid_len)
        slot=wp.atomic_add(cell_counts,cell,1)
        if slot<max_cell_particles:
            cell_particles[cell,slot]=particle
        else:
            wp.atomic_add(cell_overflow,0,1)


@wp.kernel
def clear_neighbor_indices_kernel(
    neighbor_indices:wp.array2d(dtype=int),
    max_context:int,
):
    tid=wp.tid()
    row=tid//max_context
    col=tid-row*max_context
    neighbor_indices[row,col]=-1


@wp.kernel
def pic_g2p_component_transfer_kernel(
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
        point_x=point[0]*float(grid_len)
        point_y=point[1]*float(grid_len)
        base_x=int(wp.floor(point_x))
        base_y=int(wp.floor(point_y-0.5))
        if component==1:
            base_x=int(wp.floor(point_x-0.5))
            base_y=int(wp.floor(point_y))
        search=int(wp.ceil(radius))
        numerator=float(0.0)
        denominator=float(0.0)
        for oy in range(-search,search+1):
            gy=(base_y+oy)%grid_len
            center_y=transfer_pic_face_center_y(gy,component)/float(grid_len)
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=transfer_pic_face_center_x(gx,component)/float(grid_len)
                dx=transfer_periodic_delta(center_x,point[0])*float(grid_len)
                dy=transfer_periodic_delta(center_y,point[1])*float(grid_len)
                weight=transfer_kernel_weight(dx,dy,radius,kernel_kind)
                if weight>0.0:
                    face=transfer_grid_id(gx,gy,grid_len)
                    numerator+=weight*face_values[face]
                    denominator+=weight
        if denominator>1.0e-12:
            particle_velocity[particle,component]=numerator/denominator
        else:
            particle_velocity[particle,component]=0.0


@wp.kernel
def pic_p2g_component_transfer_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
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
    center_x=transfer_pic_face_center_x(gx,component)/float(grid_len)
    center_y=transfer_pic_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=transfer_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=transfer_periodic_delta(point[0],center_x)*float(grid_len)
                    dy=transfer_periodic_delta(point[1],center_y)*float(grid_len)
                    weight=transfer_kernel_weight(dx,dy,radius,kernel_kind)
                    if weight>0.0:
                        numerator+=weight*particle_velocity[particle,component]
                        denominator+=weight
    if denominator>1.0e-12:
        face_values[face]=numerator/denominator
    else:
        face_values[face]=0.0


@wp.kernel
def build_p2g_face_neighbor_indices_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    neighbor_indices:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    radius_h:float,
    max_cell_particles:int,
    component:int,
):
    grid=wp.tid()
    gx=grid%grid_len
    gy=grid//grid_len
    h=1.0/float(grid_len)
    center_x=transfer_attention_face_center_x(gx,component)*h
    center_y=transfer_attention_face_center_y(gy,component)*h
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius_h))
    radius2=radius_h*radius_h
    count=int(0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=transfer_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=transfer_periodic_delta(point[0],center_x)/h
                    dy=transfer_periodic_delta(point[1],center_y)/h
                    if dx*dx+dy*dy<radius2:
                        if count<max_context:
                            neighbor_indices[grid,count]=particle
                        count+=1


@wp.kernel
def build_g2p_neighbor_indices_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    neighbor_indices:wp.array2d(dtype=int),
    particle_count:int,
    grid_len:int,
    max_context:int,
    radius_h:float,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        h=1.0/float(grid_len)
        base_x=int(wp.floor(point[0]*float(grid_len)))%grid_len
        base_y=int(wp.floor(point[1]*float(grid_len)))%grid_len
        search=int(wp.ceil(radius_h))
        radius2=radius_h*radius_h
        count=int(0)
        for oy in range(-search,search+1):
            gy=(base_y+oy)%grid_len
            center_y=(float(gy)+0.5)*h
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=(float(gx)+0.5)*h
                dx=transfer_periodic_delta(center_x,point[0])/h
                dy=transfer_periodic_delta(center_y,point[1])/h
                if dx*dx+dy*dy<radius2:
                    if count<max_context:
                        neighbor_indices[particle,count]=transfer_grid_id(
                            gx,gy,grid_len
                        )
                    count+=1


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


def make_grid_target(face_u,face_v,grid_len):
    face_u_grid=np.asarray(face_u,dtype=np.float32).reshape(grid_len,grid_len)
    face_v_grid=np.asarray(face_v,dtype=np.float32).reshape(grid_len,grid_len)
    target=np.empty((grid_len*grid_len,2),dtype=np.float32)
    target[:,0]=np.roll(face_u_grid,-1,axis=1).reshape(-1)
    target[:,1]=np.roll(face_v_grid,-1,axis=0).reshape(-1)
    return target


class TransferCellTable:
    def __init__(self,device,grid_count):
        self.device=wp.get_device(device)
        self.grid_count=int(grid_count)
        self.cell_counts=wp.zeros(self.grid_count,dtype=int,device=self.device)
        self.cell_particles=wp.empty(
            (self.grid_count,MAX_CELL_PARTICLES),
            dtype=int,
            device=self.device,
        )
        self.cell_overflow=wp.zeros(1,dtype=int,device=self.device)

    def rebuild(self,particle_pos,particle_count,grid_len):
        self.cell_counts.zero_()
        self.cell_overflow.zero_()
        wp.launch(
            build_particle_cell_table_kernel,
            dim=int(particle_count),
            inputs=[
                particle_pos,self.cell_counts,self.cell_particles,
                self.cell_overflow,int(particle_count),int(grid_len),
                MAX_CELL_PARTICLES,
            ],
            device=self.device,
        )


def build_warp_transfer_state(sample,device):
    grid_len=int(sample["grid_len"])
    grid_count=int(sample["grid_count"])
    particle_count=int(sample["particle_count"])
    kernel_kind=KERNEL_KIND_BY_NAME[sample["kernel_name"]]
    kernel_radius=float(sample["kernel_radius"])
    particle_pos=wp.array(sample["points"],dtype=wp.vec2,device=device)
    particle_target=wp.array(sample["particle_velocity_exact"],dtype=float,device=device)
    face_u=wp.array(sample["face_u"],dtype=float,device=device)
    face_v=wp.array(sample["face_v"],dtype=float,device=device)
    particle_velocity0=wp.empty(
        (particle_count,2),dtype=float,device=device,requires_grad=False
    )
    wp.launch(
        pic_g2p_component_transfer_kernel,
        dim=particle_count,
        inputs=[
            particle_pos,face_u,particle_velocity0,particle_count,grid_len,0,
            kernel_radius,int(kernel_kind),
        ],
        device=device,
    )
    wp.launch(
        pic_g2p_component_transfer_kernel,
        dim=particle_count,
        inputs=[
            particle_pos,face_v,particle_velocity0,particle_count,grid_len,1,
            kernel_radius,int(kernel_kind),
        ],
        device=device,
    )
    cell_table=TransferCellTable(device,grid_count)
    cell_table.rebuild(particle_pos,particle_count,grid_len)
    p2g_face_u=wp.empty(grid_count,dtype=float,device=device,requires_grad=False)
    p2g_face_v=wp.empty(grid_count,dtype=float,device=device,requires_grad=False)
    wp.launch(
        pic_p2g_component_transfer_kernel,
        dim=grid_count,
        inputs=[
            particle_pos,particle_target,cell_table.cell_counts,
            cell_table.cell_particles,p2g_face_u,grid_len,0,kernel_radius,
            int(kernel_kind),MAX_CELL_PARTICLES,
        ],
        device=device,
    )
    wp.launch(
        pic_p2g_component_transfer_kernel,
        dim=grid_count,
        inputs=[
            particle_pos,particle_target,cell_table.cell_counts,
            cell_table.cell_particles,p2g_face_v,grid_len,1,kernel_radius,
            int(kernel_kind),MAX_CELL_PARTICLES,
        ],
        device=device,
    )
    p2g_x_neighbors=wp.empty(
        (grid_count,P2G_MAX_CONTEXT),dtype=int,device=device
    )
    p2g_y_neighbors=wp.empty(
        (grid_count,P2G_MAX_CONTEXT),dtype=int,device=device
    )
    g2p_neighbors=wp.empty(
        (particle_count,G2P_MAX_CONTEXT),dtype=int,device=device
    )
    wp.launch(
        clear_neighbor_indices_kernel,
        dim=grid_count*P2G_MAX_CONTEXT,
        inputs=[p2g_x_neighbors,P2G_MAX_CONTEXT],
        device=device,
    )
    wp.launch(
        clear_neighbor_indices_kernel,
        dim=grid_count*P2G_MAX_CONTEXT,
        inputs=[p2g_y_neighbors,P2G_MAX_CONTEXT],
        device=device,
    )
    wp.launch(
        clear_neighbor_indices_kernel,
        dim=particle_count*G2P_MAX_CONTEXT,
        inputs=[g2p_neighbors,G2P_MAX_CONTEXT],
        device=device,
    )
    wp.launch(
        build_p2g_face_neighbor_indices_kernel,
        dim=grid_count,
        inputs=[
            particle_pos,cell_table.cell_counts,cell_table.cell_particles,
            p2g_x_neighbors,grid_len,P2G_MAX_CONTEXT,kernel_radius,
            MAX_CELL_PARTICLES,0,
        ],
        device=device,
    )
    wp.launch(
        build_p2g_face_neighbor_indices_kernel,
        dim=grid_count,
        inputs=[
            particle_pos,cell_table.cell_counts,cell_table.cell_particles,
            p2g_y_neighbors,grid_len,P2G_MAX_CONTEXT,kernel_radius,
            MAX_CELL_PARTICLES,1,
        ],
        device=device,
    )
    wp.launch(
        build_g2p_neighbor_indices_kernel,
        dim=particle_count,
        inputs=[
            particle_pos,g2p_neighbors,particle_count,grid_len,G2P_MAX_CONTEXT,
            kernel_radius,
        ],
        device=device,
    )
    return {
        "particle_pos0":particle_pos,
        "particle_velocity_exact":particle_target,
        "particle_velocity0":particle_velocity0,
        "face_u0":face_u,
        "face_v0":face_v,
        "p2g_face_u0":p2g_face_u,
        "p2g_face_v0":p2g_face_v,
        "p2g_x_neighbors":p2g_x_neighbors,
        "p2g_y_neighbors":p2g_y_neighbors,
        "g2p_neighbors":g2p_neighbors,
        "transfer_cell_table":cell_table,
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
    if kernel_choice is None:
        kernel_index=int(rng.integers(0,len(TRANSFER_KERNELS)))
        kernel_name,kernel_radius=TRANSFER_KERNELS[kernel_index]
    else:
        kernel_name,kernel_radius=kernel_choice
    field=sample_velocity_field(rng)
    face_u,face_v=sample_staggered_faces(field,grid_len)
    particle_velocity_exact=evaluate_velocity(field,points.astype(np.float64))
    grid_target=make_grid_target(face_u,face_v,grid_len)
    return {
        "grid_len":grid_len,
        "grid_count":grid_len*grid_len,
        "particle_count":points.shape[0],
        "set_id":set_id,
        "translation":translation.astype(np.float32),
        "kernel_name":kernel_name,
        "kernel_radius":float(kernel_radius),
        "points":points,
        "particle_velocity_exact":particle_velocity_exact,
        "face_u":face_u,
        "face_v":face_v,
        "grid_target":grid_target,
    }


def to_warp_one_step_sample(sample,device):
    transfer_state=build_warp_transfer_state(sample,device)
    warp_sample={
        "grid_len":int(sample["grid_len"]),
        "grid_count":int(sample["grid_count"]),
        "particle_count":int(sample["particle_count"]),
        "kernel_name":sample["kernel_name"],
        "kernel_radius":float(sample["kernel_radius"]),
        "grid_target":wp.array(sample["grid_target"],dtype=float,device=device),
        "particle_target":transfer_state["particle_velocity_exact"],
    }
    warp_sample.update(transfer_state)
    return warp_sample


def create_model(device=DEVICE,rng=None):
    if rng is None:
        rng=np.random.default_rng(SEED+1)
    return AttentionTransferModel(device,rng=rng)


def run_one_step(model,sample):
    pred_particle=model.g2p_with_neighbors(
        sample["particle_pos0"],
        sample["particle_velocity0"],
        sample["face_u0"],
        sample["face_v0"],
        sample["g2p_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        G2P_MAX_CONTEXT,
    )
    pred_grid=model.p2g_with_neighbors(
        sample["particle_pos0"],
        sample["particle_velocity_exact"],
        sample["p2g_face_u0"],
        sample["p2g_face_v0"],
        sample["p2g_x_neighbors"],
        sample["p2g_y_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        P2G_MAX_CONTEXT,
    )
    return pred_particle,pred_grid


def compute_one_step_loss(pred_particle,pred_grid,sample,loss_weights,device):
    loss_terms=wp.zeros(2,dtype=float,device=device,requires_grad=True)
    total_loss=wp.zeros(1,dtype=float,device=device,requires_grad=True)
    wp.launch(
        particle_loss_kernel,
        dim=sample["particle_count"],
        inputs=[
            pred_particle,sample["particle_target"],loss_terms,
            sample["particle_count"],
        ],
        device=device,
    )
    wp.launch(
        grid_velocity_loss_kernel,
        dim=sample["grid_count"],
        inputs=[pred_grid,sample["grid_target"],loss_terms,sample["grid_count"]],
        device=device,
    )
    wp.launch(
        total_loss_kernel,
        dim=1,
        inputs=[
            loss_terms,total_loss,float(loss_weights[0]),float(loss_weights[1]),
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
    arrays["phase"]=np.asarray(["phase2_velocity_face_attention"])
    arrays["architecture"]=np.asarray(
        [4,4,1,16,32,1,16,16,2,8,8,2,2],
        dtype=np.int32,
    )
    np.savez(path,**arrays)
    return path


def load_checkpoint(model,path):
    data=np.load(path)
    params=model.parameters()
    for index,param in enumerate(params):
        key=f"param_{index:03d}"
        if key not in data:
            raise KeyError(f"Missing {key} in {path}")
        value=data[key]
        if tuple(value.shape)!=tuple(param.shape):
            raise ValueError(
                f"Shape mismatch for {key}: checkpoint={value.shape},model={param.shape}"
            )
        param.assign(value)
    if "epoch" not in data:
        return 0
    return int(np.asarray(data["epoch"]).reshape(-1)[0])


def train(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE,resume_checkpoint=RESUME_CHECKPOINT):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    model=create_model(device,np.random.default_rng(seed+1))
    start_epoch=0
    if resume_checkpoint is not None:
        start_epoch=load_checkpoint(model,resume_checkpoint)
        print(f"resume_checkpoint={resume_checkpoint},start_epoch={start_epoch}")
    target_epoch=int(max_epochs)
    if start_epoch>=target_epoch:
        print(f"resume_checkpoint={resume_checkpoint},target_epoch={target_epoch},no_training_steps=1")
        return model
    params=model.parameters()
    optimizer_state=create_optimizer_state(params,device)
    start=time.perf_counter()
    for epoch in range(start_epoch+1,target_epoch+1):
        sample_np=create_one_step_sample(rng)
        sample=to_warp_one_step_sample(sample_np,device)
        with wp.Tape() as tape:
            pred_particle,pred_grid=run_one_step(model,sample)
            loss_terms,total_loss=compute_one_step_loss(
                pred_particle,pred_grid,sample,loss_weights,device
            )
        tape.backward(loss=total_loss)
        lr=LR_INITIAL
        if epoch>LR_SWITCH_EPOCH:
            lr=LR_AFTER_SWITCH
        adamw_step(params,optimizer_state,lr,epoch,device)
        terms=loss_terms.numpy().astype(np.float64)
        total=float(total_loss.numpy()[0])
        tape.zero()
        if epoch==start_epoch+1 or epoch%LOG_INTERVAL==0:
            elapsed=time.perf_counter()-start
            print(
                f"epoch={epoch},lr={lr:.1e},total={total:.6e},"
                f"Lp={float(terms[0]):.6e},Lu={float(terms[1]):.6e},"
                f"N={sample_np['grid_len']},sample={sample_np['set_id']},"
                f"kernel={sample_np['kernel_name']}_R{sample_np['kernel_radius']:.1f},"
                f"elapsed={elapsed:.1f}s"
            )
        if epoch%int(save_interval)==0:
            path=save_checkpoint(model,epoch,loss_weights)
            print(f"checkpoint={path}")
    if target_epoch>=int(save_interval):
        final_path=save_checkpoint(
            model,target_epoch,loss_weights,
            os.path.join(CHECKPOINT_DIR,"model_latest.npz"),
        )
        print(f"latest_checkpoint={final_path}")
    return model


if __name__=="__main__":
    train()
