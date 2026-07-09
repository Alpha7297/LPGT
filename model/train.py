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


def kernel_tent(value,radius):
    absolute=np.abs(value)
    return np.where(absolute<radius,(1.0-absolute/radius)/radius,0.0)


def kernel_epanechnikov(value,radius):
    absolute=np.abs(value)
    normalized=value/radius
    return np.where(absolute<radius,0.75*(1.0-normalized*normalized)/radius,0.0)


def kernel_biweight(value,radius):
    absolute=np.abs(value)
    normalized=value/radius
    base=1.0-normalized*normalized
    return np.where(absolute<radius,(15.0/16.0)*base*base/radius,0.0)


def kernel_quadratic_bspline(value,radius):
    scaled=1.5*value/radius
    absolute=np.abs(scaled)
    result=np.zeros_like(np.asarray(value,dtype=np.float64),dtype=np.float64)
    center=absolute<0.5
    shoulder=(absolute>=0.5)&(absolute<1.5)
    result[center]=0.75-scaled[center]*scaled[center]
    result[shoulder]=0.5*(1.5-absolute[shoulder])*(1.5-absolute[shoulder])
    return 1.5*result/radius


KERNELS={
    "tent":kernel_tent,
    "epanechnikov":kernel_epanechnikov,
    "biweight":kernel_biweight,
    "quadratic_bspline":kernel_quadratic_bspline,
}


def periodic_delta(value):
    return value-np.rint(value)


def grid_id(x,y,grid_len):
    return (int(y)%int(grid_len))*int(grid_len)+(int(x)%int(grid_len))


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


def build_cell_lists(points,grid_len):
    cell_x=np.floor(points[:,0]*float(grid_len)).astype(np.int64)%grid_len
    cell_y=np.floor(points[:,1]*float(grid_len)).astype(np.int64)%grid_len
    lists=[[] for _ in range(grid_len*grid_len)]
    for particle in range(points.shape[0]):
        lists[int(cell_y[particle])*grid_len+int(cell_x[particle])].append(particle)
    return lists


def build_p2g_face_neighbor_indices(points,grid_len,radius_h,max_context,component):
    cell_lists=build_cell_lists(points,grid_len)
    grid_count=grid_len*grid_len
    neighbors=np.full((grid_count,max_context),-1,dtype=np.int32)
    search=2
    radius2=radius_h*radius_h
    total=0
    maximum=0
    overflow=0
    for gy in range(grid_len):
        for gx in range(grid_len):
            if int(component)==0:
                center_x=(float(gx)+1.0)/float(grid_len)
                center_y=(float(gy)+0.5)/float(grid_len)
            else:
                center_x=(float(gx)+0.5)/float(grid_len)
                center_y=(float(gy)+1.0)/float(grid_len)
            base_x=int(np.floor(center_x*float(grid_len)))%grid_len
            base_y=int(np.floor(center_y*float(grid_len)))%grid_len
            grid=gy*grid_len+gx
            found=[]
            for oy in range(-search,search+1):
                cy=(base_y+oy)%grid_len
                for ox in range(-search,search+1):
                    cx=(base_x+ox)%grid_len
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
    search=2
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


def kernel_g2p_numpy(points,face_u,face_v,grid_len,kernel_name,radius):
    kernel=KERNELS[kernel_name]
    particle_count=points.shape[0]
    velocity=np.zeros((particle_count,2),dtype=np.float64)
    point_h=points.astype(np.float64)*float(grid_len)
    search=int(np.ceil(radius))
    for component,face_values in ((0,face_u),(1,face_v)):
        if component==0:
            base_x=np.floor(point_h[:,0]).astype(np.int64)
            base_y=np.floor(point_h[:,1]-0.5).astype(np.int64)
        else:
            base_x=np.floor(point_h[:,0]-0.5).astype(np.int64)
            base_y=np.floor(point_h[:,1]).astype(np.int64)
        numerator=np.zeros(particle_count,dtype=np.float64)
        denominator=np.zeros(particle_count,dtype=np.float64)
        for offset_y in range(-search,search+1):
            gy=(base_y+offset_y)%grid_len
            if component==0:
                center_y=(gy.astype(np.float64)+0.5)/float(grid_len)
            else:
                center_y=gy.astype(np.float64)/float(grid_len)
            dy=periodic_delta(center_y-points[:,1])*float(grid_len)
            wy=kernel(dy,radius)
            if not np.any(wy):
                continue
            for offset_x in range(-search,search+1):
                gx=(base_x+offset_x)%grid_len
                if component==0:
                    center_x=gx.astype(np.float64)/float(grid_len)
                else:
                    center_x=(gx.astype(np.float64)+0.5)/float(grid_len)
                dx=periodic_delta(center_x-points[:,0])*float(grid_len)
                weight=kernel(dx,radius)*wy
                valid=weight>0.0
                if not np.any(valid):
                    continue
                face_id=gy[valid]*grid_len+gx[valid]
                numerator[valid]+=weight[valid]*face_values[face_id]
                denominator[valid]+=weight[valid]
        valid=denominator>1.0e-12
        velocity[valid,component]=numerator[valid]/denominator[valid]
    return velocity.astype(np.float32)


def kernel_p2g_numpy(points,particle_velocity,grid_len,kernel_name,radius):
    kernel=KERNELS[kernel_name]
    cell_lists=build_cell_lists(points,grid_len)
    search=int(np.ceil(radius))
    face_u=np.zeros(grid_len*grid_len,dtype=np.float64)
    face_v=np.zeros(grid_len*grid_len,dtype=np.float64)
    for component,face_values in ((0,face_u),(1,face_v)):
        for gy in range(grid_len):
            for gx in range(grid_len):
                if component==0:
                    center_x=float(gx)/float(grid_len)
                    center_y=(float(gy)+0.5)/float(grid_len)
                else:
                    center_x=(float(gx)+0.5)/float(grid_len)
                    center_y=float(gy)/float(grid_len)
                base_x=int(np.floor(center_x*float(grid_len)))%grid_len
                base_y=int(np.floor(center_y*float(grid_len)))%grid_len
                numerator=0.0
                denominator=0.0
                for oy in range(-search,search+1):
                    cy=(base_y+oy)%grid_len
                    for ox in range(-search,search+1):
                        cx=(base_x+ox)%grid_len
                        for particle in cell_lists[cy*grid_len+cx]:
                            dx=periodic_delta(float(points[particle,0])-center_x)*float(grid_len)
                            dy=periodic_delta(float(points[particle,1])-center_y)*float(grid_len)
                            weight=float(kernel(np.asarray([dx],dtype=np.float64),radius)[0])
                            weight*=float(kernel(np.asarray([dy],dtype=np.float64),radius)[0])
                            if weight>0.0:
                                numerator+=weight*float(particle_velocity[particle,component])
                                denominator+=weight
                if denominator>1.0e-12:
                    face_values[gy*grid_len+gx]=numerator/denominator
    return face_u.astype(np.float32),face_v.astype(np.float32)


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
    particle_velocity0=kernel_g2p_numpy(points,face_u,face_v,grid_len,kernel_name,kernel_radius)
    p2g_face_u,p2g_face_v=kernel_p2g_numpy(
        points,particle_velocity_exact,grid_len,kernel_name,kernel_radius
    )
    grid_target=make_grid_target(face_u,face_v,grid_len)
    p2g_x_neighbors,p2g_x_stats=build_p2g_face_neighbor_indices(
        points,grid_len,kernel_radius,P2G_MAX_CONTEXT,0
    )
    p2g_y_neighbors,p2g_y_stats=build_p2g_face_neighbor_indices(
        points,grid_len,kernel_radius,P2G_MAX_CONTEXT,1
    )
    g2p_neighbors,g2p_stats=build_g2p_neighbor_indices(
        points,grid_len,kernel_radius,G2P_MAX_CONTEXT
    )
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
        "particle_velocity0":particle_velocity0,
        "face_u":face_u,
        "face_v":face_v,
        "p2g_face_u":p2g_face_u,
        "p2g_face_v":p2g_face_v,
        "grid_target":grid_target,
        "p2g_x_neighbors":p2g_x_neighbors,
        "p2g_y_neighbors":p2g_y_neighbors,
        "g2p_neighbors":g2p_neighbors,
        "p2g_x_stats":p2g_x_stats,
        "p2g_y_stats":p2g_y_stats,
        "g2p_stats":g2p_stats,
    }


def to_warp_one_step_sample(sample,device):
    return {
        "grid_len":int(sample["grid_len"]),
        "grid_count":int(sample["grid_count"]),
        "particle_count":int(sample["particle_count"]),
        "kernel_name":sample["kernel_name"],
        "kernel_radius":float(sample["kernel_radius"]),
        "particle_pos0":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "particle_velocity_exact":wp.array(
            sample["particle_velocity_exact"],dtype=float,device=device
        ),
        "particle_velocity0":wp.array(sample["particle_velocity0"],dtype=float,device=device),
        "face_u0":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v0":wp.array(sample["face_v"],dtype=float,device=device),
        "p2g_face_u0":wp.array(sample["p2g_face_u"],dtype=float,device=device),
        "p2g_face_v0":wp.array(sample["p2g_face_v"],dtype=float,device=device),
        "grid_target":wp.array(sample["grid_target"],dtype=float,device=device),
        "particle_target":wp.array(
            sample["particle_velocity_exact"],dtype=float,device=device
        ),
        "p2g_x_neighbors":wp.array(sample["p2g_x_neighbors"],dtype=int,device=device),
        "p2g_y_neighbors":wp.array(sample["p2g_y_neighbors"],dtype=int,device=device),
        "g2p_neighbors":wp.array(sample["g2p_neighbors"],dtype=int,device=device),
    }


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


def train(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE):
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(seed)
    model=create_model(device,np.random.default_rng(seed+1))
    params=model.parameters()
    optimizer_state=create_optimizer_state(params,device)
    start=time.perf_counter()
    for epoch in range(1,int(max_epochs)+1):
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
        if epoch==1 or epoch%LOG_INTERVAL==0:
            elapsed=time.perf_counter()-start
            p2g_max=max(
                int(sample_np["p2g_x_stats"]["maximum"]),
                int(sample_np["p2g_y_stats"]["maximum"]),
            )
            print(
                f"epoch={epoch},lr={lr:.1e},total={total:.6e},"
                f"Lp={float(terms[0]):.6e},Lu={float(terms[1]):.6e},"
                f"N={sample_np['grid_len']},sample={sample_np['set_id']},"
                f"kernel={sample_np['kernel_name']}_R{sample_np['kernel_radius']:.1f},"
                f"p2g_max={p2g_max},g2p_max={sample_np['g2p_stats']['maximum']},"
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


if __name__=="__main__":
    train()
