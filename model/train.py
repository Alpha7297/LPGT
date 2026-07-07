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
OUTPUT_DIR=os.path.join(ROOT,"outputs","model")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
LOSS_WEIGHT_REPORT_PATH=os.path.join(OUTPUT_DIR,"loss_weights.json")
TRAIN_RESOLUTIONS=(40,48,56,64,72)
SEED=20260707
MAX_EPOCHS=50000
CHECKPOINT_INTERVAL=500
LOG_INTERVAL=50
LR_INITIAL=1.0e-3
LR_AFTER_SWITCH=1.0e-4
LR_SWITCH_EPOCH=5000
WEIGHT_DECAY=1.0e-5
ADAM_BETA1=0.9
ADAM_BETA2=0.999
ADAM_EPS=1.0e-8
GRADIENT_CLIP=1.0
LOSS_WEIGHTS=(1.0,1.0,1.0)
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


def train(max_epochs=MAX_EPOCHS,save_interval=CHECKPOINT_INTERVAL,loss_weights=LOSS_WEIGHTS,seed=SEED,device=DEVICE):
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
    final_path=save_checkpoint(
        model,int(max_epochs),loss_weights,
        os.path.join(CHECKPOINT_DIR,"model_latest.npz"),
    )
    print(f"latest_checkpoint={final_path}")
    return model


if __name__=="__main__":
    train()
