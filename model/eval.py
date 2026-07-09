import json
import math
import os
import sys
import time

import numpy as np
import warp as wp


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

from model import train


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","phase2","eval")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
EVAL_RESOLUTIONS=(40,44,48,52,56,60,64)
VELOCITY_TYPES=("iid","ood")
SAMPLES_PER_RESOLUTION=4
SEED=20260708
FIXED_KERNEL_NAME="biweight"
FIXED_KERNEL_RADIUS=train.KERNEL_RADIUS_H
IID_LOW_RANGE=(1.0,4.0)
IID_HIGH_RANGE=(5.0,16.0)
OOD_LOW_RANGE=(1.0,4.0)
OOD_HIGH_RANGE=(17.0,32.0)
APIC_FIT_LAMBDA=1.0e-6
POLYPIC_FIT_LAMBDA=1.0e-5
BASELINE_MODELS=("pic","apic","polypic")

Vec6=wp.types.vector(length=6,dtype=float)
Mat66=wp.types.matrix(shape=(6,6),dtype=float)


@wp.func
def baseline_periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def baseline_grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def baseline_kernel_1d(value:float,radius:float,kernel_kind:int):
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
def baseline_kernel_weight(dx:float,dy:float,radius:float,kernel_kind:int):
    return (
        baseline_kernel_1d(dx,radius,kernel_kind)*
        baseline_kernel_1d(dy,radius,kernel_kind)
    )


@wp.func
def baseline_face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)
    return float(gx)+0.5


@wp.func
def baseline_face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)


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
def poly_basis_value(index:int,dx:float,dy:float):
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
def baseline_grid_output_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_output[grid,0]=face_u[baseline_grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[baseline_grid_id(x,y+1,grid_len)]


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
    kernel_kind:int,
    fit_lambda:float,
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
            center_y=baseline_face_center_y(gy,component)/float(grid_len)
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=baseline_face_center_x(gx,component)/float(grid_len)
                dx=baseline_periodic_delta(center_x,point[0])
                dy=baseline_periodic_delta(center_y,point[1])
                weight=baseline_kernel_weight(
                    dx*float(grid_len),dy*float(grid_len),radius,kernel_kind
                )
                if weight>0.0:
                    value=face_values[baseline_grid_id(gx,gy,grid_len)]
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
    center_x=baseline_face_center_x(gx,component)/float(grid_len)
    center_y=baseline_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=baseline_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=baseline_periodic_delta(center_x,point[0])
                    dy=baseline_periodic_delta(center_y,point[1])
                    weight=baseline_kernel_weight(
                        dx*float(grid_len),dy*float(grid_len),radius,kernel_kind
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
    kernel_kind:int,
    fit_lambda:float,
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
        matrix=Mat66(0.0)
        rhs=Vec6(0.0)
        for oy in range(-search,search+1):
            gy=(base_y+oy)%grid_len
            center_y=baseline_face_center_y(gy,component)/float(grid_len)
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=baseline_face_center_x(gx,component)/float(grid_len)
                dx=baseline_periodic_delta(center_x,point[0])
                dy=baseline_periodic_delta(center_y,point[1])
                weight=baseline_kernel_weight(
                    dx*float(grid_len),dy*float(grid_len),radius,kernel_kind
                )
                if weight>0.0:
                    value=face_values[baseline_grid_id(gx,gy,grid_len)]
                    for i in range(6):
                        bi=poly_basis_value(i,dx,dy)
                        rhs[i]+=weight*bi*value
                        for j in range(6):
                            bj=poly_basis_value(j,dx,dy)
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
    particle_velocity:wp.array2d(dtype=float),
    affine:wp.array3d(dtype=float),
    hessian:wp.array4d(dtype=float),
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
    center_x=baseline_face_center_x(gx,component)/float(grid_len)
    center_y=baseline_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=baseline_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=baseline_periodic_delta(center_x,point[0])
                    dy=baseline_periodic_delta(center_y,point[1])
                    weight=baseline_kernel_weight(
                        dx*float(grid_len),dy*float(grid_len),radius,kernel_kind
                    )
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


def build_mode_table(min_radius,max_radius):
    modes=[]
    limit=int(math.ceil(max_radius))
    for ky in range(-limit,limit+1):
        for kx in range(-limit,limit+1):
            if kx==0 and ky==0:
                continue
            radius=math.sqrt(float(kx*kx+ky*ky))
            if radius>=min_radius and radius<=max_radius:
                modes.append((kx,ky,radius))
    return np.asarray(modes,dtype=np.float64)


IID_LOW_MODES=build_mode_table(*IID_LOW_RANGE)
IID_HIGH_MODES=build_mode_table(*IID_HIGH_RANGE)
OOD_LOW_MODES=build_mode_table(*OOD_LOW_RANGE)
OOD_HIGH_MODES=build_mode_table(*OOD_HIGH_RANGE)


def sample_velocity_field(rng,velocity_type):
    if velocity_type=="iid":
        low_modes=IID_LOW_MODES
        high_modes=IID_HIGH_MODES
    elif velocity_type=="ood":
        low_modes=OOD_LOW_MODES
        high_modes=OOD_HIGH_MODES
    else:
        raise ValueError(f"Unknown velocity_type {velocity_type}")
    low_indices=rng.choice(
        low_modes.shape[0],
        size=train.FOURIER_MODE_COUNT_LOW,
        replace=False,
    )
    high_indices=rng.choice(
        high_modes.shape[0],
        size=train.FOURIER_MODE_COUNT_HIGH,
        replace=False,
    )
    modes=np.concatenate((low_modes[low_indices],high_modes[high_indices]),axis=0)
    xi=rng.uniform(0.5,1.0,size=modes.shape[0])
    amplitude=xi/(2.0*np.pi*modes[:,2])
    phase=rng.uniform(0.0,2.0*np.pi,size=modes.shape[0])
    uniform=rng.uniform(
        -train.UNIFORM_VELOCITY_AMPLITUDE,
        train.UNIFORM_VELOCITY_AMPLITUDE,
        size=2,
    )
    field={
        "modes":modes,
        "amplitude":amplitude,
        "phase":phase,
        "uniform":uniform,
        "scale":1.0,
    }
    coord=(np.arange(train.FOURIER_NORMALIZATION_GRID,dtype=np.float64)+0.5)/float(train.FOURIER_NORMALIZATION_GRID)
    xx,yy=np.meshgrid(coord,coord,indexing="xy")
    probe=np.stack((xx.reshape(-1),yy.reshape(-1)),axis=-1)
    velocity=train.evaluate_velocity_raw(field,probe)
    rms=math.sqrt(float(np.mean(np.sum(velocity*velocity,axis=1))))
    field["scale"]=1.0/max(rms,1.0e-12)
    return field


def create_eval_sample(rng,grid_len,velocity_type):
    sample=train.create_one_step_sample(
        rng,grid_len=int(grid_len),kernel_choice=(FIXED_KERNEL_NAME,FIXED_KERNEL_RADIUS)
    )
    field=sample_velocity_field(rng,velocity_type)
    points=sample["points"]
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    particle_target=train.evaluate_velocity(field,points.astype(np.float64))
    grid_target=train.make_grid_target(face_u,face_v,grid_len)
    sample.update({
        "velocity_type":velocity_type,
        "kernel_name":FIXED_KERNEL_NAME,
        "kernel_radius":float(FIXED_KERNEL_RADIUS),
        "particle_velocity_exact":particle_target,
        "face_u":face_u,
        "face_v":face_v,
        "grid_target":grid_target,
    })
    return sample


def latest_attention_checkpoint_path():
    latest=os.path.join(train.CHECKPOINT_DIR,"model_latest.npz")
    if os.path.exists(latest):
        return latest
    raise FileNotFoundError(f"Missing latest checkpoint {latest}")


def load_attention_checkpoint(model,path):
    data=np.load(path)
    params=model.parameters()
    for index,param in enumerate(params):
        key=f"param_{index:03d}"
        if key not in data:
            raise KeyError(f"Missing {key} in {path}")
        param.assign(data[key])
    epoch=None
    if "epoch" in data:
        epoch=int(np.asarray(data["epoch"]).reshape(-1)[0])
    return epoch


def evaluate_attention(attention_model,sample,device):
    warp_sample=train.to_warp_one_step_sample(sample,device)
    pred_particle=attention_model.g2p_with_neighbors(
        warp_sample["particle_pos0"],
        warp_sample["particle_velocity0"],
        warp_sample["face_u0"],
        warp_sample["face_v0"],
        warp_sample["g2p_neighbors"],
        warp_sample["particle_count"],
        warp_sample["grid_count"],
        warp_sample["grid_len"],
        train.G2P_MAX_CONTEXT,
    )
    pred_grid=attention_model.p2g_with_neighbors(
        warp_sample["particle_pos0"],
        pred_particle,
        warp_sample["p2g_face_u0"],
        warp_sample["p2g_face_v0"],
        warp_sample["p2g_x_neighbors"],
        warp_sample["p2g_y_neighbors"],
        warp_sample["particle_count"],
        warp_sample["grid_count"],
        warp_sample["grid_len"],
        train.P2G_MAX_CONTEXT,
    )
    return pred_particle.numpy(),pred_grid.numpy()


def make_grid_output(face_u,face_v,grid_count,grid_len,device):
    grid_output=wp.empty((grid_count,2),dtype=float,device=device)
    wp.launch(
        baseline_grid_output_kernel,
        dim=grid_count,
        inputs=[face_u,face_v,grid_output,int(grid_len)],
        device=device,
    )
    return grid_output


def baseline_inputs(sample,device):
    return {
        "device":wp.get_device(device),
        "grid_len":int(sample["grid_len"]),
        "grid_count":int(sample["grid_count"]),
        "particle_count":int(sample["particle_count"]),
        "kernel_kind":train.KERNEL_KIND_BY_NAME[sample["kernel_name"]],
        "kernel_radius":float(sample["kernel_radius"]),
        "particle_pos":wp.array(sample["points"],dtype=wp.vec2,device=device),
        "face_u":wp.array(sample["face_u"],dtype=float,device=device),
        "face_v":wp.array(sample["face_v"],dtype=float,device=device),
    }


def run_pic_baseline(inputs):
    particle_velocity=wp.empty(
        (inputs["particle_count"],2),dtype=float,device=inputs["device"]
    )
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            train.pic_g2p_component_transfer_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,
                inputs["particle_count"],inputs["grid_len"],int(component),
                inputs["kernel_radius"],int(inputs["kernel_kind"]),
            ],
            device=inputs["device"],
        )
    cell_table=train.TransferCellTable(inputs["device"],inputs["grid_count"])
    cell_table.rebuild(
        inputs["particle_pos"],inputs["particle_count"],inputs["grid_len"]
    )
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            train.pic_p2g_component_transfer_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],particle_velocity,cell_table.cell_counts,
                cell_table.cell_particles,face_values,inputs["grid_len"],
                int(component),inputs["kernel_radius"],int(inputs["kernel_kind"]),
                train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return particle_velocity,grid_output,cell_table


def run_apic_baseline(inputs):
    particle_velocity=wp.empty(
        (inputs["particle_count"],2),dtype=float,device=inputs["device"]
    )
    affine=wp.empty(
        (inputs["particle_count"],2,2),dtype=float,device=inputs["device"]
    )
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            apic_g2p_component_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,affine,
                inputs["particle_count"],inputs["grid_len"],int(component),
                inputs["kernel_radius"],int(inputs["kernel_kind"]),APIC_FIT_LAMBDA,
            ],
            device=inputs["device"],
        )
    cell_table=train.TransferCellTable(inputs["device"],inputs["grid_count"])
    cell_table.rebuild(
        inputs["particle_pos"],inputs["particle_count"],inputs["grid_len"]
    )
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],particle_velocity,affine,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                inputs["grid_len"],int(component),inputs["kernel_radius"],
                int(inputs["kernel_kind"]),train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return particle_velocity,grid_output,cell_table


def run_polypic_baseline(inputs):
    particle_velocity=wp.empty(
        (inputs["particle_count"],2),dtype=float,device=inputs["device"]
    )
    affine=wp.empty(
        (inputs["particle_count"],2,2),dtype=float,device=inputs["device"]
    )
    hessian=wp.empty(
        (inputs["particle_count"],2,2,2),dtype=float,device=inputs["device"]
    )
    for component,face_values in ((0,inputs["face_u"]),(1,inputs["face_v"])):
        wp.launch(
            polypic_g2p_component_kernel,
            dim=inputs["particle_count"],
            inputs=[
                inputs["particle_pos"],face_values,particle_velocity,affine,
                hessian,inputs["particle_count"],inputs["grid_len"],
                int(component),inputs["kernel_radius"],int(inputs["kernel_kind"]),
                POLYPIC_FIT_LAMBDA,
            ],
            device=inputs["device"],
        )
    cell_table=train.TransferCellTable(inputs["device"],inputs["grid_count"])
    cell_table.rebuild(
        inputs["particle_pos"],inputs["particle_count"],inputs["grid_len"]
    )
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            polypic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],particle_velocity,affine,hessian,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                inputs["grid_len"],int(component),inputs["kernel_radius"],
                int(inputs["kernel_kind"]),train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return particle_velocity,grid_output,cell_table


def evaluate_baseline(model_name,sample,device):
    inputs=baseline_inputs(sample,device)
    if model_name=="pic":
        pred_particle,pred_grid,_=run_pic_baseline(inputs)
    elif model_name=="apic":
        pred_particle,pred_grid,_=run_apic_baseline(inputs)
    elif model_name=="polypic":
        pred_particle,pred_grid,_=run_polypic_baseline(inputs)
    else:
        raise ValueError(f"Unknown baseline model {model_name}")
    return pred_particle.numpy(),pred_grid.numpy()


def compute_metrics(pred_particle,pred_grid,sample):
    target_particle=np.asarray(sample["particle_velocity_exact"],dtype=np.float64)
    target_grid=np.asarray(sample["grid_target"],dtype=np.float64)
    particle_error=np.asarray(pred_particle,dtype=np.float64)-target_particle
    grid_error=np.asarray(pred_grid,dtype=np.float64)-target_grid
    particle_loss=float(np.mean(np.sum(particle_error*particle_error,axis=1)))
    grid_velocity_loss=float(np.mean(grid_error[:,0]*grid_error[:,0]+grid_error[:,1]*grid_error[:,1]))
    return {
        "particle_loss":particle_loss,
        "grid_velocity_loss":grid_velocity_loss,
        "particle_rmse":math.sqrt(max(particle_loss,0.0)),
        "grid_velocity_rmse":math.sqrt(max(grid_velocity_loss,0.0)),
        "total_loss":particle_loss+grid_velocity_loss,
    }


def aggregate_results(rows):
    groups={}
    for row in rows:
        key=(row["velocity_type"],row["grid_len"],row["model"])
        groups.setdefault(key,[]).append(row)
    aggregates=[]
    metric_keys=(
        "particle_loss","grid_velocity_loss",
        "particle_rmse","grid_velocity_rmse","total_loss"
    )
    def sort_key(item):
        velocity_type,grid_len,model_name=item[0]
        return (velocity_type,int(grid_len),model_name)
    for key,items in sorted(groups.items(),key=sort_key):
        velocity_type,grid_len,model_name=key
        aggregate={
            "velocity_type":velocity_type,
            "grid_len":grid_len,
            "model":model_name,
            "sample_count":len(items),
        }
        for metric_key in metric_keys:
            aggregate[metric_key]=float(np.mean([item[metric_key] for item in items]))
        aggregates.append(aggregate)
    return aggregates


def write_report(report):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    lines=[
        "# Phase2 Model Evaluation",
        "",
        f"checkpoint: `{report['checkpoint']['path']}`",
        f"checkpoint_epoch: `{report['checkpoint']['epoch']}`",
        f"transfer_kernel: `{FIXED_KERNEL_NAME}`,R/h={FIXED_KERNEL_RADIUS}",
        "model_ctor: `train.create_model(...)`",
        "attention_forward: `analytic grid -> kernel G2P baseline -> G2P attention -> kernel P2G baseline -> x/y face P2G attention`",
        "baselines: `PIC`, `APIC`, `PolyPIC`",
        "loss: `total=Lp+Lu`",
        f"resolutions: `{list(report['resolutions'])}`",
        f"velocity_types: `{list(report['velocity_types'])}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        "",
        "## Aggregates",
        "",
        "| velocity | N | model | Lp | Lu | total |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in report["aggregates"]:
        lines.append(
            f"| {row['velocity_type']} | {row['grid_len']} | {row['model']} | "
            f"{row['particle_loss']:.6e} | {row['grid_velocity_loss']:.6e} | "
            f"{row['total_loss']:.6e} |"
        )
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def evaluate(
    sample_count=SAMPLES_PER_RESOLUTION,
    resolutions=EVAL_RESOLUTIONS,
    velocity_types=VELOCITY_TYPES,
    checkpoint_path=None,
    device=DEVICE,
):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(SEED)
    if checkpoint_path is None:
        checkpoint_path=latest_attention_checkpoint_path()
    attention_model=train.create_model(device,np.random.default_rng(train.SEED+1))
    samples=[]
    for velocity_type in velocity_types:
        for grid_len in resolutions:
            for sample_index in range(int(sample_count)):
                sample=create_eval_sample(rng,int(grid_len),velocity_type)
                sample["sample_index"]=int(sample_index)
                samples.append(sample)
    rows=[]
    start=time.perf_counter()
    for model_name in BASELINE_MODELS:
        for sample in samples:
            pred_particle,pred_grid=evaluate_baseline(model_name,sample,device)
            metrics=compute_metrics(pred_particle,pred_grid,sample)
            row={
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
                "set_id":sample["set_id"],
                "model":model_name,
            }
            row.update(metrics)
            rows.append(row)
        print(f"eval baseline={model_name},samples={len(samples)}")
    checkpoint_epoch=load_attention_checkpoint(attention_model,checkpoint_path)
    checkpoint={
        "epoch":checkpoint_epoch,
        "path":checkpoint_path,
    }
    for sample in samples:
        pred_particle,pred_grid=evaluate_attention(attention_model,sample,device)
        metrics=compute_metrics(pred_particle,pred_grid,sample)
        row={
            "checkpoint_epoch":checkpoint_epoch,
            "checkpoint_path":checkpoint_path,
            "velocity_type":sample["velocity_type"],
            "grid_len":int(sample["grid_len"]),
            "sample_index":sample["sample_index"],
            "set_id":sample["set_id"],
            "model":"phase2_attention",
        }
        row.update(metrics)
        rows.append(row)
    print(f"eval checkpoint_epoch={checkpoint_epoch},samples={len(samples)}")
    report={
        "checkpoint":checkpoint,
        "transfer_kernel":FIXED_KERNEL_NAME,
        "kernel_radius_h":FIXED_KERNEL_RADIUS,
        "attention_forward":"analytic_grid,kernel_g2p_baseline,g2p_attention,kernel_p2g_from_corrected_particles,p2g_x_y_attention",
        "baseline_models":list(BASELINE_MODELS),
        "loss_definition":"total_loss=particle_loss+grid_velocity_loss",
        "resolutions":[int(item) for item in resolutions],
        "velocity_types":list(velocity_types),
        "samples_per_resolution":int(sample_count),
        "models":list(BASELINE_MODELS)+["phase2_attention"],
        "rows":rows,
        "aggregates":aggregate_results(rows),
        "elapsed_seconds":time.perf_counter()-start,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
        file.write("\n")
    write_report(report)
    print(f"results={RESULT_PATH}")
    print(f"report={REPORT_PATH}")
    return report


if __name__=="__main__":
    evaluate()
