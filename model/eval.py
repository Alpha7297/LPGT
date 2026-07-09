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
OUTPUT_DIR=os.path.join(ROOT,"outputs","phase3","eval")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
EVAL_RESOLUTIONS=(40,44,48,52,56,60,64)
VELOCITY_TYPES=("iid","ood")
SAMPLES_PER_RESOLUTION=4
SEED=20260710
IID_LOW_RANGE=(1.0,4.0)
IID_HIGH_RANGE=(5.0,16.0)
OOD_LOW_RANGE=(1.0,4.0)
OOD_HIGH_RANGE=(17.0,32.0)
MODELS=("pic_oracle","apic_oracle","polypic_oracle","phase3_attention")


@wp.func
def eval_periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def eval_grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def eval_kernel_1d(value:float,radius:float,kernel_kind:int):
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
def eval_kernel_weight(dx:float,dy:float,radius:float,kernel_kind:int):
    return (
        eval_kernel_1d(dx,radius,kernel_kind)*
        eval_kernel_1d(dy,radius,kernel_kind)
    )


@wp.func
def eval_face_center_x(gx:int,component:int):
    if component==0:
        return float(gx)
    return float(gx)+0.5


@wp.func
def eval_face_center_y(gy:int,component:int):
    if component==0:
        return float(gy)+0.5
    return float(gy)


@wp.kernel
def grid_output_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_output[grid,0]=face_u[eval_grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[eval_grid_id(x,y+1,grid_len)]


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
    center_x=eval_face_center_x(gx,component)/float(grid_len)
    center_y=eval_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=eval_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=eval_periodic_delta(center_x,point[0])
                    dy=eval_periodic_delta(center_y,point[1])
                    weight=eval_kernel_weight(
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
    center_x=eval_face_center_x(gx,component)/float(grid_len)
    center_y=eval_face_center_y(gy,component)/float(grid_len)
    base_x=int(wp.floor(center_x*float(grid_len)))%grid_len
    base_y=int(wp.floor(center_y*float(grid_len)))%grid_len
    search=int(wp.ceil(radius))
    numerator=float(0.0)
    denominator=float(0.0)
    for oy in range(-search,search+1):
        cy=(base_y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(base_x+ox)%grid_len
            cell=eval_grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=eval_periodic_delta(center_x,point[0])
                    dy=eval_periodic_delta(center_y,point[1])
                    weight=eval_kernel_weight(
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


def analytic_particle_derivatives(field,points):
    modes=np.asarray(field["modes"],dtype=np.float64)
    amplitude=np.asarray(field["amplitude"],dtype=np.float64)
    phase=np.asarray(field["phase"],dtype=np.float64)
    scale=float(field["scale"])
    kx=modes[:,0]
    ky=modes[:,1]
    two_pi=2.0*np.pi
    argument=two_pi*(points@modes[:,:2].T)+phase
    sinus=np.sin(argument)
    cosinus=np.cos(argument)
    coeff_x=-two_pi*amplitude*ky*scale
    coeff_y=two_pi*amplitude*kx*scale
    affine=np.empty((points.shape[0],2,2),dtype=np.float64)
    hessian=np.empty((points.shape[0],2,2,2),dtype=np.float64)
    wave=(two_pi*kx,two_pi*ky)
    for component,coeff in ((0,coeff_x),(1,coeff_y)):
        for a in range(2):
            affine[:,component,a]=np.sum(
                cosinus*(coeff*wave[a])[None,:],axis=1
            )
            for b in range(2):
                hessian[:,component,a,b]=np.sum(
                    -sinus*(coeff*wave[a]*wave[b])[None,:],axis=1
                )
    return affine.astype(np.float32),hessian.astype(np.float32)


def create_eval_sample(rng,grid_len,velocity_type,kernel_choice):
    sample=train.create_oracle_p2g_sample(
        rng,grid_len=int(grid_len),kernel_choice=kernel_choice
    )
    field=sample_velocity_field(rng,velocity_type)
    points=sample["points"]
    points64=points.astype(np.float64)
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    particle_velocity=train.evaluate_velocity(field,points64)
    affine,hessian=analytic_particle_derivatives(field,points64)
    grid_target=train.make_grid_target(face_u,face_v,grid_len)
    sample.update({
        "velocity_type":velocity_type,
        "kernel_name":kernel_choice[0],
        "kernel_radius":float(kernel_choice[1]),
        "particle_velocity_exact":particle_velocity,
        "analytic_affine":affine,
        "analytic_hessian":hessian,
        "grid_target":grid_target,
    })
    return sample


def latest_attention_checkpoint_path():
    latest=os.path.join(train.CHECKPOINT_DIR,"model_latest.npz")
    if os.path.exists(latest):
        return latest
    raise FileNotFoundError(f"Missing latest checkpoint {latest}")


def make_grid_output(face_u,face_v,grid_count,grid_len,device):
    grid_output=wp.empty((grid_count,2),dtype=float,device=device)
    wp.launch(
        grid_output_kernel,
        dim=grid_count,
        inputs=[face_u,face_v,grid_output,int(grid_len)],
        device=device,
    )
    return grid_output


def baseline_inputs(sample,device):
    particle_pos=wp.array(sample["points"],dtype=wp.vec2,device=device)
    particle_velocity=wp.array(
        sample["particle_velocity_exact"],dtype=float,device=device
    )
    cell_table=train.TransferCellTable(device,int(sample["grid_count"]))
    cell_table.rebuild(
        particle_pos,int(sample["particle_count"]),int(sample["grid_len"])
    )
    return {
        "device":wp.get_device(device),
        "grid_len":int(sample["grid_len"]),
        "grid_count":int(sample["grid_count"]),
        "particle_count":int(sample["particle_count"]),
        "kernel_kind":train.KERNEL_KIND_BY_NAME[sample["kernel_name"]],
        "kernel_radius":float(sample["kernel_radius"]),
        "particle_pos":particle_pos,
        "particle_velocity":particle_velocity,
        "cell_table":cell_table,
    }


def run_pic_oracle(sample,device):
    inputs=baseline_inputs(sample,device)
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    density_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    density_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values,face_density in (
        (0,face_u,density_u),(1,face_v,density_v)
    ):
        wp.launch(
            train.pic_p2g_component_transfer_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_velocity"],
                inputs["cell_table"].cell_counts,
                inputs["cell_table"].cell_particles,
                face_values,face_density,inputs["grid_len"],int(component),
                inputs["kernel_radius"],int(inputs["kernel_kind"]),
                train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def run_apic_oracle(sample,device):
    inputs=baseline_inputs(sample,device)
    affine=wp.array(sample["analytic_affine"],dtype=float,device=inputs["device"])
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            apic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_velocity"],affine,
                inputs["cell_table"].cell_counts,
                inputs["cell_table"].cell_particles,
                face_values,inputs["grid_len"],int(component),
                inputs["kernel_radius"],int(inputs["kernel_kind"]),
                train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def run_polypic_oracle(sample,device):
    inputs=baseline_inputs(sample,device)
    affine=wp.array(sample["analytic_affine"],dtype=float,device=inputs["device"])
    hessian=wp.array(sample["analytic_hessian"],dtype=float,device=inputs["device"])
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            polypic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],inputs["particle_velocity"],affine,
                hessian,inputs["cell_table"].cell_counts,
                inputs["cell_table"].cell_particles,
                face_values,inputs["grid_len"],int(component),
                inputs["kernel_radius"],int(inputs["kernel_kind"]),
                train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def run_attention_oracle(model,sample,device):
    warp_sample=train.to_warp_oracle_p2g_sample(sample,device)
    pred_grid=train.run_oracle_p2g(model,warp_sample)
    return pred_grid.numpy()


def compute_grid_metrics(pred_grid,sample):
    target=np.asarray(sample["grid_target"],dtype=np.float64)
    error=np.asarray(pred_grid,dtype=np.float64)-target
    loss=float(np.mean(error[:,0]*error[:,0]+error[:,1]*error[:,1]))
    target_norm=float(np.mean(target[:,0]*target[:,0]+target[:,1]*target[:,1]))
    return {
        "grid_velocity_loss":loss,
        "grid_velocity_rmse":math.sqrt(max(loss,0.0)),
        "grid_velocity_relative_rmse":math.sqrt(max(loss,0.0))/max(
            math.sqrt(max(target_norm,0.0)),1.0e-12
        ),
    }


def aggregate_results(rows,keys):
    groups={}
    for row in rows:
        key=tuple(row[item] for item in keys)
        groups.setdefault(key,[]).append(row)
    aggregates=[]
    metric_keys=(
        "grid_velocity_loss","grid_velocity_rmse","grid_velocity_relative_rmse"
    )
    for key,items in sorted(groups.items()):
        aggregate={name:value for name,value in zip(keys,key)}
        aggregate["sample_count"]=len(items)
        for metric_key in metric_keys:
            aggregate[metric_key]=float(np.mean([item[metric_key] for item in items]))
        aggregates.append(aggregate)
    return aggregates


def add_loss_ratios(aggregates,reference_model):
    reference={}
    for row in aggregates:
        key=tuple(
            (item,row[item]) for item in row
            if item not in ("model","sample_count","grid_velocity_loss",
                            "grid_velocity_rmse","grid_velocity_relative_rmse")
        )
        if row["model"]==reference_model:
            reference[key]=row
    for row in aggregates:
        key=tuple(
            (item,row[item]) for item in row
            if item not in ("model","sample_count","grid_velocity_loss",
                            "grid_velocity_rmse","grid_velocity_relative_rmse")
        )
        ref=reference.get(key)
        if ref is not None:
            row[f"loss_ratio_vs_{reference_model}"]=(
                row["grid_velocity_loss"]/max(ref["grid_velocity_loss"],1.0e-30)
            )


def write_report(report):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    lines=[
        "# Phase3 Oracle P2G Evaluation",
        "",
        f"checkpoint: `{report['checkpoint']['path']}`",
        f"checkpoint_epoch: `{report['checkpoint']['epoch']}`",
        "setup: `analytic particle velocity -> PIC P2G velocity/density baseline -> x/y face attention residual`",
        f"kernels: `{report['kernels']}`",
        f"resolutions: `{report['resolutions']}`",
        f"velocity_types: `{report['velocity_types']}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        "",
        "## Mean By Model",
        "",
        "| model | Lu | RMSE | rel_RMSE | Lu / APIC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["mean_by_model"]:
        ratio=row.get("loss_ratio_vs_apic_oracle",float("nan"))
        lines.append(
            f"| {row['model']} | {row['grid_velocity_loss']:.6e} | "
            f"{row['grid_velocity_rmse']:.6e} | "
            f"{row['grid_velocity_relative_rmse']:.6e} | {ratio:.6e} |"
        )
    lines.extend([
        "",
        "## Mean By Kernel",
        "",
        "| kernel | model | Lu | RMSE | rel_RMSE | Lu / APIC |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in report["mean_by_kernel"]:
        ratio=row.get("loss_ratio_vs_apic_oracle",float("nan"))
        lines.append(
            f"| {row['kernel_name']} | {row['model']} | "
            f"{row['grid_velocity_loss']:.6e} | "
            f"{row['grid_velocity_rmse']:.6e} | "
            f"{row['grid_velocity_relative_rmse']:.6e} | {ratio:.6e} |"
        )
    lines.extend([
        "",
        "## Aggregates",
        "",
        "| kernel | velocity | N | model | Lu | RMSE | rel_RMSE | Lu / APIC |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in report["aggregates"]:
        ratio=row.get("loss_ratio_vs_apic_oracle",float("nan"))
        lines.append(
            f"| {row['kernel_name']} | {row['velocity_type']} | "
            f"{row['grid_len']} | {row['model']} | "
            f"{row['grid_velocity_loss']:.6e} | "
            f"{row['grid_velocity_rmse']:.6e} | "
            f"{row['grid_velocity_relative_rmse']:.6e} | {ratio:.6e} |"
        )
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def evaluate(
    sample_count=SAMPLES_PER_RESOLUTION,
    resolutions=EVAL_RESOLUTIONS,
    velocity_types=VELOCITY_TYPES,
    kernels=tuple(train.TRANSFER_KERNELS),
    checkpoint_path=None,
    device=DEVICE,
):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    wp.init()
    rng=np.random.default_rng(SEED)
    if checkpoint_path is None:
        checkpoint_path=latest_attention_checkpoint_path()
    model=train.create_model(device,np.random.default_rng(train.SEED+1))
    checkpoint_epoch=train.load_checkpoint(model,checkpoint_path)
    samples=[]
    for kernel_choice in kernels:
        for velocity_type in velocity_types:
            for grid_len in resolutions:
                for sample_index in range(int(sample_count)):
                    sample=create_eval_sample(
                        rng,int(grid_len),velocity_type,kernel_choice
                    )
                    sample["sample_index"]=int(sample_index)
                    samples.append(sample)
    rows=[]
    start=time.perf_counter()
    runners={
        "pic_oracle":lambda sample:run_pic_oracle(sample,device),
        "apic_oracle":lambda sample:run_apic_oracle(sample,device),
        "polypic_oracle":lambda sample:run_polypic_oracle(sample,device),
        "phase3_attention":lambda sample:run_attention_oracle(model,sample,device),
    }
    for model_name in MODELS:
        for sample in samples:
            pred_grid=runners[model_name](sample)
            metrics=compute_grid_metrics(pred_grid,sample)
            row={
                "checkpoint_epoch":checkpoint_epoch,
                "checkpoint_path":checkpoint_path,
                "kernel_name":sample["kernel_name"],
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
                "set_id":sample["set_id"],
                "model":model_name,
            }
            row.update(metrics)
            rows.append(row)
        print(f"eval model={model_name},samples={len(samples)}")
    aggregates=aggregate_results(
        rows,("kernel_name","velocity_type","grid_len","model")
    )
    mean_by_kernel=aggregate_results(rows,("kernel_name","model"))
    mean_by_model=aggregate_results(rows,("model",))
    add_loss_ratios(aggregates,"apic_oracle")
    add_loss_ratios(mean_by_kernel,"apic_oracle")
    add_loss_ratios(mean_by_model,"apic_oracle")
    report={
        "checkpoint":{
            "epoch":checkpoint_epoch,
            "path":checkpoint_path,
        },
        "setup":"oracle_p2g_only",
        "kernels":[item[0] for item in kernels],
        "kernel_radius_h":train.KERNEL_RADIUS_H,
        "resolutions":[int(item) for item in resolutions],
        "velocity_types":list(velocity_types),
        "samples_per_resolution":int(sample_count),
        "models":list(MODELS),
        "rows":rows,
        "aggregates":aggregates,
        "mean_by_kernel":mean_by_kernel,
        "mean_by_model":mean_by_model,
        "elapsed_seconds":time.perf_counter()-start,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
        file.write("\n")
    write_report(report)
    print(f"checkpoint_epoch={checkpoint_epoch},samples={len(samples)}")
    print(f"results={RESULT_PATH}")
    print(f"report={REPORT_PATH}")
    return report


if __name__=="__main__":
    evaluate()
