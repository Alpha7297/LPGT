import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import warp as wp


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

from random_points.generate import SET_COUNT,load_point_sets
from model import model2,model3,model4,train


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","model","eval")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
EVAL_RESOLUTIONS=(40,44,48,52,56,60,64)
VELOCITY_TYPES=("iid","ood")
SAMPLES_PER_RESOLUTION=4
SEED=20260708
FIXED_KERNEL_NAME=model2.KERNEL_NAME
FIXED_KERNEL_RADIUS=train.KERNEL_RADIUS_H
IID_LOW_RANGE=(1.0,4.0)
IID_HIGH_RANGE=(5.0,16.0)
OOD_LOW_RANGE=(1.0,4.0)
OOD_HIGH_RANGE=(17.0,32.0)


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


def periodic_delta_np(value):
    return value-np.rint(value)


def kernel_g2p_numpy(points,face_u,face_v,grid_len,kernel_name,radius):
    kernel=train.KERNELS[kernel_name]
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
            dy=periodic_delta_np(center_y-points[:,1])*float(grid_len)
            wy=kernel(dy,radius)
            if not np.any(wy):
                continue
            for offset_x in range(-search,search+1):
                gx=(base_x+offset_x)%grid_len
                if component==0:
                    center_x=gx.astype(np.float64)/float(grid_len)
                else:
                    center_x=(gx.astype(np.float64)+0.5)/float(grid_len)
                dx=periodic_delta_np(center_x-points[:,0])*float(grid_len)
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


def create_eval_sample(rng,grid_len,velocity_type):
    point_sets=load_point_sets(grid_len)
    set_count=min(SET_COUNT,point_sets.shape[0])
    set_id=int(rng.integers(0,set_count))
    translation=rng.random(2).astype(np.float64)
    points=np.mod(np.asarray(point_sets[set_id],dtype=np.float64)+translation,1.0).astype(np.float32)
    particle_count=points.shape[0]
    masses,mass_feature=train.uniform_masses(particle_count)
    density=train.scatter_density(
        points,masses,grid_len,FIXED_KERNEL_NAME,FIXED_KERNEL_RADIUS
    )
    field=sample_velocity_field(rng,velocity_type)
    particle_target=train.evaluate_velocity(field,points.astype(np.float64))
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    particle_velocity=kernel_g2p_numpy(
        points,face_u,face_v,grid_len,FIXED_KERNEL_NAME,FIXED_KERNEL_RADIUS
    )
    grid_target=train.make_grid_target(face_u,face_v,density,grid_len)
    p2g_neighbors,p2g_stats=train.build_p2g_neighbor_indices(
        points,grid_len,FIXED_KERNEL_RADIUS,train.P2G_MAX_CONTEXT
    )
    g2p_neighbors,g2p_stats=train.build_g2p_neighbor_indices(
        points,grid_len,FIXED_KERNEL_RADIUS,train.G2P_MAX_CONTEXT
    )
    return {
        "grid_len":grid_len,
        "grid_count":grid_len*grid_len,
        "particle_count":particle_count,
        "set_id":set_id,
        "translation":translation.astype(np.float32),
        "velocity_type":velocity_type,
        "kernel_name":FIXED_KERNEL_NAME,
        "kernel_radius":float(FIXED_KERNEL_RADIUS),
        "points":points,
        "masses":masses,
        "mass_feature":mass_feature,
        "particle_velocity":particle_velocity,
        "particle_target":particle_target,
        "face_u":face_u.reshape(-1,1),
        "face_v":face_v.reshape(-1,1),
        "density":density,
        "density_target":density,
        "grid_target":grid_target,
        "p2g_neighbors":p2g_neighbors,
        "g2p_neighbors":g2p_neighbors,
        "p2g_stats":p2g_stats,
        "g2p_stats":g2p_stats,
    }


def list_attention_checkpoints():
    pattern=os.path.join(train.CHECKPOINT_DIR,"model_epoch_*.npz")
    candidates=[]
    for path in glob.glob(pattern):
        match=re.search(r"model_epoch_(\d+)\.npz$",os.path.basename(path))
        if match is not None:
            candidates.append((int(match.group(1)),path))
    if candidates:
        candidates.sort()
        return candidates
    latest=os.path.join(train.CHECKPOINT_DIR,"model_latest.npz")
    if os.path.exists(latest):
        return [(None,latest)]
    raise FileNotFoundError(f"Missing checkpoint under {train.CHECKPOINT_DIR}")


def find_attention_checkpoint():
    return list_attention_checkpoints()[-1][1]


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
    grid_len=int(sample["grid_len"])
    grid_count=int(sample["grid_count"])
    particle_count=int(sample["particle_count"])
    kernel_radius=float(sample["kernel_radius"])
    kernel_kind=int(train.KERNEL_KIND_BY_NAME[sample["kernel_name"]])
    particle_pos=wp.array(sample["points"],dtype=wp.vec2,device=device)
    particle_mass=wp.array(sample["masses"],dtype=float,device=device)
    particle_mass_feature=wp.array(sample["mass_feature"],dtype=float,device=device)
    face_u=wp.array(
        np.asarray(sample["face_u"],dtype=np.float32).reshape(-1),
        dtype=float,
        device=device,
    )
    face_v=wp.array(
        np.asarray(sample["face_v"],dtype=np.float32).reshape(-1),
        dtype=float,
        device=device,
    )
    grid_density=wp.array(sample["density_target"],dtype=float,device=device)
    g2p_neighbors=wp.array(sample["g2p_neighbors"],dtype=int,device=device)
    p2g_neighbors=wp.array(sample["p2g_neighbors"],dtype=int,device=device)
    face_u_matrix,face_v_matrix=train.faces_to_matrices(
        face_u,face_v,grid_count,device
    )
    particle_velocity0=train.launch_kernel_g2p(
        particle_pos,face_u,face_v,particle_count,grid_len,
        kernel_radius,kernel_kind,device
    )
    pred_particle=attention_model.g2p_with_neighbors_matrix_velocity(
        particle_pos,
        particle_velocity0,
        particle_mass_feature,
        face_u_matrix,
        face_v_matrix,
        grid_density,
        g2p_neighbors,
        particle_count,
        grid_count,
        grid_len,
        train.G2P_MAX_CONTEXT,
    )
    cell_table=train.ParticleCellTable(
        device,particle_count,grid_count,grid_len
    )
    p2g_face_u,p2g_face_v=train.launch_kernel_p2g_faces(
        particle_pos,
        particle_mass,
        pred_particle,
        cell_table,
        grid_count,
        grid_len,
        kernel_radius,
        kernel_kind,
        device,
    )
    p2g_face_u_matrix,p2g_face_v_matrix=train.faces_to_matrices(
        p2g_face_u,p2g_face_v,grid_count,device
    )
    pred_grid=attention_model.p2g_with_neighbors_matrix_velocity(
        particle_pos,
        pred_particle,
        particle_mass_feature,
        p2g_face_u_matrix,
        p2g_face_v_matrix,
        grid_density,
        p2g_neighbors,
        particle_count,
        grid_count,
        grid_len,
        train.P2G_MAX_CONTEXT,
    )
    return pred_particle.numpy(),pred_grid.numpy()


def evaluate_baseline(module,sample):
    inputs=model2.to_warp_inputs(sample)
    if module is model2:
        pred_particle=module.g2p_warp(inputs)
        pred_grid=module.p2g_warp(inputs,pred_particle)
    elif module is model3:
        pred_particle,affine=module.g2p_warp(inputs)
        pred_grid=module.p2g_warp(inputs,pred_particle,affine)
    elif module is model4:
        pred_particle,affine,hessian=module.g2p_warp(inputs)
        pred_grid=module.p2g_warp(inputs,pred_particle,affine,hessian)
    else:
        raise ValueError(f"Unknown baseline module {module}")
    return pred_particle.numpy(),pred_grid.numpy()


def compute_metrics(pred_particle,pred_grid,sample):
    target_particle=np.asarray(sample.get("particle_target",sample["particle_velocity"]),dtype=np.float64)
    target_grid=np.asarray(sample["grid_target"],dtype=np.float64)
    masses=np.asarray(sample["masses"],dtype=np.float64)
    particle_error=np.asarray(pred_particle,dtype=np.float64)-target_particle
    grid_error=np.asarray(pred_grid,dtype=np.float64)-target_grid
    particle_loss=float(
        np.sum(masses*np.sum(particle_error*particle_error,axis=1))/np.sum(masses)
    )
    grid_velocity_loss=float(np.mean(grid_error[:,0]*grid_error[:,0]+grid_error[:,1]*grid_error[:,1]))
    grid_density_loss=float(np.mean(grid_error[:,2]*grid_error[:,2]))
    return {
        "particle_loss":particle_loss,
        "grid_velocity_loss":grid_velocity_loss,
        "grid_density_loss":grid_density_loss,
        "particle_rmse":math.sqrt(max(particle_loss,0.0)),
        "grid_velocity_rmse":math.sqrt(max(grid_velocity_loss,0.0)),
        "grid_density_rmse":math.sqrt(max(grid_density_loss,0.0)),
        "total_loss":particle_loss+grid_velocity_loss,
    }


def aggregate_results(rows,include_checkpoint=False):
    groups={}
    for row in rows:
        if include_checkpoint:
            key=(
                row.get("checkpoint_epoch"),
                row["velocity_type"],row["grid_len"],row["model"]
            )
        else:
            key=(row["velocity_type"],row["grid_len"],row["model"])
        groups.setdefault(key,[]).append(row)
    aggregates=[]
    metric_keys=(
        "particle_loss","grid_velocity_loss","grid_density_loss",
        "particle_rmse","grid_velocity_rmse","grid_density_rmse","total_loss"
    )
    def sort_key(item):
        key=item[0]
        if include_checkpoint:
            checkpoint_epoch,velocity_type,grid_len,model_name=key
            if checkpoint_epoch is None:
                checkpoint_sort=-1
            else:
                checkpoint_sort=int(checkpoint_epoch)
            return (checkpoint_sort,velocity_type,int(grid_len),model_name)
        velocity_type,grid_len,model_name=key
        return (velocity_type,int(grid_len),model_name)
    for key,items in sorted(groups.items(),key=sort_key):
        if include_checkpoint:
            checkpoint_epoch,velocity_type,grid_len,model_name=key
        else:
            velocity_type,grid_len,model_name=key
            checkpoint_epoch=None
        aggregate={
            "velocity_type":velocity_type,
            "grid_len":grid_len,
            "model":model_name,
            "sample_count":len(items),
        }
        if include_checkpoint:
            aggregate["checkpoint_epoch"]=checkpoint_epoch
        for metric_key in metric_keys:
            aggregate[metric_key]=float(np.mean([item[metric_key] for item in items]))
        aggregates.append(aggregate)
    return aggregates


def summarize_attention_checkpoints(rows):
    groups={}
    for row in rows:
        if row["model"]!="model1_attention":
            continue
        key=row["checkpoint_epoch"]
        groups.setdefault(key,[]).append(row)
    summaries=[]
    metric_keys=(
        "particle_loss","grid_velocity_loss","grid_density_loss","total_loss"
    )
    for epoch,items in sorted(groups.items()):
        summary={
            "checkpoint_epoch":epoch,
            "sample_count":len(items),
        }
        for metric_key in metric_keys:
            summary[metric_key]=float(np.mean([item[metric_key] for item in items]))
        for velocity_type in VELOCITY_TYPES:
            selected=[item for item in items if item["velocity_type"]==velocity_type]
            if selected:
                summary[f"{velocity_type}_total_loss"]=float(
                    np.mean([item["total_loss"] for item in selected])
                )
        summaries.append(summary)
    return summaries


def best_checkpoint(summaries,key="total_loss"):
    if not summaries:
        return None
    return min(summaries,key=lambda item:item[key])


def write_report(report):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    lines=[
        "# Model Evaluation",
        "",
        f"checkpoint_count: `{len(report['checkpoints'])}`",
        f"density_kernel: `{FIXED_KERNEL_NAME}`,R/h={FIXED_KERNEL_RADIUS}",
        "density_input: `clean kernel density`",
        "model_ctor: `train.create_model(...)`",
        "attention_forward: `analytic grid -> kernel G2P baseline -> G2P attention -> kernel P2G baseline -> P2G attention`",
        "residual: `G2P/P2G decoders output residuals on their immediate kernel baselines`",
        "loss: `total=Lp+Lu`;Lrho is reported as density diagnostic",
        f"resolutions: `{list(report['resolutions'])}`",
        f"velocity_types: `{list(report['velocity_types'])}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        "",
        "## Attention Checkpoints",
        "",
        "| epoch | Lp | Lu | Lrho_diag | total | iid_total | ood_total |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["checkpoint_summaries"]:
        lines.append(
            f"| {row['checkpoint_epoch']} | {row['particle_loss']:.6e} | "
            f"{row['grid_velocity_loss']:.6e} | {row['grid_density_loss']:.6e} | "
            f"{row['total_loss']:.6e} | "
            f"{row.get('iid_total_loss',float('nan')):.6e} | "
            f"{row.get('ood_total_loss',float('nan')):.6e} |"
        )
    best=report.get("best_checkpoint")
    if best is not None:
        lines.extend([
            "",
            "## Best Attention Checkpoint",
            "",
            f"epoch: `{best['checkpoint_epoch']}`,total_loss: `{best['total_loss']:.6e}`",
        ])
    lines.extend([
        "",
        "## Aggregates",
        "",
        "| checkpoint | velocity | N | model | Lp | Lu | Lrho_diag | total |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in report["aggregates"]:
        checkpoint_label=row.get("checkpoint_epoch")
        if checkpoint_label is None:
            checkpoint_label="baseline"
        lines.append(
            f"| {checkpoint_label} | "
            f"{row['velocity_type']} | {row['grid_len']} | {row['model']} | "
            f"{row['particle_loss']:.6e} | {row['grid_velocity_loss']:.6e} | "
            f"{row['grid_density_loss']:.6e} | {row['total_loss']:.6e} |"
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
        checkpoint_items=list_attention_checkpoints()
    else:
        checkpoint_items=[(None,checkpoint_path)]
    attention_model=train.create_model(device,np.random.default_rng(train.SEED+1))
    baseline_items=(
        ("model2_pic",model2),
        ("model3_apic",model3),
        ("model4_polypic_hessian",model4),
    )
    samples=[]
    for velocity_type in velocity_types:
        for grid_len in resolutions:
            for sample_index in range(int(sample_count)):
                sample=create_eval_sample(rng,int(grid_len),velocity_type)
                sample["sample_index"]=int(sample_index)
                samples.append(sample)
    rows=[]
    start=time.perf_counter()
    for model_name,module in baseline_items:
        for sample in samples:
            pred_particle,pred_grid=evaluate_baseline(module,sample)
            metrics=compute_metrics(pred_particle,pred_grid,sample)
            row={
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
                "set_id":sample["set_id"],
                "model":model_name,
                "p2g_neighbor_max":sample["p2g_stats"]["maximum"],
                "g2p_neighbor_max":sample["g2p_stats"]["maximum"],
            }
            row.update(metrics)
            rows.append(row)
    checkpoints=[]
    for expected_epoch,checkpoint_path in checkpoint_items:
        checkpoint_epoch=load_attention_checkpoint(attention_model,checkpoint_path)
        if checkpoint_epoch is None:
            checkpoint_epoch=expected_epoch
        checkpoints.append({
            "epoch":checkpoint_epoch,
            "path":checkpoint_path,
        })
        for sample in samples:
            pred_particle,pred_grid=evaluate_attention(
                attention_model,sample,device
            )
            metrics=compute_metrics(pred_particle,pred_grid,sample)
            row={
                "checkpoint_epoch":checkpoint_epoch,
                "checkpoint_path":checkpoint_path,
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
                "set_id":sample["set_id"],
                "model":"model1_attention",
                "p2g_neighbor_max":sample["p2g_stats"]["maximum"],
                "g2p_neighbor_max":sample["g2p_stats"]["maximum"],
            }
            row.update(metrics)
            rows.append(row)
        print(
            f"eval checkpoint_epoch={checkpoint_epoch},"
            f"samples={len(samples)}"
        )
    checkpoint_summaries=summarize_attention_checkpoints(rows)
    report={
        "checkpoints":checkpoints,
        "density_kernel":FIXED_KERNEL_NAME,
        "density_radius_h":FIXED_KERNEL_RADIUS,
        "density_noise_std":0.0,
        "attention_forward":"analytic_grid,kernel_g2p_baseline,g2p_attention,kernel_p2g_from_corrected_particles,p2g_attention",
        "loss_definition":"total_loss=particle_loss+grid_velocity_loss;grid_density_loss is diagnostic",
        "resolutions":[int(item) for item in resolutions],
        "velocity_types":list(velocity_types),
        "samples_per_resolution":int(sample_count),
        "models":["model1_attention"]+[item[0] for item in baseline_items],
        "rows":rows,
        "aggregates":aggregate_results(rows,include_checkpoint=True),
        "checkpoint_summaries":checkpoint_summaries,
        "best_checkpoint":best_checkpoint(checkpoint_summaries),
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
