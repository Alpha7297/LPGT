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
FIXED_KERNEL_RADIUS=model2.KERNEL_RADIUS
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


def create_eval_sample(rng,grid_len,velocity_type):
    point_sets=load_point_sets(grid_len)
    set_count=min(SET_COUNT,point_sets.shape[0])
    set_id=int(rng.integers(0,set_count))
    translation=rng.random(2).astype(np.float64)
    points=np.mod(np.asarray(point_sets[set_id],dtype=np.float64)+translation,1.0).astype(np.float32)
    particle_count=points.shape[0]
    masses,mass_feature=train.sample_masses(rng,particle_count)
    density=train.scatter_density(
        points,masses,grid_len,FIXED_KERNEL_NAME,FIXED_KERNEL_RADIUS
    )
    field=sample_velocity_field(rng,velocity_type)
    particle_velocity=train.evaluate_velocity(field,points.astype(np.float64))
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    grid_target=train.make_grid_target(face_u,face_v,density,grid_len)
    p2g_neighbors,p2g_stats=train.build_p2g_neighbor_indices(
        points,grid_len,train.ATTENTION_RADIUS_H,train.P2G_MAX_CONTEXT
    )
    g2p_neighbors,g2p_stats=train.build_g2p_neighbor_indices(
        points,grid_len,train.ATTENTION_RADIUS_H,train.G2P_MAX_CONTEXT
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
        "face_u":face_u.reshape(-1,1),
        "face_v":face_v.reshape(-1,1),
        "density":density,
        "grid_target":grid_target,
        "p2g_neighbors":p2g_neighbors,
        "g2p_neighbors":g2p_neighbors,
        "p2g_stats":p2g_stats,
        "g2p_stats":g2p_stats,
    }


def find_attention_checkpoint():
    pattern=os.path.join(train.CHECKPOINT_DIR,"model_epoch_*.npz")
    candidates=[]
    for path in glob.glob(pattern):
        match=re.search(r"model_epoch_(\d+)\.npz$",os.path.basename(path))
        if match is not None:
            candidates.append((int(match.group(1)),path))
    if candidates:
        candidates.sort()
        return candidates[-1][1]
    latest=os.path.join(train.CHECKPOINT_DIR,"model_latest.npz")
    if os.path.exists(latest):
        return latest
    raise FileNotFoundError(f"Missing checkpoint under {train.CHECKPOINT_DIR}")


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
    warp_sample=train.to_warp_sample(sample,device)
    pred_particle,pred_grid=train.run_roundtrip(attention_model,warp_sample)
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
    target_particle=np.asarray(sample["particle_velocity"],dtype=np.float64)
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
        "total_loss":particle_loss+grid_velocity_loss+grid_density_loss,
    }


def aggregate_results(rows):
    groups={}
    for row in rows:
        key=(row["velocity_type"],row["grid_len"],row["model"])
        groups.setdefault(key,[]).append(row)
    aggregates=[]
    metric_keys=(
        "particle_loss","grid_velocity_loss","grid_density_loss",
        "particle_rmse","grid_velocity_rmse","grid_density_rmse","total_loss"
    )
    for key,items in sorted(groups.items()):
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
        "# Model Evaluation",
        "",
        f"checkpoint: `{report['checkpoint_path']}`",
        f"checkpoint_epoch: `{report['checkpoint_epoch']}`",
        f"density_kernel: `{FIXED_KERNEL_NAME}`,R/h={FIXED_KERNEL_RADIUS}",
        f"resolutions: `{list(report['resolutions'])}`",
        f"velocity_types: `{list(report['velocity_types'])}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        "",
        "| velocity | N | model | Lp | Lu | Lrho | total |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["aggregates"]:
        lines.append(
            f"| {row['velocity_type']} | {row['grid_len']} | {row['model']} | "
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
        checkpoint_path=find_attention_checkpoint()
    attention_model=train.create_model(device,np.random.default_rng(train.SEED+1))
    checkpoint_epoch=load_attention_checkpoint(attention_model,checkpoint_path)
    model_items=(
        ("model1_attention",None),
        ("model2_pic",model2),
        ("model3_apic",model3),
        ("model4_polypic_hessian",model4),
    )
    rows=[]
    start=time.perf_counter()
    for velocity_type in velocity_types:
        for grid_len in resolutions:
            for sample_index in range(int(sample_count)):
                sample=create_eval_sample(rng,int(grid_len),velocity_type)
                for model_name,module in model_items:
                    if module is None:
                        pred_particle,pred_grid=evaluate_attention(
                            attention_model,sample,device
                        )
                    else:
                        pred_particle,pred_grid=evaluate_baseline(module,sample)
                    metrics=compute_metrics(pred_particle,pred_grid,sample)
                    row={
                        "velocity_type":velocity_type,
                        "grid_len":int(grid_len),
                        "sample_index":int(sample_index),
                        "set_id":sample["set_id"],
                        "model":model_name,
                        "p2g_neighbor_max":sample["p2g_stats"]["maximum"],
                        "g2p_neighbor_max":sample["g2p_stats"]["maximum"],
                    }
                    row.update(metrics)
                    rows.append(row)
                print(
                    f"eval velocity={velocity_type},N={grid_len},"
                    f"sample={sample_index+1}/{int(sample_count)}"
                )
    report={
        "checkpoint_path":checkpoint_path,
        "checkpoint_epoch":checkpoint_epoch,
        "density_kernel":FIXED_KERNEL_NAME,
        "density_radius_h":FIXED_KERNEL_RADIUS,
        "resolutions":[int(item) for item in resolutions],
        "velocity_types":list(velocity_types),
        "samples_per_resolution":int(sample_count),
        "models":[item[0] for item in model_items],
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
