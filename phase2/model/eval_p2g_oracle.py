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

from model import eval as eval_model
from model import train


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","phase2","p2g_oracle")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
EVAL_RESOLUTIONS=eval_model.EVAL_RESOLUTIONS
VELOCITY_TYPES=eval_model.VELOCITY_TYPES
SAMPLES_PER_RESOLUTION=eval_model.SAMPLES_PER_RESOLUTION
SEED=20260709
FIXED_KERNEL_NAME=eval_model.FIXED_KERNEL_NAME
FIXED_KERNEL_RADIUS=eval_model.FIXED_KERNEL_RADIUS
MODELS=("pic_oracle","apic_oracle","polypic_oracle","phase2_attention")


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


def create_oracle_sample(rng,grid_len,velocity_type):
    sample=train.create_one_step_sample(
        rng,grid_len=int(grid_len),kernel_choice=(FIXED_KERNEL_NAME,FIXED_KERNEL_RADIUS)
    )
    field=eval_model.sample_velocity_field(rng,velocity_type)
    points=sample["points"]
    points64=points.astype(np.float64)
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    particle_velocity=train.evaluate_velocity(field,points64)
    affine,hessian=analytic_particle_derivatives(field,points64)
    grid_target=train.make_grid_target(face_u,face_v,grid_len)
    sample.update({
        "velocity_type":velocity_type,
        "kernel_name":FIXED_KERNEL_NAME,
        "kernel_radius":float(FIXED_KERNEL_RADIUS),
        "particle_velocity_exact":particle_velocity,
        "analytic_affine":affine,
        "analytic_hessian":hessian,
        "face_u":face_u,
        "face_v":face_v,
        "grid_target":grid_target,
    })
    return sample


def p2g_pic_oracle(sample,device):
    inputs=eval_model.baseline_inputs(sample,device)
    particle_velocity=wp.array(
        sample["particle_velocity_exact"],dtype=float,device=inputs["device"]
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
    grid_output=eval_model.make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def p2g_apic_oracle(sample,device):
    inputs=eval_model.baseline_inputs(sample,device)
    particle_velocity=wp.array(
        sample["particle_velocity_exact"],dtype=float,device=inputs["device"]
    )
    affine=wp.array(sample["analytic_affine"],dtype=float,device=inputs["device"])
    cell_table=train.TransferCellTable(inputs["device"],inputs["grid_count"])
    cell_table.rebuild(
        inputs["particle_pos"],inputs["particle_count"],inputs["grid_len"]
    )
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            eval_model.apic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],particle_velocity,affine,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                inputs["grid_len"],int(component),inputs["kernel_radius"],
                int(inputs["kernel_kind"]),train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=eval_model.make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def p2g_polypic_oracle(sample,device):
    inputs=eval_model.baseline_inputs(sample,device)
    particle_velocity=wp.array(
        sample["particle_velocity_exact"],dtype=float,device=inputs["device"]
    )
    affine=wp.array(sample["analytic_affine"],dtype=float,device=inputs["device"])
    hessian=wp.array(sample["analytic_hessian"],dtype=float,device=inputs["device"])
    cell_table=train.TransferCellTable(inputs["device"],inputs["grid_count"])
    cell_table.rebuild(
        inputs["particle_pos"],inputs["particle_count"],inputs["grid_len"]
    )
    face_u=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    face_v=wp.empty(inputs["grid_count"],dtype=float,device=inputs["device"])
    for component,face_values in ((0,face_u),(1,face_v)):
        wp.launch(
            eval_model.polypic_p2g_component_kernel,
            dim=inputs["grid_count"],
            inputs=[
                inputs["particle_pos"],particle_velocity,affine,hessian,
                cell_table.cell_counts,cell_table.cell_particles,face_values,
                inputs["grid_len"],int(component),inputs["kernel_radius"],
                int(inputs["kernel_kind"]),train.MAX_CELL_PARTICLES,
            ],
            device=inputs["device"],
        )
    grid_output=eval_model.make_grid_output(
        face_u,face_v,inputs["grid_count"],inputs["grid_len"],inputs["device"]
    )
    return grid_output.numpy()


def p2g_attention_oracle(attention_model,sample,device):
    warp_sample=train.to_warp_one_step_sample(sample,device)
    pred_grid=attention_model.p2g_with_neighbors(
        warp_sample["particle_pos0"],
        warp_sample["particle_velocity_exact"],
        warp_sample["p2g_face_u0"],
        warp_sample["p2g_face_v0"],
        warp_sample["p2g_x_neighbors"],
        warp_sample["p2g_y_neighbors"],
        warp_sample["particle_count"],
        warp_sample["grid_count"],
        warp_sample["grid_len"],
        train.P2G_MAX_CONTEXT,
    )
    return pred_grid.numpy()


def grid_metrics(pred_grid,sample):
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


def aggregate_results(rows):
    groups={}
    for row in rows:
        key=(row["velocity_type"],row["grid_len"],row["model"])
        groups.setdefault(key,[]).append(row)
    aggregates=[]
    metric_keys=(
        "grid_velocity_loss","grid_velocity_rmse","grid_velocity_relative_rmse"
    )
    def sort_key(item):
        velocity_type,grid_len,model_name=item[0]
        return (velocity_type,int(grid_len),model_name)
    for key,items in sorted(groups.items(),key=sort_key):
        velocity_type,grid_len,model_name=key
        aggregate={
            "velocity_type":velocity_type,
            "grid_len":int(grid_len),
            "model":model_name,
            "sample_count":len(items),
        }
        for metric_key in metric_keys:
            aggregate[metric_key]=float(np.mean([item[metric_key] for item in items]))
        aggregates.append(aggregate)
    return aggregates


def compare_to_reference(aggregates,reference_model="polypic_oracle"):
    by_key={}
    for row in aggregates:
        by_key[(row["velocity_type"],row["grid_len"],row["model"])]=row
    for row in aggregates:
        reference=by_key.get((row["velocity_type"],row["grid_len"],reference_model))
        if reference is not None:
            row[f"loss_ratio_vs_{reference_model}"]=(
                row["grid_velocity_loss"]/
                max(reference["grid_velocity_loss"],1.0e-30)
            )


def write_report(report):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    lines=[
        "# Phase2 Oracle P2G Evaluation",
        "",
        f"checkpoint: `{report['checkpoint']['path']}`",
        f"checkpoint_epoch: `{report['checkpoint']['epoch']}`",
        f"transfer_kernel: `{FIXED_KERNEL_NAME}`,R/h={FIXED_KERNEL_RADIUS}",
        "setup: `particle velocity, affine, and hessian are analytic; only P2G is evaluated`",
        f"resolutions: `{list(report['resolutions'])}`",
        f"velocity_types: `{list(report['velocity_types'])}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        "",
        "## Aggregates",
        "",
        "| velocity | N | model | Lu | RMSE | rel_RMSE | Lu / PolyPIC |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["aggregates"]:
        ratio=row.get("loss_ratio_vs_polypic_oracle",float("nan"))
        lines.append(
            f"| {row['velocity_type']} | {row['grid_len']} | {row['model']} | "
            f"{row['grid_velocity_loss']:.6e} | "
            f"{row['grid_velocity_rmse']:.6e} | "
            f"{row['grid_velocity_relative_rmse']:.6e} | "
            f"{ratio:.6e} |"
        )
    lines.extend([
        "",
        "## Mean By Model",
        "",
        "| model | Lu | RMSE | rel_RMSE |",
        "| --- | ---: | ---: | ---: |",
    ])
    for row in report["model_means"]:
        lines.append(
            f"| {row['model']} | {row['grid_velocity_loss']:.6e} | "
            f"{row['grid_velocity_rmse']:.6e} | "
            f"{row['grid_velocity_relative_rmse']:.6e} |"
        )
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def model_means(rows):
    groups={}
    for row in rows:
        groups.setdefault(row["model"],[]).append(row)
    means=[]
    for model_name,items in sorted(groups.items()):
        means.append({
            "model":model_name,
            "grid_velocity_loss":float(np.mean([
                item["grid_velocity_loss"] for item in items
            ])),
            "grid_velocity_rmse":float(np.mean([
                item["grid_velocity_rmse"] for item in items
            ])),
            "grid_velocity_relative_rmse":float(np.mean([
                item["grid_velocity_relative_rmse"] for item in items
            ])),
            "sample_count":len(items),
        })
    return means


def evaluate(
    sample_count=SAMPLES_PER_RESOLUTION,
    resolutions=EVAL_RESOLUTIONS,
    velocity_types=VELOCITY_TYPES,
    checkpoint_path=None,
    device=DEVICE,
):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    wp.init()
    if checkpoint_path is None:
        checkpoint_path=eval_model.latest_attention_checkpoint_path()
    attention_model=train.create_model(device,np.random.default_rng(train.SEED+1))
    checkpoint_epoch=eval_model.load_attention_checkpoint(
        attention_model,checkpoint_path
    )
    rng=np.random.default_rng(SEED)
    samples=[]
    for velocity_type in velocity_types:
        for grid_len in resolutions:
            for sample_index in range(int(sample_count)):
                sample=create_oracle_sample(rng,int(grid_len),velocity_type)
                sample["sample_index"]=int(sample_index)
                samples.append(sample)
    rows=[]
    start=time.perf_counter()
    for sample in samples:
        predictions={
            "pic_oracle":p2g_pic_oracle(sample,device),
            "apic_oracle":p2g_apic_oracle(sample,device),
            "polypic_oracle":p2g_polypic_oracle(sample,device),
            "phase2_attention":p2g_attention_oracle(attention_model,sample,device),
        }
        for model_name,pred_grid in predictions.items():
            row={
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
                "set_id":sample["set_id"],
                "model":model_name,
            }
            row.update(grid_metrics(pred_grid,sample))
            rows.append(row)
    aggregates=aggregate_results(rows)
    compare_to_reference(aggregates)
    report={
        "checkpoint":{
            "path":checkpoint_path,
            "epoch":checkpoint_epoch,
        },
        "transfer_kernel":FIXED_KERNEL_NAME,
        "kernel_radius_h":FIXED_KERNEL_RADIUS,
        "derivative_source":"analytic_fourier_velocity_field",
        "resolutions":[int(item) for item in resolutions],
        "velocity_types":list(velocity_types),
        "samples_per_resolution":int(sample_count),
        "models":list(MODELS),
        "rows":rows,
        "aggregates":aggregates,
        "model_means":model_means(rows),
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
