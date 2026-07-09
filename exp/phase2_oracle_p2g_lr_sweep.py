import csv
import json
import os
import sys
import time

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
PHASE2_ROOT=os.path.join(ROOT,"phase2")
if PHASE2_ROOT not in sys.path:
    sys.path.insert(0,PHASE2_ROOT)
if ROOT not in sys.path:
    sys.path.insert(1,ROOT)

from model import train
from model import eval as eval_model
from model import eval_p2g_oracle
import warp as wp


DEVICE="cuda:0"
BASE_CHECKPOINT=os.path.join(PHASE2_ROOT,"checkpoints","model_latest.npz")
OUTPUT_DIR=os.path.join(ROOT,"outputs","phase2_lr_sweep")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
CSV_PATH=os.path.join(OUTPUT_DIR,"summary.csv")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
LR_VALUES=(1.0e-6,1.0e-5,5.0e-5,2.0e-4)
FINETUNE_EPOCHS=1000
TRAIN_SEED=20260712
EVAL_SEED=20260713
EVAL_RESOLUTIONS=(40,48,56,64)
EVAL_VELOCITY_TYPES=("iid","ood")
EVAL_SAMPLES_PER_COMBO=1
EVAL_KERNELS=train.TRANSFER_KERNELS


def create_oracle_sample(rng,grid_len,velocity_type,kernel_choice):
    sample=train.create_one_step_sample(
        rng,grid_len=int(grid_len),kernel_choice=kernel_choice
    )
    field=eval_model.sample_velocity_field(rng,velocity_type)
    points=sample["points"]
    points64=points.astype(np.float64)
    face_u,face_v=train.sample_staggered_faces(field,grid_len)
    particle_velocity=train.evaluate_velocity(field,points64)
    affine,hessian=eval_p2g_oracle.analytic_particle_derivatives(field,points64)
    grid_target=train.make_grid_target(face_u,face_v,grid_len)
    sample.update({
        "velocity_type":velocity_type,
        "kernel_name":kernel_choice[0],
        "kernel_radius":float(kernel_choice[1]),
        "particle_velocity_exact":particle_velocity,
        "analytic_affine":affine,
        "analytic_hessian":hessian,
        "face_u":face_u,
        "face_v":face_v,
        "grid_target":grid_target,
    })
    return sample


def make_eval_samples():
    rng=np.random.default_rng(EVAL_SEED)
    samples=[]
    for kernel_choice in EVAL_KERNELS:
        for velocity_type in EVAL_VELOCITY_TYPES:
            for grid_len in EVAL_RESOLUTIONS:
                for sample_index in range(EVAL_SAMPLES_PER_COMBO):
                    sample=create_oracle_sample(
                        rng,int(grid_len),velocity_type,kernel_choice
                    )
                    sample["sample_index"]=sample_index
                    samples.append(sample)
    return samples


def model_from_checkpoint(device):
    model=train.create_model(device,np.random.default_rng(train.SEED+1))
    epoch=train.load_checkpoint(model,BASE_CHECKPOINT)
    return model,epoch


def run_oracle_p2g(model,sample):
    return model.p2g_with_neighbors(
        sample["particle_pos0"],
        sample["particle_velocity_exact"],
        sample["p2g_face_u0"],
        sample["p2g_face_v0"],
        sample["p2g_x_neighbors"],
        sample["p2g_y_neighbors"],
        sample["particle_count"],
        sample["grid_count"],
        sample["grid_len"],
        train.P2G_MAX_CONTEXT,
    )


def oracle_p2g_loss(pred_grid,sample,device):
    loss_terms=wp.zeros(2,dtype=float,device=device,requires_grad=True)
    total_loss=wp.zeros(1,dtype=float,device=device,requires_grad=True)
    wp.launch(
        train.grid_velocity_loss_kernel,
        dim=sample["grid_count"],
        inputs=[pred_grid,sample["grid_target"],loss_terms,sample["grid_count"]],
        device=device,
    )
    wp.launch(
        train.total_loss_kernel,
        dim=1,
        inputs=[loss_terms,total_loss,0.0,1.0],
        device=device,
    )
    return loss_terms,total_loss


def evaluate_attention(model,samples,device):
    rows=[]
    for sample in samples:
        pred=eval_p2g_oracle.p2g_attention_oracle(model,sample,device)
        metrics=eval_p2g_oracle.grid_metrics(pred,sample)
        row={
            "model":"attention",
            "kernel_name":sample["kernel_name"],
            "velocity_type":sample["velocity_type"],
            "grid_len":int(sample["grid_len"]),
            "sample_index":sample["sample_index"],
        }
        row.update(metrics)
        rows.append(row)
    return rows


def evaluate_baselines(samples,device):
    rows=[]
    for sample in samples:
        predictions={
            "pic_oracle":eval_p2g_oracle.p2g_pic_oracle(sample,device),
            "apic_oracle":eval_p2g_oracle.p2g_apic_oracle(sample,device),
            "polypic_oracle":eval_p2g_oracle.p2g_polypic_oracle(sample,device),
        }
        for model_name,pred in predictions.items():
            metrics=eval_p2g_oracle.grid_metrics(pred,sample)
            row={
                "model":model_name,
                "kernel_name":sample["kernel_name"],
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":sample["sample_index"],
            }
            row.update(metrics)
            rows.append(row)
    return rows


def mean_loss(rows,model_name=None,velocity_type=None):
    values=[]
    for row in rows:
        if model_name is not None and row["model"]!=model_name:
            continue
        if velocity_type is not None and row["velocity_type"]!=velocity_type:
            continue
        values.append(row["grid_velocity_loss"])
    return float(sum(values)/len(values))


def finetune_one_lr(lr,samples,device):
    model,start_epoch=model_from_checkpoint(device)
    params=model.parameters()
    optimizer_state=train.create_optimizer_state(params,device)
    rng=np.random.default_rng(TRAIN_SEED+int(round(lr*1.0e10)))
    train_losses=[]
    start=time.perf_counter()
    for step in range(1,FINETUNE_EPOCHS+1):
        sample_np=train.create_one_step_sample(rng)
        sample=train.to_warp_one_step_sample(sample_np,device)
        with wp.Tape() as tape:
            pred_grid=run_oracle_p2g(model,sample)
            loss_terms,total_loss=oracle_p2g_loss(pred_grid,sample,device)
        tape.backward(loss=total_loss)
        train.adamw_step(params,optimizer_state,float(lr),step,device)
        terms=loss_terms.numpy().astype(np.float64)
        total=float(total_loss.numpy()[0])
        tape.zero()
        if step==1 or step%100==0:
            train_losses.append({
                "step":step,
                "Lu":float(terms[1]),
                "total":total,
                "grid_len":int(sample_np["grid_len"]),
                "kernel_name":sample_np["kernel_name"],
            })
            print(
                f"lr={lr:.1e},step={step},Lu={float(terms[1]):.6e},"
                f"N={sample_np['grid_len']},kernel={sample_np['kernel_name']},"
                f"elapsed={time.perf_counter()-start:.1f}s",
                flush=True,
            )
    checkpoint_path=os.path.join(
        CHECKPOINT_DIR,f"phase2_oracle_p2g_lr_{lr:.0e}_1000.npz"
    )
    train.save_checkpoint(model,start_epoch+FINETUNE_EPOCHS,train.LOSS_WEIGHTS,checkpoint_path)
    eval_rows=evaluate_attention(model,samples,device)
    return {
        "lr":float(lr),
        "start_epoch":int(start_epoch),
        "end_epoch":int(start_epoch+FINETUNE_EPOCHS),
        "checkpoint_path":checkpoint_path,
        "train_losses":train_losses,
        "eval_rows":eval_rows,
        "mean_Lu":mean_loss(eval_rows,"attention"),
        "iid_Lu":mean_loss(eval_rows,"attention","iid"),
        "ood_Lu":mean_loss(eval_rows,"attention","ood"),
        "elapsed_seconds":time.perf_counter()-start,
    }


def write_report(result):
    lines=[
        "# Phase2 Oracle P2G LR Sweep",
        "",
        f"base_checkpoint: `{BASE_CHECKPOINT}`",
        f"base_epoch: `{result['base_epoch']}`",
        f"finetune_epochs_per_lr: `{FINETUNE_EPOCHS}`",
        f"lr_values: `{list(LR_VALUES)}`",
        f"eval_samples: `{result['sample_count']}`",
        f"eval_resolutions: `{list(EVAL_RESOLUTIONS)}`",
        f"eval_velocity_types: `{list(EVAL_VELOCITY_TYPES)}`",
        f"eval_kernels: `{[item[0] for item in EVAL_KERNELS]}`",
        "",
        "## Baselines",
        "",
        "| model | Lu | IID Lu | OOD Lu |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in result["baseline_summary"]:
        lines.append(
            f"| {row['model']} | {row['mean_Lu']:.6e} | "
            f"{row['iid_Lu']:.6e} | {row['ood_Lu']:.6e} |"
        )
    lines.extend([
        "",
        "## LR Results",
        "",
        "| run | Lu | IID Lu | OOD Lu | delta vs base | ratio vs APIC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    apic=result["baseline_by_model"]["apic_oracle"]["mean_Lu"]
    base=result["base_attention_summary"]["mean_Lu"]
    lines.append(
        f"| base_phase2 | {base:.6e} | "
        f"{result['base_attention_summary']['iid_Lu']:.6e} | "
        f"{result['base_attention_summary']['ood_Lu']:.6e} | "
        f"{0.0:.6e} | {base/max(apic,1.0e-30):.6e} |"
    )
    for item in result["lr_results"]:
        lines.append(
            f"| lr={item['lr']:.1e} | {item['mean_Lu']:.6e} | "
            f"{item['iid_Lu']:.6e} | {item['ood_Lu']:.6e} | "
            f"{item['mean_Lu']-base:.6e} | "
            f"{item['mean_Lu']/max(apic,1.0e-30):.6e} |"
        )
    lines.extend([
        "",
        "## Conclusion",
        "",
        result["conclusion"],
    ])
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def main():
    os.makedirs(CHECKPOINT_DIR,exist_ok=True)
    wp.init()
    samples=make_eval_samples()
    base_model,base_epoch=model_from_checkpoint(DEVICE)
    baseline_rows=evaluate_baselines(samples,DEVICE)
    base_attention_rows=evaluate_attention(base_model,samples,DEVICE)
    baseline_summary=[]
    baseline_by_model={}
    for model_name in ("pic_oracle","apic_oracle","polypic_oracle"):
        row={
            "model":model_name,
            "mean_Lu":mean_loss(baseline_rows,model_name),
            "iid_Lu":mean_loss(baseline_rows,model_name,"iid"),
            "ood_Lu":mean_loss(baseline_rows,model_name,"ood"),
        }
        baseline_summary.append(row)
        baseline_by_model[model_name]=row
    base_attention_summary={
        "model":"base_phase2",
        "mean_Lu":mean_loss(base_attention_rows,"attention"),
        "iid_Lu":mean_loss(base_attention_rows,"attention","iid"),
        "ood_Lu":mean_loss(base_attention_rows,"attention","ood"),
    }
    print(
        f"base_epoch={base_epoch},base_Lu={base_attention_summary['mean_Lu']:.6e},"
        f"APIC={baseline_by_model['apic_oracle']['mean_Lu']:.6e},"
        f"PolyPIC={baseline_by_model['polypic_oracle']['mean_Lu']:.6e}",
        flush=True,
    )
    lr_results=[]
    for lr in LR_VALUES:
        print(f"start lr={lr:.1e}",flush=True)
        lr_results.append(finetune_one_lr(lr,samples,DEVICE))
    best=min(lr_results,key=lambda item:item["mean_Lu"])
    base=base_attention_summary["mean_Lu"]
    improvement=base-best["mean_Lu"]
    if improvement>0.05*base:
        conclusion=(
            f"best lr={best['lr']:.1e} improves Lu by "
            f"{improvement/base:.2%}; LR tuning gives a measurable breakthrough."
        )
    elif improvement>0.0:
        conclusion=(
            f"best lr={best['lr']:.1e} only improves Lu by "
            f"{improvement/base:.2%}; this is a small numerical gain, not a real breakthrough."
        )
    else:
        conclusion=(
            f"no lr improves over the base Phase2 checkpoint; best lr={best['lr']:.1e} "
            f"has delta {best['mean_Lu']-base:.6e}."
        )
    result={
        "base_checkpoint":BASE_CHECKPOINT,
        "base_epoch":int(base_epoch),
        "finetune_epochs_per_lr":FINETUNE_EPOCHS,
        "lr_values":[float(item) for item in LR_VALUES],
        "sample_count":len(samples),
        "eval_resolutions":[int(item) for item in EVAL_RESOLUTIONS],
        "eval_velocity_types":list(EVAL_VELOCITY_TYPES),
        "eval_kernels":[item[0] for item in EVAL_KERNELS],
        "baseline_rows":baseline_rows,
        "baseline_summary":baseline_summary,
        "baseline_by_model":baseline_by_model,
        "base_attention_rows":base_attention_rows,
        "base_attention_summary":base_attention_summary,
        "lr_results":lr_results,
        "best_lr":float(best["lr"]),
        "best_mean_Lu":float(best["mean_Lu"]),
        "base_mean_Lu":float(base),
        "best_delta_vs_base":float(best["mean_Lu"]-base),
        "conclusion":conclusion,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(result,file,ensure_ascii=False,indent=2)
        file.write("\n")
    with open(CSV_PATH,"w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(
            file,
            fieldnames=("run","lr","mean_Lu","iid_Lu","ood_Lu","delta_vs_base"),
        )
        writer.writeheader()
        writer.writerow({
            "run":"base_phase2",
            "lr":"",
            "mean_Lu":base_attention_summary["mean_Lu"],
            "iid_Lu":base_attention_summary["iid_Lu"],
            "ood_Lu":base_attention_summary["ood_Lu"],
            "delta_vs_base":0.0,
        })
        for item in lr_results:
            writer.writerow({
                "run":f"lr={item['lr']:.1e}",
                "lr":item["lr"],
                "mean_Lu":item["mean_Lu"],
                "iid_Lu":item["iid_Lu"],
                "ood_Lu":item["ood_Lu"],
                "delta_vs_base":item["mean_Lu"]-base,
            })
    write_report(result)
    print(conclusion,flush=True)
    print(f"results={RESULT_PATH}",flush=True)
    print(f"report={REPORT_PATH}",flush=True)


if __name__=="__main__":
    main()
