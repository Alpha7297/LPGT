import glob
import json
import os
import re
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
OUTPUT_DIR=os.path.join(ROOT,"outputs","model","overfit")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
SEED=2026070801
SAMPLES_PER_RESOLUTION=1
CHECKPOINT_EPOCH_STEP=1000


def list_checkpoints():
    items=[]
    pattern=os.path.join(train.CHECKPOINT_DIR,"model_epoch_*.npz")
    for path in glob.glob(pattern):
        match=re.search(r"model_epoch_(\d+)\.npz$",os.path.basename(path))
        if match is not None:
            epoch=int(match.group(1))
            if epoch==1 or epoch==500 or epoch%CHECKPOINT_EPOCH_STEP==0:
                items.append((epoch,path))
    items.sort()
    if not items:
        raise FileNotFoundError(f"Missing checkpoints under {train.CHECKPOINT_DIR}")
    return items


def create_samples():
    rng=np.random.default_rng(SEED)
    samples=[]
    for velocity_type in eval_model.VELOCITY_TYPES:
        for grid_len in eval_model.EVAL_RESOLUTIONS:
            for _ in range(SAMPLES_PER_RESOLUTION):
                samples.append(
                    eval_model.create_eval_sample(rng,int(grid_len),velocity_type)
                )
    return samples


def summarize_epoch(rows,epoch):
    item={"epoch":int(epoch)}
    for velocity_type in eval_model.VELOCITY_TYPES:
        selected=[row for row in rows if row["velocity_type"]==velocity_type]
        item[f"{velocity_type}_total"]=float(np.mean([row["total_loss"] for row in selected]))
        item[f"{velocity_type}_particle"]=float(np.mean([row["particle_loss"] for row in selected]))
        item[f"{velocity_type}_grid_velocity"]=float(np.mean([row["grid_velocity_loss"] for row in selected]))
        item[f"{velocity_type}_grid_density"]=float(np.mean([row["grid_density_loss"] for row in selected]))
    item["all_total"]=float(np.mean([row["total_loss"] for row in rows]))
    return item


def write_report(report):
    lines=[
        "# Overfit Check",
        "",
        f"seed: `{report['seed']}`",
        f"samples_per_resolution: `{report['samples_per_resolution']}`",
        f"resolutions: `{report['resolutions']}`",
        f"velocity_types: `{report['velocity_types']}`",
        f"checkpoint_count: `{report['checkpoint_count']}`",
        "",
        "| metric | best epoch | best value | last epoch | last value | last/best |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("iid_total","ood_total","all_total"):
        best=report["best"][key]
        last=report["last"]
        ratio=last[key]/max(best[key],1.0e-30)
        lines.append(
            f"| {key} | {best['epoch']} | {best[key]:.6e} | "
            f"{last['epoch']} | {last[key]:.6e} | {ratio:.6f} |"
        )
    lines.extend([
        "",
        "| epoch | iid_total | ood_total | all_total |",
        "| ---: | ---: | ---: | ---: |",
    ])
    show_epochs=set()
    for item in report["summary"]:
        epoch=item["epoch"]
        if epoch==1 or epoch==500 or epoch%4000==0 or epoch==report["last"]["epoch"]:
            show_epochs.add(epoch)
    for key in ("iid_total","ood_total","all_total"):
        show_epochs.add(report["best"][key]["epoch"])
    for item in report["summary"]:
        if item["epoch"] in show_epochs:
            lines.append(
                f"| {item['epoch']} | {item['iid_total']:.6e} | "
                f"{item['ood_total']:.6e} | {item['all_total']:.6e} |"
            )
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def check_overfit(device=DEVICE):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    checkpoints=list_checkpoints()
    samples=create_samples()
    wp.init()
    model=train.create_model(device,np.random.default_rng(train.SEED+1))
    rows=[]
    summary=[]
    start=time.perf_counter()
    for index,(epoch,path) in enumerate(checkpoints):
        eval_model.load_attention_checkpoint(model,path)
        epoch_rows=[]
        for sample_index,sample in enumerate(samples):
            pred_particle,pred_grid=eval_model.evaluate_attention(model,sample,device)
            metrics=eval_model.compute_metrics(pred_particle,pred_grid,sample)
            row={
                "epoch":int(epoch),
                "checkpoint":path,
                "velocity_type":sample["velocity_type"],
                "grid_len":int(sample["grid_len"]),
                "sample_index":int(sample_index),
            }
            row.update(metrics)
            rows.append(row)
            epoch_rows.append(row)
        item=summarize_epoch(epoch_rows,epoch)
        summary.append(item)
        print(
            f"overfit epoch={epoch},iid={item['iid_total']:.6e},"
            f"ood={item['ood_total']:.6e},all={item['all_total']:.6e},"
            f"progress={index+1}/{len(checkpoints)}"
        )
    best={
        "iid_total":min(summary,key=lambda item:item["iid_total"]),
        "ood_total":min(summary,key=lambda item:item["ood_total"]),
        "all_total":min(summary,key=lambda item:item["all_total"]),
    }
    report={
        "seed":SEED,
        "samples_per_resolution":SAMPLES_PER_RESOLUTION,
        "resolutions":[int(item) for item in eval_model.EVAL_RESOLUTIONS],
        "velocity_types":list(eval_model.VELOCITY_TYPES),
        "checkpoint_count":len(checkpoints),
        "rows":rows,
        "summary":summary,
        "best":best,
        "last":summary[-1],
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
    check_overfit()
