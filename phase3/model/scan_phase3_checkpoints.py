import csv
import json
import os
import time

import numpy as np

from model import train
from model import eval
import warp as wp


OUTPUT_DIR=os.path.join(train.OUTPUT_DIR,"checkpoint_scan")
RESULT_PATH=os.path.join(OUTPUT_DIR,"checkpoint_scan.json")
CSV_PATH=os.path.join(OUTPUT_DIR,"checkpoint_scan.csv")
SAMPLES_PER_RESOLUTION=2
SEED=20260711


def checkpoint_paths():
    paths=[]
    for name in sorted(os.listdir(train.CHECKPOINT_DIR)):
        if not name.endswith(".npz"):
            continue
        if name=="model_latest.npz":
            continue
        paths.append(os.path.join(train.CHECKPOINT_DIR,name))
    return paths


def mean(values):
    return float(sum(values)/len(values))


def make_samples():
    rng=np.random.default_rng(SEED)
    samples=[]
    for kernel_choice in train.TRANSFER_KERNELS:
        for velocity_type in eval.VELOCITY_TYPES:
            for grid_len in eval.EVAL_RESOLUTIONS:
                for sample_index in range(SAMPLES_PER_RESOLUTION):
                    sample=eval.create_eval_sample(
                        rng,int(grid_len),velocity_type,kernel_choice
                    )
                    sample["sample_index"]=sample_index
                    samples.append(sample)
    return samples


def scan_baseline(samples,model_name,runner,device):
    vals=[]
    iid=[]
    ood=[]
    for sample in samples:
        pred=runner(sample,device)
        loss=eval.compute_grid_metrics(pred,sample)["grid_velocity_loss"]
        vals.append(loss)
        if sample["velocity_type"]=="iid":
            iid.append(loss)
        else:
            ood.append(loss)
    return {
        "model":model_name,
        "Lu":mean(vals),
        "Lu_iid":mean(iid),
        "Lu_ood":mean(ood),
    }


def scan_checkpoint(path,samples,device):
    model=train.create_model(device,np.random.default_rng(train.SEED+1))
    epoch=train.load_checkpoint(model,path)
    vals=[]
    iid=[]
    ood=[]
    by_kernel={name:[] for name,_ in train.TRANSFER_KERNELS}
    for sample in samples:
        pred=eval.run_attention_oracle(model,sample,device)
        loss=eval.compute_grid_metrics(pred,sample)["grid_velocity_loss"]
        vals.append(loss)
        by_kernel[sample["kernel_name"]].append(loss)
        if sample["velocity_type"]=="iid":
            iid.append(loss)
        else:
            ood.append(loss)
    row={
        "epoch":int(epoch),
        "path":path,
        "Lu":mean(vals),
        "Lu_iid":mean(iid),
        "Lu_ood":mean(ood),
    }
    for kernel_name,kernel_vals in by_kernel.items():
        row["Lu_"+kernel_name]=mean(kernel_vals)
    return row


def write_report(summary,rows):
    report_path=os.path.join(OUTPUT_DIR,"report.md")
    lines=[
        "# Phase3 Checkpoint Scan",
        "",
        f"samples: `{summary['sample_count']}`",
        f"samples_per_resolution: `{summary['samples_per_resolution']}`",
        f"kernels: `{summary['kernels']}`",
        f"resolutions: `{summary['resolutions']}`",
        f"velocity_types: `{summary['velocity_types']}`",
        "",
        "## Baselines",
        "",
        "| model | Lu | IID Lu | OOD Lu |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in summary["baselines"]:
        lines.append(
            f"| {row['model']} | {row['Lu']:.6e} | "
            f"{row['Lu_iid']:.6e} | {row['Lu_ood']:.6e} |"
        )
    lines.extend([
        "",
        "## Attention Checkpoints",
        "",
        "| epoch | Lu | IID Lu | OOD Lu |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['epoch']} | {row['Lu']:.6e} | "
            f"{row['Lu_iid']:.6e} | {row['Lu_ood']:.6e} |"
        )
    lines.extend([
        "",
        "## Summary",
        "",
        f"first_epoch: `{summary['first']['epoch']}`, Lu=`{summary['first']['Lu']:.6e}`",
        f"best_epoch: `{summary['best']['epoch']}`, Lu=`{summary['best']['Lu']:.6e}`",
        f"last_epoch: `{summary['last']['epoch']}`, Lu=`{summary['last']['Lu']:.6e}`",
        f"relative_improvement_first_to_best: `{summary['relative_improvement_first_to_best']:.6e}`",
        f"relative_improvement_first_to_last: `{summary['relative_improvement_first_to_last']:.6e}`",
    ])
    with open(report_path,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def main(device=train.DEVICE):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    wp.init()
    paths=checkpoint_paths()
    samples=make_samples()
    print(
        f"checkpoints={len(paths)},samples={len(samples)},"
        f"kernels={[item[0] for item in train.TRANSFER_KERNELS]}"
    )
    baselines=[
        scan_baseline(samples,"pic_oracle",eval.run_pic_oracle,device),
        scan_baseline(samples,"apic_oracle",eval.run_apic_oracle,device),
        scan_baseline(samples,"polypic_oracle",eval.run_polypic_oracle,device),
    ]
    for row in baselines:
        print(
            f"baseline={row['model']},Lu={row['Lu']:.6e},"
            f"IID={row['Lu_iid']:.6e},OOD={row['Lu_ood']:.6e}"
        )
    rows=[]
    start=time.perf_counter()
    for path in paths:
        row=scan_checkpoint(path,samples,device)
        rows.append(row)
        print(
            f"epoch={row['epoch']},Lu={row['Lu']:.6e},"
            f"IID={row['Lu_iid']:.6e},OOD={row['Lu_ood']:.6e}"
        )
    rows.sort(key=lambda row:row["epoch"])
    first=rows[0]
    best=min(rows,key=lambda row:row["Lu"])
    last=rows[-1]
    summary={
        "sample_count":len(samples),
        "samples_per_resolution":SAMPLES_PER_RESOLUTION,
        "resolutions":[int(item) for item in eval.EVAL_RESOLUTIONS],
        "velocity_types":list(eval.VELOCITY_TYPES),
        "kernels":[item[0] for item in train.TRANSFER_KERNELS],
        "checkpoint_count":len(rows),
        "baselines":baselines,
        "first":first,
        "best":best,
        "last":last,
        "improvement_first_to_best":first["Lu"]-best["Lu"],
        "relative_improvement_first_to_best":(
            (first["Lu"]-best["Lu"])/max(first["Lu"],1.0e-30)
        ),
        "improvement_first_to_last":first["Lu"]-last["Lu"],
        "relative_improvement_first_to_last":(
            (first["Lu"]-last["Lu"])/max(first["Lu"],1.0e-30)
        ),
        "elapsed_seconds":time.perf_counter()-start,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump({"summary":summary,"rows":rows},file,ensure_ascii=False,indent=2)
        file.write("\n")
    with open(CSV_PATH,"w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_report(summary,rows)
    print(f"best_epoch={best['epoch']},best_Lu={best['Lu']:.6e}")
    print(f"results={RESULT_PATH}")
    print(f"csv={CSV_PATH}")
    return {"summary":summary,"rows":rows}


if __name__=="__main__":
    main()
