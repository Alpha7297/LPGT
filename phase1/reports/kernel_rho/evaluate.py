import json
import os
import sys
import time

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"../.."))
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

from random_points.generate import SET_COUNT,load_point_sets


OUTPUT_DIR=os.path.dirname(os.path.abspath(__file__))
TRAIN_RESOLUTIONS=(40,48,56,64,72)
SETS_PER_RESOLUTION=8
SEED=20260707
MASS_MEAN=1.5
MASS_STD=1.0/6.0
MASS_MIN=1.0
MASS_MAX=2.0
RHO0=1.0
GAUSSIAN_SIGMA_H=1.0
SUPPORT_RADII=(1.0,1.5,2.0,2.5)
KERNEL_NAMES=(
    "top_hat",
    "tent",
    "epanechnikov",
    "biweight",
    "quadratic_bspline",
    "cubic_bspline",
)


def kernel_top_hat(value,radius):
    absolute=np.abs(value)
    return np.where(absolute<radius,0.5/radius,0.0)


def kernel_tent(value,radius):
    absolute=np.abs(value)
    normalized=absolute/radius
    return np.where(absolute<radius,(1.0-normalized)/radius,0.0)


def kernel_epanechnikov(value,radius):
    absolute=np.abs(value)
    normalized=value/radius
    return np.where(
        absolute<radius,
        0.75*(1.0-normalized*normalized)/radius,
        0.0,
    )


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


def standard_cubic_bspline(value):
    absolute=np.abs(value)
    inner=absolute<1.0
    outer=(absolute>=1.0)&(absolute<2.0)
    result=np.zeros_like(value,dtype=np.float64)
    result[inner]=(
        2.0/3.0
        -absolute[inner]*absolute[inner]
        +0.5*absolute[inner]*absolute[inner]*absolute[inner]
    )
    result[outer]=(2.0-absolute[outer])**3/6.0
    return result


def kernel_cubic_bspline(value,radius):
    scaled=2.0*value/radius
    return 2.0*standard_cubic_bspline(scaled)/radius


KERNELS={
    "top_hat":kernel_top_hat,
    "tent":kernel_tent,
    "epanechnikov":kernel_epanechnikov,
    "biweight":kernel_biweight,
    "quadratic_bspline":kernel_quadratic_bspline,
    "cubic_bspline":kernel_cubic_bspline,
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
    return eta/np.sum(eta)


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
    return grid_mass*float(grid_len*grid_len)


def gaussian_reference_density(points,masses,grid_len,sigma_h):
    scaled=points.astype(np.float64)*float(grid_len)-0.5
    grid_ids=np.arange(grid_len,dtype=np.float64)
    dx=grid_ids[:,None]-scaled[None,:,0]
    dy=grid_ids[:,None]-scaled[None,:,1]
    dx-=np.rint(dx/float(grid_len))*float(grid_len)
    dy-=np.rint(dy/float(grid_len))*float(grid_len)
    wx=np.exp(-0.5*(dx/sigma_h)**2)
    wy=np.exp(-0.5*(dy/sigma_h)**2)
    wx/=np.sum(wx,axis=0,keepdims=True)
    wy/=np.sum(wy,axis=0,keepdims=True)
    grid_mass=(wy*masses[None,:])@wx.T
    return (grid_mass*float(grid_len*grid_len)).reshape(-1)


def density_metrics(density,reference):
    error=density-reference
    relative_error=error/np.maximum(np.abs(reference),1.0e-12)
    return {
        "mse":float(np.mean(relative_error*relative_error)),
        "rms":float(np.sqrt(np.mean(relative_error*relative_error))),
        "mae":float(np.mean(np.abs(relative_error))),
        "max_abs":float(np.max(np.abs(relative_error))),
        "abs_rms":float(np.sqrt(np.mean(error*error))),
        "density_min":float(np.min(density)),
        "density_max":float(np.max(density)),
        "reference_min":float(np.min(reference)),
        "reference_max":float(np.max(reference)),
        "mass_error":float(abs(np.mean(density)-np.mean(reference))),
        "cell_count":float(density.shape[0]),
    }


def merge_metrics(metric_list):
    keys=(
        "mse","rms","mae","max_abs","abs_rms","density_min",
        "density_max","reference_min","reference_max","mass_error"
    )
    merged={}
    for key in keys:
        values=np.asarray([item[key] for item in metric_list],dtype=np.float64)
        if key=="max_abs" or key=="density_max" or key=="reference_max":
            merged[key]=float(np.max(values))
        elif key=="density_min" or key=="reference_min":
            merged[key]=float(np.min(values))
        else:
            merged[key]=float(np.mean(values))
    merged["sample_count"]=len(metric_list)
    return merged


def evaluate():
    rng=np.random.default_rng(SEED)
    sample_cache={}
    for grid_len in TRAIN_RESOLUTIONS:
        point_sets=load_point_sets(grid_len)
        use_count=min(SETS_PER_RESOLUTION,SET_COUNT,point_sets.shape[0])
        samples=[]
        for set_id in range(use_count):
            translation=rng.random(2).astype(np.float64)
            points=np.mod(np.asarray(point_sets[set_id],dtype=np.float64)+translation,1.0)
            masses=sample_masses(rng,points.shape[0])
            reference=gaussian_reference_density(
                points,masses,grid_len,GAUSSIAN_SIGMA_H
            )
            samples.append({
                "set_id":int(set_id),
                "translation":translation.tolist(),
                "points":points,
                "masses":masses,
                "reference":reference,
            })
        sample_cache[grid_len]=samples

    per_case={}
    per_resolution={}
    for kernel_name in KERNEL_NAMES:
        for radius in SUPPORT_RADII:
            case_key=f"{kernel_name}_R{radius:.1f}"
            all_metrics=[]
            per_resolution[case_key]={}
            for grid_len,samples in sample_cache.items():
                resolution_metrics=[]
                for sample in samples:
                    density=scatter_density(
                        sample["points"],sample["masses"],grid_len,kernel_name,radius
                    )
                    metrics=density_metrics(density,sample["reference"])
                    resolution_metrics.append(metrics)
                    all_metrics.append(metrics)
                per_resolution[case_key][str(grid_len)]=merge_metrics(
                    resolution_metrics
                )
            per_case[case_key]=merge_metrics(all_metrics)
            per_case[case_key]["kernel"]=kernel_name
            per_case[case_key]["support_radius"]=radius
    return {
        "config":{
            "train_resolutions":TRAIN_RESOLUTIONS,
            "sets_per_resolution":SETS_PER_RESOLUTION,
            "seed":SEED,
            "mass_distribution":"TruncNormal(mean=1.5,std=1/6,min=1,max=2),normalized_total_mass=1",
            "ground_truth":"periodic_global_gaussian",
            "gaussian_sigma_h":GAUSSIAN_SIGMA_H,
            "support_radii":SUPPORT_RADII,
            "kernels":KERNEL_NAMES,
            "error_reference":"relative_to_gaussian_ground_truth",
            "candidate_kernel_normalization":"per_particle_discrete_normalization",
        },
        "per_case":per_case,
        "per_resolution":per_resolution,
    }


def format_float(value):
    return f"{value:.6e}"


def make_summary_rows(results):
    rows=sorted(
        results["per_case"].values(),
        key=lambda item:(item["rms"],item["mass_error"]),
    )
    lines=[
        "| rank | kernel | R/h | rel RMS | rel MAE | rel max | abs RMS | mass error |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank,item in enumerate(rows,1):
        lines.append(
            "| "
            f"{rank} | {item['kernel']} | {item['support_radius']:.1f} | "
            f"{format_float(item['rms'])} | {format_float(item['mae'])} | "
            f"{format_float(item['max_abs'])} | {format_float(item['abs_rms'])} | "
            f"{format_float(item['mass_error'])} |"
        )
    return "\n".join(lines)


def make_best_per_resolution_rows(results):
    lines=[
        "| resolution | best kernel | R/h | rel RMS | rel MAE | abs RMS | mass error |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for grid_len in TRAIN_RESOLUTIONS:
        candidates=[]
        for case_key,case in results["per_case"].items():
            metrics=results["per_resolution"][case_key][str(grid_len)]
            candidates.append((metrics["rms"],metrics["mass_error"],case,metrics))
        candidates.sort(key=lambda item:(item[0],item[1]))
        _,_,case,metrics=candidates[0]
        lines.append(
            "| "
            f"{grid_len} | {case['kernel']} | {case['support_radius']:.1f} | "
            f"{format_float(metrics['rms'])} | {format_float(metrics['mae'])} | "
            f"{format_float(metrics['abs_rms'])} | {format_float(metrics['mass_error'])} |"
        )
    return "\n".join(lines)


def make_report(results,elapsed):
    config=results["config"]
    best=min(
        results["per_case"].values(),
        key=lambda item:(item["rms"],item["mass_error"]),
    )
    lines=[
        "# Kernel Density 误差实验",
        "",
        "## 结论",
        "",
        (
            "在本实验设置下，按全分辨率平均 RMS 排序，最小 density "
            f"误差来自 `{best['kernel']}`，支撑半径 `R/h={best['support_radius']:.1f}`。"
        ),
        "",
        "该实验把全局周期 Gaussian density 作为 ground truth，比较不同 compact kernel 和支撑半径对该 ground truth 的逼近误差，不涉及 attention 模型训练。",
        "",
        "## 实验设置",
        "",
        f"- 训练分辨率：`{list(config['train_resolutions'])}`。",
        f"- 每个分辨率使用已有随机点集数量：`{config['sets_per_resolution']}`。",
        "- 每个点集施加一次随机周期平移。",
        "- 粒子相对质量按 `TruncNormal(mean=1.5,std=1/6,min=1,max=2)` 采样，并归一化到总质量 `1`。",
        f"- ground truth：全局支撑的周期 Gaussian kernel，`sigma/h={config['gaussian_sigma_h']}`。",
        "- 待比较 density：cell center 上的 compact kernel scatter，且对每个粒子的离散 stencil 权重归一化。",
        "- density 误差相对 Gaussian ground truth 统计。",
        f"- 支撑半径 `R/h`：`{list(config['support_radii'])}`。",
        f"- kernel：`{list(config['kernels'])}`。",
        f"- 随机种子：`{config['seed']}`。",
        f"- 运行时间：`{elapsed:.3f}s`。",
        "",
        "## 全分辨率平均结果",
        "",
        make_summary_rows(results),
        "",
        "## 每个分辨率的最优组合",
        "",
        make_best_per_resolution_rows(results),
        "",
        "## 指标定义",
        "",
        "- `rel RMS`：`sqrt(mean(((rho-rho_gt)/rho_gt)^2))`。",
        "- `rel MAE`：`mean(abs((rho-rho_gt)/rho_gt))`。",
        "- `rel max`：所有样本和 cell 上的最大相对误差绝对值。",
        "- `abs RMS`：`sqrt(mean((rho-rho_gt)^2))`。",
        "- `mass error`：`abs(mean(rho)-mean(rho_gt))`，等价于单位周期域上的总质量误差。",
        "",
        "## 解释",
        "",
        "由于训练设置中粒子质量是随机的，单个样本的局部密度不应被假设为常数 `1`。这里用全局周期 Gaussian 作为平滑 reference，误差反映 compact kernel 在随机质量和抖动点集下逼近该 reference 的能力。",
        "",
        "不同支撑半径的 tradeoff 是：小半径更局部但更难逼近 Gaussian 平滑结果，大半径更接近全局平滑但会增加邻域成本。后续训练如果把 density 作为 grid encoder 输入，应优先选择相对误差较低且质量误差小的组合。",
        "",
    ]
    return "\n".join(lines)


def main():
    start=time.perf_counter()
    results=evaluate()
    elapsed=time.perf_counter()-start
    results["elapsed_seconds"]=elapsed
    json_path=os.path.join(OUTPUT_DIR,"results.json")
    report_path=os.path.join(OUTPUT_DIR,"report.md")
    with open(json_path,"w",encoding="utf-8") as file:
        json.dump(results,file,ensure_ascii=False,indent=2)
        file.write("\n")
    with open(report_path,"w",encoding="utf-8") as file:
        file.write(make_report(results,elapsed))
    print(f"results={json_path}")
    print(f"report={report_path}")
    print(f"elapsed={elapsed:.3f}s")


if __name__=="__main__":
    main()
