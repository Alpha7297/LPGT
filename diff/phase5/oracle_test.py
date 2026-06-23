import os
import sys


PHASE5_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE5_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
REPORT_PATH=os.path.join(PHASE5_DIR,"oracle_test.md")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np
import warp as wp

from diff.phase2 import train as phase2_train
from diff.phase3 import model2 as apic_model
from diff.phase3 import model3 as hessian_model


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=288
TEST_GRID_RESOLUTIONS=(32,40,44,48,52,56,60,64,72)
LOG_INTERVAL=9
MASS_EPS=1.0e-8
HESSIAN_EIGEN_TOLERANCE=1.0e-6
HESSIAN_RANK_TOLERANCE=1.0e-5
HESSIAN_CONDITION_RATIO_MIN=1.0e-5
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)


def evaluate_oracle_velocity_gradient(positions,field):
    positions=np.asarray(positions,dtype=np.float64)
    wave_vectors=field["wave_vectors"].astype(np.float64)
    amplitudes=field["amplitudes"].astype(np.float64)
    phases=field["phases"].astype(np.float64)
    theta=2.0*np.pi*np.matmul(positions,wave_vectors.T)+phases
    cosine=np.cos(theta)
    k_x=wave_vectors[:,0]
    k_y=wave_vectors[:,1]
    factor=field["gamma"]*(2.0*np.pi)**2*amplitudes
    gradient=np.empty((len(positions),2,2),dtype=np.float64)
    gradient[:,0,0]=np.sum(
        -factor*k_y*k_x*cosine,axis=-1
    )
    gradient[:,0,1]=np.sum(
        -factor*k_y*k_y*cosine,axis=-1
    )
    gradient[:,1,0]=np.sum(
        factor*k_x*k_x*cosine,axis=-1
    )
    gradient[:,1,1]=np.sum(
        factor*k_x*k_y*cosine,axis=-1
    )
    return gradient.astype(np.float32)


class OracleP2GState:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.grid_size=1.0/grid_len
        self.num_grids=grid_len*grid_len
        self.num_particles=(
            phase2_train.PARTICLES_PER_CELL*self.num_grids
        )
        self.mass=phase2_train.RHO0/self.num_particles
        self.grid_pos=wp.array(
            phase2_train.GRID_POSITIONS[grid_len],
            dtype=wp.vec2,device=self.device,
        )
        self.particle_pos=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.grid_idx=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.initial_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.oracle_particle_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.oracle_affine=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.hessian_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.hessian_coefficients=wp.empty(
            self.num_particles,dtype=hessian_model.Mat26,device=self.device
        )
        self.hessian_rank=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.hessian_ratio=wp.empty(
            self.num_particles,dtype=float,device=self.device
        )

    def set_sample(
        self,positions,grid_velocity,particle_velocity,particle_affine
    ):
        self.particle_pos.assign(positions)
        self.initial_grid_velocity.assign(grid_velocity)
        self.oracle_particle_velocity.assign(particle_velocity)
        self.oracle_affine.assign(particle_affine)
        wp.launch(
            phase2_train.compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_size,
                self.grid_len,self.num_particles,self.num_grids,
                self.num_particles,
            ],
            device=self.device,
        )

    def hessian_condition(self):
        wp.launch(
            hessian_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.hessian_velocity,
                self.hessian_coefficients,self.hessian_rank,
                self.hessian_ratio,self.grid_size,self.grid_len,
                self.num_grids,HESSIAN_EIGEN_TOLERANCE,
                HESSIAN_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        ranks=self.hessian_rank.numpy()
        ratios=self.hessian_ratio.numpy()
        finite=np.isfinite(ratios)
        valid=(
            (ranks==6)&finite
            &(ratios>=HESSIAN_CONDITION_RATIO_MIN)
        )
        return bool(np.all(valid))

    def run(self):
        hessian_valid=self.hessian_condition()
        self.grid_mass.zero_()
        self.grid_momentum.zero_()
        wp.launch(
            apic_model.P2G,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.oracle_particle_velocity,
                self.oracle_affine,self.grid_idx,self.grid_pos,
                self.grid_mass,self.grid_momentum,self.mass,
                self.grid_size,self.grid_len,self.num_grids,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        return self.grid_velocity,self.grid_mass,hessian_valid


def grid_error(velocity,target_velocity,grid_mass):
    difference=(
        velocity.numpy().astype(np.float64)
        -target_velocity.astype(np.float64)
    )/phase2_train.U_REF
    squared=np.sum(difference*difference,axis=-1)
    mass=grid_mass.numpy().astype(np.float64)
    return float(np.sum(mass*squared)/(np.sum(mass)+MASS_EPS))


def create_metrics():
    return {resolution:[] for resolution in TEST_GRID_RESOLUTIONS}


def mean(values):
    return float(np.mean(values,dtype=np.float64)) if values else float("nan")


def summarize(metrics,resolutions=TEST_GRID_RESOLUTIONS):
    values=[
        mean(metrics[resolution])
        for resolution in resolutions if metrics[resolution]
    ]
    return {
        "samples":sum(len(metrics[resolution]) for resolution in resolutions),
        "P2G":mean(values),
    }


def evaluate_dataset(dataset_name,high_wave_vectors,device,sample_count):
    rng=np.random.default_rng(TEST_SEED)
    state_cache={}
    full_metrics=create_metrics()
    hessian_valid_metrics=create_metrics()
    maximum_oracle_divergence=0.0
    for sample_index in range(sample_count):
        grid_len=TEST_GRID_RESOLUTIONS[
            sample_index%len(TEST_GRID_RESOLUTIONS)
        ]
        if grid_len not in state_cache:
            state_cache[grid_len]=OracleP2GState(device,grid_len)
        state=state_cache[grid_len]
        _,positions=phase2_train.sample_initial_positions(rng,grid_len)
        field=phase2_train.sample_fourier_field(rng,high_wave_vectors)
        target_grid_velocity=phase2_train.evaluate_fourier_field(
            phase2_train.GRID_POSITIONS[grid_len],field
        )
        oracle_particle_velocity=phase2_train.evaluate_fourier_field(
            positions,field
        )
        oracle_affine=evaluate_oracle_velocity_gradient(positions,field)
        maximum_oracle_divergence=max(
            maximum_oracle_divergence,
            float(np.max(np.abs(
                oracle_affine[:,0,0]+oracle_affine[:,1,1]
            ))),
        )
        state.set_sample(
            positions,target_grid_velocity,oracle_particle_velocity,
            oracle_affine,
        )
        grid_velocity,grid_mass,hessian_valid=state.run()
        error=grid_error(
            grid_velocity,target_grid_velocity,grid_mass
        )
        full_metrics[grid_len].append(error)
        if hessian_valid:
            hessian_valid_metrics[grid_len].append(error)
        completed=sample_index+1
        if completed%LOG_INTERVAL==0 or completed==sample_count:
            print(
                f"dataset={dataset_name},sample={completed}/{sample_count},"
                f"grid={grid_len}x{grid_len}"
            )
    full_summary=summarize(full_metrics)
    valid_summary=summarize(hessian_valid_metrics)
    print(
        f"result={dataset_name},subset=full,samples={full_summary['samples']},"
        f"E_P2G={full_summary['P2G']:.8e}"
    )
    print(
        f"result={dataset_name},subset=Hessian_valid,"
        f"samples={valid_summary['samples']},"
        f"E_P2G={valid_summary['P2G']:.8e}"
    )
    return {
        "full":full_metrics,
        "hessian_valid":hessian_valid_metrics,
        "maximum_oracle_divergence":maximum_oracle_divergence,
    }


def format_value(value):
    return f"{value:.8e}" if np.isfinite(value) else "—"


def report_table_rows(dataset_name,subset_name,metrics):
    return [
        f"| {dataset_name} | {subset_name} | {resolution} | "
        f"{len(metrics[resolution])} | "
        f"{format_value(mean(metrics[resolution]))} |"
        for resolution in TEST_GRID_RESOLUTIONS
    ]


def write_report(results,sample_count):
    summaries=[]
    detail_rows=[]
    valid_counts=[]
    for dataset_name,dataset in results.items():
        full_summary=summarize(dataset["full"])
        valid_summary=summarize(dataset["hessian_valid"])
        valid_counts.append(valid_summary["samples"])
        summaries.extend((
            f"| {dataset_name} | 全样本 | {full_summary['samples']} | "
            f"{format_value(full_summary['P2G'])} |",
            f"| {dataset_name} | Hessian有效 | {valid_summary['samples']} | "
            f"{format_value(valid_summary['P2G'])} |",
        ))
        detail_rows.extend(
            report_table_rows(dataset_name,"全样本",dataset["full"])
        )
        detail_rows.extend(report_table_rows(
            dataset_name,"Hessian有效",dataset["hessian_valid"]
        ))
    if len(set(valid_counts))!=1:
        raise RuntimeError(
            f"Hessian-valid sample counts differ by dataset: {valid_counts}"
        )
    valid_count=valid_counts[0]
    skipped=sample_count-valid_count
    skip_rate=100.0*skipped/sample_count
    iid_full=summarize(results["IID"]["full"])["P2G"]
    iid_valid=summarize(results["IID"]["hessian_valid"])["P2G"]
    ood_full=summarize(results["Fourier OOD"]["full"])["P2G"]
    ood_valid=summarize(results["Fourier OOD"]["hessian_valid"])["P2G"]
    iid_subset_change=100.0*(iid_valid/iid_full-1.0)
    ood_subset_change=100.0*(ood_valid/ood_full-1.0)
    ood_full_change=100.0*(ood_full/iid_full-1.0)
    ood_valid_change=100.0*(ood_valid/iid_valid-1.0)
    ood_higher_resolutions=[
        resolution for resolution in TEST_GRID_RESOLUTIONS
        if mean(results["Fourier OOD"]["full"][resolution])
        >mean(results["IID"]["full"][resolution])
    ]
    ood_lower_resolutions=[
        resolution for resolution in TEST_GRID_RESOLUTIONS
        if resolution not in ood_higher_resolutions
    ]
    maximum_divergence=max(
        dataset["maximum_oracle_divergence"]
        for dataset in results.values()
    )
    lines=[
        "# Phase 5 Oracle Particle State P2G测试",
        "",
        "## 1. 结论",
        "",
        "粒子平移速度和APIC affine矩阵均由生成样本的解析Fourier场"
        "直接给出，不使用任何learned模型或checkpoint。",
        "",
        f"每个数据集测试{sample_count}个样本，其中Hessian有效样本"
        f"{valid_count}个，排除{skipped}个，排除率为{skip_rate:.2f}%。",
        "",
        "| 数据集 | 统计范围 | 样本数 | $E_{P2G}^{oracle}$ |",
        "| --- | --- | ---: | ---: |",
        *summaries,
        "",
        f"Hessian有效子集相对全样本的误差变化为：IID "
        f"`{iid_subset_change:+.2f}%`，Fourier OOD "
        f"`{ood_subset_change:+.2f}%`。",
        f"Fourier OOD相对IID的误差变化为：全样本 "
        f"`{ood_full_change:+.2f}%`，Hessian有效子集 "
        f"`{ood_valid_change:+.2f}%`。",
        f"逐分辨率并非统一趋势：全样本中OOD在"
        f"`{','.join(str(value) for value in ood_higher_resolutions)}`"
        f"分辨率误差更高，在"
        f"`{','.join(str(value) for value in ood_lower_resolutions)}`"
        "分辨率误差更低。因此九分辨率平均后的OOD误差更低，不能解释为"
        "OOD连续场整体更容易；该指标还受到离散grid分辨率与Fourier"
        "波数关系的影响。",
        "",
        "即使粒子速度和一阶梯度完全准确，单次APIC P2G对一般Fourier场"
        "也不会严格零误差：APIC只在粒子附近使用一阶Taylor形式，仍存在"
        "场曲率截断和粒子到grid离散投影误差。",
        "",
        "聚合值先在每个grid分辨率内求样本均值，再对九个grid分辨率"
        "做算术平均，与Phase 3口径一致。",
        "",
        "## 2. 测试流程",
        "",
        "$$",
        "v_p^{oracle}=u^{exact}(r_p),\\qquad",
        "C_p^{oracle}=\\nabla u^{exact}(r_p),",
        "$$",
        "",
        "$$",
        "(v_p^{oracle},C_p^{oracle})"
        "\\xrightarrow{APIC\\ P2G}u_g^{oracle}.",
        "$$",
        "",
        "解析速度与梯度均对生成样本的Fourier表达式逐mode直接求值，"
        "不使用grid插值、有限差分或局部拟合。粒子位置保持不动。",
        "",
        "Hessian有效子集沿用Phase 3二阶局部基判定：每个粒子的"
        "$6\\times6$矩矩阵数值秩均为6，且最小/最大特征值比不低于"
        f"${HESSIAN_CONDITION_RATIO_MIN:.0e}$。该判定只筛选统计子集，"
        "不参与oracle APIC P2G。",
        "",
        f"解析梯度在全部测试粒子上的最大离散散度残差为"
        f"`{maximum_divergence:.8e}`。",
        "",
        "误差定义为：",
        "",
        "$$",
        "E_{P2G}^{oracle}=\\frac{\\sum_gm_g"
        "\\left\\|\\frac{u_g^{oracle}-u_g^{exact}}{u_0}"
        "\\right\\|_2^2}{\\sum_gm_g+\\epsilon}.",
        "$$",
        "",
        "## 3. 逐分辨率结果",
        "",
        "| 数据集 | 统计范围 | grid | 样本数 | $E_{P2G}^{oracle}$ |",
        "| --- | --- | ---: | ---: | ---: |",
        *detail_rows,
        "",
        "## 4. 固定设置",
        "",
        f"- device：`{DEVICE}`",
        f"- seed：`{TEST_SEED}`",
        f"- 每个数据集样本数：`{sample_count}`",
        "- grid分辨率：`32,40,44,48,52,56,60,64,72`",
        "- IID高频范围：$5\\leq|k|\\leq16$",
        "- Fourier OOD高频范围：$17\\leq|k|\\leq20$",
        f"- Hessian condition ratio下限：`{HESSIAN_CONDITION_RATIO_MIN}`",
        "",
    ]
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
    print(f"saved={REPORT_PATH}")


def main(sample_count=TEST_SAMPLE_COUNT):
    if sample_count<=0:
        raise ValueError("sample_count must be positive")
    results={
        "IID":evaluate_dataset(
            "IID",phase2_train.HIGH_WAVE_VECTORS,DEVICE,sample_count
        ),
        "Fourier OOD":evaluate_dataset(
            "Fourier OOD",OOD_HIGH_WAVE_VECTORS,DEVICE,sample_count
        ),
    }
    write_report(results,sample_count)


if __name__=="__main__":
    main()
