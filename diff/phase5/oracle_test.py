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

from diff import layers
from diff.phase2 import model1 as phase2_model1
from diff.phase2 import train as phase2_train
from diff.phase3 import model2 as apic_model
from diff.phase3 import model3 as hessian_model
from diff.phase3 import model4 as learned_model


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=288
TEST_GRID_RESOLUTIONS=(32,40,44,48,52,56,60,64,72)
LOG_INTERVAL=9
MASS_EPS=1.0e-8
WEIGHT_EPS=1.0e-8
HESSIAN_EIGEN_TOLERANCE=1.0e-6
HESSIAN_RANK_TOLERANCE=1.0e-5
HESSIAN_CONDITION_RATIO_MIN=1.0e-5
PHASE2_EXPECTED_UPDATE=8000
PHASE2_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase2","checkpoints","model1_8000.npz"
)
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)
METRIC_NAMES=("G2P_1","P2G_roundtrip")


def load_checkpoint(path,encoder,model,expected_update):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing checkpoint {path}")
    parameters=encoder.parameters()+model.parameters()
    with np.load(path,allow_pickle=False) as checkpoint:
        expected_keys={f"parameter_{index}" for index in range(len(parameters))}
        available_keys={
            key for key in checkpoint.files if key.startswith("parameter_")
        }
        if available_keys!=expected_keys:
            raise ValueError(
                f"Checkpoint parameter keys do not match model: {path}"
            )
        for index,parameter in enumerate(parameters):
            values=checkpoint[f"parameter_{index}"]
            if values.shape!=parameter.shape:
                raise ValueError(
                    f"Checkpoint shape mismatch for parameter_{index}:"
                    f" expected {parameter.shape},got {values.shape}"
                )
            parameter.assign(values)
        update=int(checkpoint["update"][0])
    if update!=expected_update:
        raise ValueError(
            f"Expected update {expected_update},got {update}: {path}"
        )
    print(f"loaded=checkpoint,update={update},path={path}")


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


class FrozenLearnedG2P:
    def __init__(self,device):
        self.device=wp.get_device(device)
        self.encoder=phase2_train.FeatureEncoder(
            self.device,phase2_train.TRAIN_SEED+10
        )
        self.model=phase2_model1.Model1(
            layers.MLP,self.device,phase2_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE2_CHECKPOINT,self.encoder,self.model,
            PHASE2_EXPECTED_UPDATE,
        )

    def __call__(self,state):
        grid_latent,neighbour_context=self.encoder(state)
        context=phase2_train.ModelContext(
            state,grid_latent,neighbour_context
        )
        decoder_input=context.particle_decoder_input()
        raw_output=self.model.decoder(decoder_input)
        pic_particle_velocity=wp.empty(
            state.num_particles,dtype=wp.vec2,device=self.device
        )
        raw_delta_velocity=wp.empty(
            state.num_particles,dtype=wp.vec2,device=self.device
        )
        total_delta_momentum=wp.zeros(
            (state.batch_size,2),dtype=float,device=self.device
        )
        delta_velocity=wp.empty(
            state.num_particles,dtype=wp.vec2,device=self.device
        )
        particle_velocity=wp.empty(
            state.num_particles,dtype=wp.vec2,device=self.device
        )
        wp.launch(
            learned_model.G2P,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,state.grid_idx,state.grid_pos,
                state.grid_velocity,pic_particle_velocity,state.grid_size,
                state.grid_len,state.grids_per_sample,WEIGHT_EPS,
                state.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            learned_model.decode_G2P_correction,
            dim=state.num_particles,
            inputs=[
                raw_output,raw_delta_velocity,total_delta_momentum,
                state.mass,
                phase2_train.DELTA_VELOCITY_SCALE*phase2_train.U_REF,
                state.particles_per_sample,state.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            learned_model.apply_G2P_correction,
            dim=state.num_particles,
            inputs=[
                pic_particle_velocity,raw_delta_velocity,
                total_delta_momentum,delta_velocity,particle_velocity,
                state.total_mass,MASS_EPS,state.particles_per_sample,
                state.num_particles,
            ],
            device=self.device,
        )
        return particle_velocity


class OracleTransferState:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.state=phase2_train.StudentState(self.device,1,grid_len)
        self.oracle_gradient=wp.empty(
            self.state.num_particles,dtype=wp.mat22,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.state.num_grids,dtype=float,device=self.device
        )
        self.grid_momentum=wp.zeros(
            (self.state.num_grids,2),dtype=float,device=self.device
        )
        self.grid_velocity=wp.empty(
            (self.state.num_grids,2),dtype=float,device=self.device
        )
        self.hessian_velocity=wp.empty(
            self.state.num_particles,dtype=wp.vec2,device=self.device
        )
        self.hessian_coefficients=wp.empty(
            self.state.num_particles,
            dtype=hessian_model.Mat26,device=self.device,
        )
        self.hessian_rank=wp.empty(
            self.state.num_particles,dtype=int,device=self.device
        )
        self.hessian_ratio=wp.empty(
            self.state.num_particles,dtype=float,device=self.device
        )

    def hessian_condition(self):
        wp.launch(
            hessian_model.G2P,
            dim=self.state.num_particles,
            inputs=[
                self.state.particle_pos,self.state.grid_idx,
                self.state.grid_pos,self.state.grid_velocity,
                self.hessian_velocity,self.hessian_coefficients,
                self.hessian_rank,self.hessian_ratio,
                self.state.grid_size,self.state.grid_len,
                self.state.grids_per_sample,HESSIAN_EIGEN_TOLERANCE,
                HESSIAN_RANK_TOLERANCE,self.state.num_particles,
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
        effective_ratio=np.where((ranks==6)&finite,ratios,0.0)
        return (
            bool(np.all(valid)),float(np.min(effective_ratio)),
            int(np.count_nonzero(~valid)),
        )

    def run(
        self,learned_g2p,positions,grid_velocity,target_velocity,
        oracle_gradient,
    ):
        self.state.build_reference(
            positions,grid_velocity,target_velocity
        )
        particle_velocity=learned_g2p(self.state)
        hessian_valid,minimum_ratio,invalid_particles=(
            self.hessian_condition()
        )
        self.oracle_gradient.assign(oracle_gradient)
        self.grid_mass.zero_()
        self.grid_momentum.zero_()
        wp.launch(
            apic_model.P2G,
            dim=self.state.num_particles,
            inputs=[
                self.state.particle_pos,particle_velocity,
                self.oracle_gradient,self.state.grid_idx,
                self.state.grid_pos,self.grid_mass,self.grid_momentum,
                self.state.mass,self.state.grid_size,self.state.grid_len,
                self.state.grids_per_sample,self.state.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.normalize_P2G,
            dim=self.state.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                MASS_EPS,self.state.num_grids,
            ],
            device=self.device,
        )
        return (
            particle_velocity,self.grid_velocity,self.grid_mass,
            hessian_valid,minimum_ratio,invalid_particles,
        )


def particle_error(velocity,target_velocity):
    difference=(
        velocity.numpy().astype(np.float64)
        -target_velocity.astype(np.float64)
    )/phase2_train.U_REF
    return float(np.mean(np.sum(difference*difference,axis=-1)))


def grid_error(velocity,target_velocity,grid_mass):
    difference=(
        velocity.numpy().astype(np.float64)
        -target_velocity.astype(np.float64)
    )/phase2_train.U_REF
    squared=np.sum(difference*difference,axis=-1)
    mass=grid_mass.numpy().astype(np.float64)
    return float(np.sum(mass*squared)/(np.sum(mass)+MASS_EPS))


def create_metrics():
    return {
        resolution:{metric:[] for metric in METRIC_NAMES}
        for resolution in TEST_GRID_RESOLUTIONS
    }


def record_metrics(
    entry,particle_velocity,grid_velocity,grid_mass,
    target_particle_velocity,target_grid_velocity,
):
    entry["G2P_1"].append(
        particle_error(particle_velocity,target_particle_velocity)
    )
    entry["P2G_roundtrip"].append(
        grid_error(grid_velocity,target_grid_velocity,grid_mass)
    )


def mean(values):
    return float(np.mean(values,dtype=np.float64)) if values else float("nan")


def summarize(metrics,resolutions=TEST_GRID_RESOLUTIONS):
    entries=[metrics[resolution] for resolution in resolutions]
    return {
        "samples":sum(len(entry["G2P_1"]) for entry in entries),
        **{
            metric:mean([
                mean(entry[metric]) for entry in entries if entry[metric]
            ])
            for metric in METRIC_NAMES
        },
    }


def evaluate_dataset(
    dataset_name,high_wave_vectors,learned_g2p,device,sample_count
):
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
            state_cache[grid_len]=OracleTransferState(device,grid_len)
        state=state_cache[grid_len]
        _,positions=phase2_train.sample_initial_positions(rng,grid_len)
        field=phase2_train.sample_fourier_field(rng,high_wave_vectors)
        grid_velocity=phase2_train.evaluate_fourier_field(
            phase2_train.GRID_POSITIONS[grid_len],field
        )
        target_velocity=phase2_train.evaluate_fourier_field(
            positions,field
        )
        oracle_gradient=evaluate_oracle_velocity_gradient(
            positions,field
        )
        maximum_oracle_divergence=max(
            maximum_oracle_divergence,
            float(np.max(np.abs(
                oracle_gradient[:,0,0]+oracle_gradient[:,1,1]
            ))),
        )
        output=state.run(
            learned_g2p,positions,grid_velocity,target_velocity,
            oracle_gradient,
        )
        particle_velocity,roundtrip_grid_velocity,grid_mass=(
            output[:3]
        )
        record_metrics(
            full_metrics[grid_len],particle_velocity,
            roundtrip_grid_velocity,grid_mass,target_velocity,
            grid_velocity,
        )
        hessian_valid,minimum_ratio,invalid_particles=output[3:]
        if hessian_valid:
            record_metrics(
                hessian_valid_metrics[grid_len],particle_velocity,
                roundtrip_grid_velocity,grid_mass,target_velocity,
                grid_velocity,
            )
        else:
            print(
                f"dataset={dataset_name},sample={sample_index+1},"
                f"grid={grid_len},subset=Hessian_valid,status=excluded,"
                f"minimum_ratio={minimum_ratio:.8e},"
                f"invalid_particles={invalid_particles}"
            )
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
        f"E_G2P_1={full_summary['G2P_1']:.8e},"
        f"E_P2G_roundtrip={full_summary['P2G_roundtrip']:.8e}"
    )
    print(
        f"result={dataset_name},subset=Hessian_valid,"
        f"samples={valid_summary['samples']},"
        f"E_G2P_1={valid_summary['G2P_1']:.8e},"
        f"E_P2G_roundtrip={valid_summary['P2G_roundtrip']:.8e}"
    )
    return {
        "full":full_metrics,
        "hessian_valid":hessian_valid_metrics,
        "maximum_oracle_divergence":maximum_oracle_divergence,
    }


def format_value(value):
    return f"{value:.8e}" if np.isfinite(value) else "—"


def report_table_rows(dataset_name,subset_name,metrics):
    rows=[]
    for resolution in TEST_GRID_RESOLUTIONS:
        entry=metrics[resolution]
        rows.append(
            f"| {dataset_name} | {subset_name} | {resolution} | "
            f"{len(entry['G2P_1'])} | {format_value(mean(entry['G2P_1']))} | "
            f"{format_value(mean(entry['P2G_roundtrip']))} |"
        )
    return rows


def write_report(results,sample_count):
    summaries=[]
    detail_rows=[]
    total_valid=None
    for dataset_name,dataset in results.items():
        full_summary=summarize(dataset["full"])
        valid_summary=summarize(dataset["hessian_valid"])
        if total_valid is None:
            total_valid=valid_summary["samples"]
        summaries.extend((
            f"| {dataset_name} | 全样本 | {full_summary['samples']} | "
            f"{format_value(full_summary['G2P_1'])} | "
            f"{format_value(full_summary['P2G_roundtrip'])} |",
            f"| {dataset_name} | Hessian有效 | {valid_summary['samples']} | "
            f"{format_value(valid_summary['G2P_1'])} | "
            f"{format_value(valid_summary['P2G_roundtrip'])} |",
        ))
        detail_rows.extend(
            report_table_rows(dataset_name,"全样本",dataset["full"])
        )
        detail_rows.extend(report_table_rows(
            dataset_name,"Hessian有效",dataset["hessian_valid"]
        ))
    maximum_divergence=max(
        dataset["maximum_oracle_divergence"]
        for dataset in results.values()
    )
    skipped=sample_count-total_valid
    skip_rate=100.0*skipped/sample_count
    lines=[
        "# Phase 5 Oracle Gradient Roundtrip测试",
        "",
        "## 1. 结论",
        "",
        f"每个数据集共测试{sample_count}个样本，其中Hessian有效样本"
        f"{total_valid}个，排除{skipped}个，排除率为{skip_rate:.2f}%。",
        "",
        "| 数据集 | 统计范围 | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{roundtrip}$ |",
        "| --- | --- | ---: | ---: | ---: |",
        *summaries,
        "",
        "聚合值先在每个grid分辨率内求样本均值，再对有样本的grid分辨率"
        "做算术平均，与Phase 3的汇总口径一致。",
        "",
        "## 2. 测试流程",
        "",
        "固定使用`outputs/phase2/checkpoints/model1_8000.npz`，执行：",
        "",
        "$$",
        "u_g^{exact}\\xrightarrow{Learned\\ G2P}v_p^{learned},\\qquad",
        "C_p^{oracle}=\\nabla u^{exact}(r_p),\\qquad",
        "(v_p^{learned},C_p^{oracle})\\xrightarrow{APIC\\ P2G}u_g^{rt}.",
        "$$",
        "",
        "Learned G2P只输出粒子平移速度；APIC affine矩阵不由网络预测，"
        "而是直接对生成该样本的解析Fourier速度场求导。粒子位置保持不动。",
        "",
        "Hessian有效子集沿用Phase 3二阶局部基的判定：每个粒子的"
        "$6\\times6$矩矩阵数值秩均为6，且最小/最大特征值比不低于"
        f"${HESSIAN_CONDITION_RATIO_MIN:.0e}$。该判定只筛选统计子集，"
        "不会影响全样本的oracle-gradient APIC P2G。",
        "",
        f"解析梯度在全部测试粒子上的最大离散散度残差为"
        f"`{maximum_divergence:.8e}`。",
        "",
        "误差定义为：",
        "",
        "$$",
        "E_{G2P}^{(1)}=\\frac{1}{N_p}\\sum_p"
        "\\left\\|\\frac{v_p^{learned}-u^{exact}(r_p)}{u_0}"
        "\\right\\|_2^2,",
        "$$",
        "",
        "$$",
        "E_{P2G}^{roundtrip}=\\frac{\\sum_gm_g"
        "\\left\\|\\frac{u_g^{rt}-u_g^{exact}}{u_0}\\right\\|_2^2}"
        "{\\sum_gm_g+\\epsilon}.",
        "$$",
        "",
        "## 3. 逐分辨率结果",
        "",
        "| 数据集 | 统计范围 | grid | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{roundtrip}$ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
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
    learned_g2p=FrozenLearnedG2P(DEVICE)
    results={
        "IID":evaluate_dataset(
            "IID",phase2_train.HIGH_WAVE_VECTORS,
            learned_g2p,DEVICE,sample_count,
        ),
        "Fourier OOD":evaluate_dataset(
            "Fourier OOD",OOD_HIGH_WAVE_VECTORS,
            learned_g2p,DEVICE,sample_count,
        ),
    }
    write_report(results,sample_count)


if __name__=="__main__":
    main()
