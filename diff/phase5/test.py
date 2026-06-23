import os
import sys


PHASE5_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE5_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
REPORT_PATH=os.path.join(PHASE5_DIR,"eval.md")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np
import warp as wp

from diff import layers
from diff.phase1 import model2 as phase1_model2
from diff.phase1 import train as phase1_train
from diff.phase2 import model1 as phase2_model1
from diff.phase2 import train as phase2_train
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
PHASE1_EXPECTED_UPDATE=19800
PHASE2_EXPECTED_UPDATE=8000
PHASE1_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase1_new","checkpoints","model2_19800.npz"
)
PHASE2_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase2","checkpoints","model1_8000.npz"
)
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)
METRIC_NAMES=("G2P_1","P2G_2","G2P_3")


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


class FrozenLearnedPG:
    def __init__(self,device):
        self.device=wp.get_device(device)
        self.p2g_encoder=phase1_train.FeatureEncoder(
            self.device,phase1_train.TRAIN_SEED+10
        )
        self.p2g_model=phase1_model2.Model2(
            phase1_train.MLP,self.device,phase1_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE1_CHECKPOINT,self.p2g_encoder,self.p2g_model,
            PHASE1_EXPECTED_UPDATE,
        )
        self.g2p_encoder=phase2_train.FeatureEncoder(
            self.device,phase2_train.TRAIN_SEED+10
        )
        self.g2p_model=phase2_model1.Model1(
            layers.MLP,self.device,phase2_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE2_CHECKPOINT,self.g2p_encoder,self.g2p_model,
            PHASE2_EXPECTED_UPDATE,
        )

    def learned_g2p(self,state):
        grid_latent,neighbour_context=self.g2p_encoder(state)
        context=phase2_train.ModelContext(
            state,grid_latent,neighbour_context
        )
        decoder_input=context.particle_decoder_input()
        raw_output=self.g2p_model.decoder(decoder_input)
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

    def learned_p2g(self,state):
        particle_latent,edge_context=self.p2g_encoder(state)
        context=phase1_train.ModelContext(
            state,particle_latent,edge_context
        )
        output=self.p2g_model.forward(context)
        return output["velocity"],state.grid_mass


class TransferState:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.g2p_state=phase2_train.StudentState(
            self.device,1,grid_len
        )
        self.p2g_state=phase1_train.StudentState(
            self.device,1,grid_len
        )
        self.hessian_velocity=wp.empty(
            self.g2p_state.num_particles,dtype=wp.vec2,device=self.device
        )
        self.hessian_coefficients=wp.empty(
            self.g2p_state.num_particles,
            dtype=hessian_model.Mat26,device=self.device,
        )
        self.hessian_rank=wp.empty(
            self.g2p_state.num_particles,dtype=int,device=self.device
        )
        self.hessian_ratio=wp.empty(
            self.g2p_state.num_particles,dtype=float,device=self.device
        )

    def hessian_condition(self):
        state=self.g2p_state
        wp.launch(
            hessian_model.G2P,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,state.grid_idx,state.grid_pos,
                state.grid_velocity,self.hessian_velocity,
                self.hessian_coefficients,self.hessian_rank,
                self.hessian_ratio,state.grid_size,state.grid_len,
                state.grids_per_sample,HESSIAN_EIGEN_TOLERANCE,
                HESSIAN_RANK_TOLERANCE,state.num_particles,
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

    def run(
        self,learned_pg,positions,grid_velocity,target_velocity
    ):
        self.g2p_state.build_reference(
            positions,grid_velocity,target_velocity
        )
        hessian_valid=self.hessian_condition()
        velocity_1=learned_pg.learned_g2p(self.g2p_state)
        self.p2g_state.build_reference(
            positions,velocity_1.numpy(),grid_velocity
        )
        roundtrip_grid_velocity,grid_mass=learned_pg.learned_p2g(
            self.p2g_state
        )
        self.g2p_state.build_reference(
            positions,roundtrip_grid_velocity.numpy(),target_velocity
        )
        velocity_2=learned_pg.learned_g2p(self.g2p_state)
        return (
            velocity_1,roundtrip_grid_velocity,velocity_2,grid_mass,
            hessian_valid,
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
    entry,output,target_particle_velocity,target_grid_velocity
):
    velocity_1,grid_velocity,velocity_2,grid_mass=output
    entry["G2P_1"].append(
        particle_error(velocity_1,target_particle_velocity)
    )
    entry["P2G_2"].append(
        grid_error(grid_velocity,target_grid_velocity,grid_mass)
    )
    entry["G2P_3"].append(
        particle_error(velocity_2,target_particle_velocity)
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
    dataset_name,high_wave_vectors,learned_pg,device,sample_count
):
    rng=np.random.default_rng(TEST_SEED)
    state_cache={}
    full_metrics=create_metrics()
    hessian_valid_metrics=create_metrics()
    for sample_index in range(sample_count):
        grid_len=TEST_GRID_RESOLUTIONS[
            sample_index%len(TEST_GRID_RESOLUTIONS)
        ]
        if grid_len not in state_cache:
            state_cache[grid_len]=TransferState(device,grid_len)
        state=state_cache[grid_len]
        _,positions=phase2_train.sample_initial_positions(rng,grid_len)
        field=phase2_train.sample_fourier_field(rng,high_wave_vectors)
        grid_velocity=phase2_train.evaluate_fourier_field(
            phase2_train.GRID_POSITIONS[grid_len],field
        )
        target_velocity=phase2_train.evaluate_fourier_field(
            positions,field
        )
        output=state.run(
            learned_pg,positions,grid_velocity,target_velocity
        )
        transfer_output=output[:4]
        record_metrics(
            full_metrics[grid_len],transfer_output,
            target_velocity,grid_velocity,
        )
        if output[4]:
            record_metrics(
                hessian_valid_metrics[grid_len],transfer_output,
                target_velocity,grid_velocity,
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
        f"E_P2G_2={full_summary['P2G_2']:.8e},"
        f"E_G2P_3={full_summary['G2P_3']:.8e}"
    )
    print(
        f"result={dataset_name},subset=Hessian_valid,"
        f"samples={valid_summary['samples']},"
        f"E_G2P_1={valid_summary['G2P_1']:.8e},"
        f"E_P2G_2={valid_summary['P2G_2']:.8e},"
        f"E_G2P_3={valid_summary['G2P_3']:.8e}"
    )
    return {
        "full":full_metrics,
        "hessian_valid":hessian_valid_metrics,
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
            f"{format_value(mean(entry['P2G_2']))} | "
            f"{format_value(mean(entry['G2P_3']))} |"
        )
    return rows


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
            f"{format_value(full_summary['G2P_1'])} | "
            f"{format_value(full_summary['P2G_2'])} | "
            f"{format_value(full_summary['G2P_3'])} |",
            f"| {dataset_name} | Hessian有效 | {valid_summary['samples']} | "
            f"{format_value(valid_summary['G2P_1'])} | "
            f"{format_value(valid_summary['P2G_2'])} | "
            f"{format_value(valid_summary['G2P_3'])} |",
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
    lines=[
        "# Phase 5 Learned P2G/G2P测试",
        "",
        "## 1. 结论",
        "",
        "固定组合为Phase 1 Model2@19800 Learned P2G与Phase 2 "
        "Model1@8000 Learned G2P。",
        "",
        f"每个数据集测试{sample_count}个样本，其中Hessian有效样本"
        f"{valid_count}个，排除{skipped}个，排除率为{skip_rate:.2f}%。",
        "Hessian判定只筛选配对统计子集，learned transfer本身在全样本上"
        "均正常执行。",
        "",
        "| 数据集 | 统计范围 | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        *summaries,
        "",
        "聚合值先在每个grid分辨率内求样本均值，再对九个grid分辨率"
        "做算术平均，与Phase 3口径一致。",
        "",
        "## 2. 测试流程",
        "",
        "$$",
        "u_g^{exact}\\xrightarrow{Phase2\\ Model1\\ G2P}v_p^1"
        "\\xrightarrow{Phase1\\ Model2\\ P2G}u_g^1"
        "\\xrightarrow{Phase2\\ Model1\\ G2P}v_p^2.",
        "$$",
        "",
        "粒子位置全程保持不动。三个误差分别将$v_p^1$与解析粒子速度、"
        "$u_g^1$与初始解析grid速度、$v_p^2$与同一解析粒子速度比较。"
        "所有误差使用float64在CPU上累计。",
        "",
        "Hessian有效子集沿用Phase 3二阶局部基判定：每个粒子的"
        "$6\\times6$矩矩阵数值秩均为6，且最小/最大特征值比不低于"
        f"${HESSIAN_CONDITION_RATIO_MIN:.0e}$。",
        "",
        "## 3. 逐分辨率结果",
        "",
        "| 数据集 | 统计范围 | grid | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        *detail_rows,
        "",
        "## 4. 固定设置",
        "",
        f"- device：`{DEVICE}`",
        f"- seed：`{TEST_SEED}`",
        f"- 每个数据集样本数：`{sample_count}`",
        "- grid分辨率：`32,40,44,48,52,56,60,64,72`",
        f"- Phase 1 checkpoint：`{PHASE1_CHECKPOINT}`",
        f"- Phase 2 checkpoint：`{PHASE2_CHECKPOINT}`",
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
    learned_pg=FrozenLearnedPG(DEVICE)
    results={
        "IID":evaluate_dataset(
            "IID",phase2_train.HIGH_WAVE_VECTORS,
            learned_pg,DEVICE,sample_count,
        ),
        "Fourier OOD":evaluate_dataset(
            "Fourier OOD",OOD_HIGH_WAVE_VECTORS,
            learned_pg,DEVICE,sample_count,
        ),
    }
    write_report(results,sample_count)


if __name__=="__main__":
    main()
