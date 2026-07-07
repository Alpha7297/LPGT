import os
import sys


PHASE7_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE7_DIR))
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
OUTPUT_ROOT=os.path.join(ROOT_DIR,"outputs","phase7_velocity_only","eval_k2_8")
OUTPUT_DIR=OUTPUT_ROOT
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
os.makedirs(OUTPUT_ROOT,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if os.path.join(ROOT_DIR,"diff") not in sys.path:
    sys.path.insert(1,os.path.join(ROOT_DIR,"diff"))


import numpy as np
import warp as wp

from diff.phase6 import generate as phase6
from diff.phase6.model1 import APICModel
from diff.phase6.model2 import PolyPICModel
from diff.phase7 import model as phase7_model


DEVICE="cuda:0"
STEPS=100
SAMPLE_STEPS=(0,25,50,75,100)
GRID_RESOLUTIONS=(40,44,48,52,56,60,64)
WAVE_NUMBERS=(2,3,4,5,6,7,8)
TEST_WAVE=2.0
CHECKPOINT_DIR=os.path.join(
    ROOT_DIR,"outputs","phase7_velocity_only","checkpoints"
)
CHECKPOINT_UPDATES=(2500,4500,5000)
METRIC_COLUMNS=(
    "step","time","velocity_l2","density_l2","amp","exact_amp",
    "amp_l2","residual","energy","exact_energy","energy_ratio",
    "momentum_x","momentum_y","momentum_l2","divergence_l2",
    "density_mean","density_std","mass",
)
SUMMARY_COLUMNS=(
    "wave","grid","method","checkpoint_update","velocity_l2_100",
    "density_l2_100","amp_100","exact_amp_100","amp_l2_100",
    "residual_100","energy_0","energy_100","energy_ratio_100",
    "momentum_l2_100","divergence_l2_100","density_mean_100",
    "density_std_100","mass_0","mass_100",
)


def high_frequency_base_velocity(positions):
    x=2.0*np.pi*TEST_WAVE*positions[...,0]
    y=2.0*np.pi*TEST_WAVE*positions[...,1]
    return np.stack(
        (np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),axis=-1
    ).astype(np.float32)


def high_frequency_exact_amplitude(time):
    return phase6.U0*np.exp(
        -8.0*np.pi*np.pi*TEST_WAVE*TEST_WAVE*phase6.MU*time
    )


def high_frequency_exact_velocity(positions,time):
    return (
        high_frequency_exact_amplitude(time)
        *high_frequency_base_velocity(positions)
    )


def install_high_frequency_benchmark():
    phase6.base_velocity=high_frequency_base_velocity
    phase6.exact_amplitude=high_frequency_exact_amplitude
    phase6.exact_velocity=high_frequency_exact_velocity
    phase6.BASE_GRID_VELOCITY=None


class Phase7LearnedPGModel:
    name="phase7Learned"

    def __init__(
        self,device,grid_len,num_particles,phase1_checkpoint,
        phase2_checkpoint,
    ):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.num_particles=num_particles
        self.phase7=phase7_model.Phase7Model(
            self.device,phase1_checkpoint,phase2_checkpoint
        )
        self.particle_velocity=wp.empty(
            num_particles,dtype=wp.vec2,device=self.device
        )
        self.zero_grid_target=np.zeros(
            (grid_len*grid_len,2),dtype=np.float32
        )
        self.zero_particle_target=np.zeros(
            (num_particles,2),dtype=np.float32
        )

    def initialize(self,state):
        self.g2p(state)

    def p2g(self,state):
        positions=state.particle_pos.numpy()
        particle_velocity=self.particle_velocity.numpy()
        p2g_state,_=self.phase7.states(self.grid_len)
        p2g_state.build_reference(
            positions,particle_velocity,self.zero_grid_target
        )
        particle_latent,edge_context=self.phase7.p2g_encoder(p2g_state)
        context=phase7_model.phase1_train.ModelContext(
            p2g_state,particle_latent,edge_context
        )
        output=self.phase7.p2g_model.forward(context)
        wp.launch(
            phase6.kernels.copy_grid_velocity,
            dim=state.num_grids,
            inputs=[output["velocity"],state.grid_velocity,state.num_grids],
            device=self.device,
        )
        wp.launch(
            phase6.kernels.copy_grid_mass_density,
            dim=state.num_grids,
            inputs=[
                p2g_state.grid_mass,state.grid_mass,state.grid_density,
                state.grid_size,state.num_grids,
            ],
            device=self.device,
        )

    def g2p(self,state):
        positions=state.particle_pos.numpy()
        grid_velocity=state.grid_velocity.numpy()
        _,g2p_state=self.phase7.states(self.grid_len)
        g2p_state.build_reference(
            positions,grid_velocity,self.zero_particle_target
        )
        grid_latent,neighbour_context=self.phase7.g2p_encoder(g2p_state)
        context=phase7_model.phase2_train.ModelContext(
            g2p_state,grid_latent,neighbour_context
        )
        output=self.phase7.g2p_model.forward(context)
        wp.copy(self.particle_velocity,output["velocity"])

    def velocity(self):
        return self.particle_velocity


def require_checkpoints():
    for update in CHECKPOINT_UPDATES:
        for path in checkpoint_pair(update):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing checkpoint {path}")


def checkpoint_pair(update):
    return (
        os.path.join(
            CHECKPOINT_DIR,
            f"phase1_model1_19400_rollout_update_{update}.npz",
        ),
        os.path.join(
            CHECKPOINT_DIR,
            f"phase2_model1_8000_rollout_update_{update}.npz",
        ),
    )


def divergence_l2(velocity,grid_len,grid_size):
    field=velocity.reshape(grid_len,grid_len,2)
    div=(
        np.roll(field[...,0],-1,axis=1)
        -np.roll(field[...,0],1,axis=1)
        +np.roll(field[...,1],-1,axis=0)
        -np.roll(field[...,1],1,axis=0)
    )/(2.0*grid_size)
    return float(np.sqrt(np.mean(div*div)))


def physical_metrics(state,step):
    base=phase6.compute_metrics(state,step)
    time=step*phase6.DT
    velocity=state.grid_velocity.numpy().astype(np.float64)
    density=state.grid_density.numpy().astype(np.float64)
    exact=phase6.exact_velocity(phase6.GRID_POSITIONS,time).astype(np.float64)
    energy=0.5*np.mean(np.sum(velocity*velocity,axis=-1))
    exact_energy=0.5*np.mean(np.sum(exact*exact,axis=-1))
    momentum=np.mean(velocity,axis=0)
    momentum_l2=np.sqrt(np.sum(momentum*momentum))
    density_mean=np.mean(density)
    density_std=np.std(density)
    mass=density_mean
    div=divergence_l2(velocity,phase6.GRID_LEN,phase6.GRID_SIZE)
    return tuple(base)+(
        float(energy),float(exact_energy),
        float(energy/(exact_energy+phase6.MASS_EPS)),
        float(momentum[0]),float(momentum[1]),float(momentum_l2),
        float(div),float(density_mean),float(density_std),float(mass),
    )


def write_csv(path,columns,rows):
    np.savetxt(
        path,np.asarray(rows,dtype=np.float64),fmt="%.10e",
        header=" ".join(columns),comments="",
    )


def write_summary_csv(path,columns,rows):
    with open(path,"w",encoding="utf-8") as file:
        file.write(" ".join(columns)+"\n")
        for row in rows:
            fields=[f"{row[0]:.10e}",str(row[1]),row[2],str(row[3])]
            fields.extend(f"{value:.10e}" for value in row[4:])
            file.write(" ".join(fields)+"\n")


def run_method(name,model_factory):
    positions=phase6.initial_particles()
    grid_velocity=phase6.exact_velocity(
        phase6.GRID_POSITIONS,0.0
    ).astype(np.float32)
    state=phase6.SimulationState(DEVICE,positions,grid_velocity)
    model=model_factory(state)
    model.initialize(state)
    rows=[physical_metrics(state,0)]
    samples={0:rows[0]}
    for step in range(1,STEPS+1):
        for _ in range(phase6.SUBSTEP):
            model.p2g(state)
            phase6.apply_grid_physics(state)
            model.g2p(state)
            phase6.update_particles(state,model)
        row=physical_metrics(state,step)
        rows.append(row)
        if step in SAMPLE_STEPS:
            samples[step]=row
        if step%25==0 or step==STEPS:
            print(f"eval={name},grid={phase6.GRID_LEN},step={step}/{STEPS}")
    csv_path=os.path.join(
        OUTPUT_DIR,f"{name}_{phase6.GRID_LEN}_100step.csv"
    )
    write_csv(csv_path,METRIC_COLUMNS,rows)
    return rows,samples,csv_path


def method_factories():
    methods=[
        (
            "APIC",
            lambda state:APICModel(
                DEVICE,phase6.NUM_PARTICLES,phase6.APIC_LAMBDA
            ),
            0,
        ),
        (
            "PolyPIC",
            lambda state:PolyPICModel(
                DEVICE,phase6.NUM_PARTICLES,phase6.POLYPIC_LAMBDA,
                phase6.POLYPIC_EIGEN_TOLERANCE,
            ),
            0,
        ),
    ]
    for update in CHECKPOINT_UPDATES:
        phase1_checkpoint,phase2_checkpoint=checkpoint_pair(update)
        methods.append(
            (
                f"phase7VO{update}",
                lambda state,p1=phase1_checkpoint,p2=phase2_checkpoint:
                    Phase7LearnedPGModel(
                        DEVICE,phase6.GRID_LEN,phase6.NUM_PARTICLES,p1,p2
                    ),
                update,
            )
        )
    return tuple(methods)


def summary_row(grid_len,method,checkpoint_update,rows):
    start=rows[0]
    end=rows[-1]
    return (
        float(TEST_WAVE),int(grid_len),method,int(checkpoint_update),
        end[2],end[3],end[4],end[5],end[6],end[7],
        start[8],end[8],end[10],end[13],end[14],
        end[15],end[16],start[17],end[17],
    )


def write_summary_markdown(path,sample_tables,summary_rows):
    with open(path,"w",encoding="utf-8") as file:
        file.write("# Phase 7 100-step Green-Taylor evaluation\n\n")
        file.write(f"- checkpoint updates:{CHECKPOINT_UPDATES}\n")
        file.write(f"- wave number:{TEST_WAVE}\n")
        file.write(f"- dt:{phase6.DT}\n")
        file.write(f"- mu:{phase6.MU}\n")
        file.write(f"- steps:{STEPS}\n\n")
        file.write("## Final summary\n\n")
        file.write(
            "| grid | method | velocity_l2 | density_l2 | amp | "
            "exact_amp | residual | energy_ratio | momentum_l2 | "
            "divergence_l2 |\n"
        )
        file.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for row in summary_rows:
            file.write(
                f"| {row[1]} | {row[2]} | {row[4]:.6e} | "
                f"{row[5]:.6e} | {row[6]:.6e} | {row[7]:.6e} | "
                f"{row[9]:.6e} | {row[12]:.6e} | {row[13]:.6e} | "
                f"{row[14]:.6e} |\n"
            )
        file.write("\n## Sampled steps\n\n")
        for key,rows in sample_tables.items():
            grid_len,method=key
            file.write(f"### grid {grid_len}, {method}\n\n")
            file.write(
                "| step | velocity_l2 | density_l2 | amp | residual | "
                "energy_ratio | momentum_l2 | divergence_l2 |\n"
            )
            file.write("| --- | --- | --- | --- | --- | --- | --- | --- |\n")
            for row in rows:
                file.write(
                    f"| {int(row[0])} | {row[2]:.6e} | {row[3]:.6e} | "
                    f"{row[4]:.6e} | {row[7]:.6e} | {row[10]:.6e} | "
                    f"{row[13]:.6e} | {row[14]:.6e} |\n"
                )
            file.write("\n")


def main():
    global TEST_WAVE,OUTPUT_DIR
    require_checkpoints()
    combined_summary_rows=[]
    for wave_number in WAVE_NUMBERS:
        TEST_WAVE=float(wave_number)
        OUTPUT_DIR=os.path.join(OUTPUT_ROOT,f"k{int(wave_number)}")
        os.makedirs(OUTPUT_DIR,exist_ok=True)
        install_high_frequency_benchmark()
        summary_rows=[]
        sample_tables={}
        for grid_len in GRID_RESOLUTIONS:
            phase6.set_grid(grid_len)
            for name,factory,checkpoint_update in method_factories():
                rows,samples,csv_path=run_method(name,factory)
                row=summary_row(grid_len,name,checkpoint_update,rows)
                summary_rows.append(row)
                combined_summary_rows.append(row)
                sample_tables[(grid_len,name)]=[
                    samples[step] for step in SAMPLE_STEPS
                ]
                print(f"saved={csv_path}")
        summary_path=os.path.join(OUTPUT_DIR,"summary_100step.csv")
        write_summary_csv(summary_path,SUMMARY_COLUMNS,summary_rows)
        markdown_path=os.path.join(OUTPUT_DIR,"summary_100step.md")
        write_summary_markdown(markdown_path,sample_tables,summary_rows)
        print(f"saved={summary_path}")
        print(f"saved={markdown_path}")
    combined_path=os.path.join(OUTPUT_ROOT,"summary_k2_8.csv")
    write_summary_csv(combined_path,SUMMARY_COLUMNS,combined_summary_rows)
    print(f"saved={combined_path}")


if __name__=="__main__":
    main()
