import os
import sys


PHASE6_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE6_DIR))
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase6")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
os.makedirs(OUTPUT_DIR,exist_ok=True)
if PHASE6_DIR in sys.path:
    sys.path.remove(PHASE6_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if os.path.join(ROOT_DIR,"diff") not in sys.path:
    sys.path.insert(1,os.path.join(ROOT_DIR,"diff"))


import numpy as np
import warp as wp

from diff.phase6 import kernels
from diff.phase6.model1 import APICModel
from diff.phase6.model2 import PolyPICModel
from diff.phase6.model3 import LearnedPGModel
from random_points.generate import SET_COUNT
from random_points.generate import phase1_sampler


DEVICE="cuda:0"
GRID_RESOLUTIONS=(40,52,60,64)
GRID_LEN=64
GRID_SIZE=1.0/GRID_LEN
NUM_GRIDS=GRID_LEN*GRID_LEN
PARTICLES_PER_CELL=4
NUM_PARTICLES=PARTICLES_PER_CELL*NUM_GRIDS
RHO0=1.0
U0=1.0
MASS=RHO0/NUM_PARTICLES
DT=0.01
SUBSTEP=1
STEPS=1000
MU=0.001
BETA=0.05
WEIGHT_EPS=1.0e-8
MASS_EPS=1.0e-8
APIC_LAMBDA=1.0e-8
POLYPIC_LAMBDA=1.0e-4
POLYPIC_EIGEN_TOLERANCE=1.0e-6
PRESSURE_ANCHOR=NUM_GRIDS-1
CG_TOL=1.0e-6
CG_ATOL=1.0e-8
CG_MAXITER=1000
CG_CHECK_EVERY=10
PI=np.pi
METRIC_COLUMNS=(
    "step","time","velocity_l2","density_l2",
    "amp","exact_amp","amp_l2","residual",
)


def create_grid_positions():
    grid_x=np.tile(np.arange(GRID_LEN,dtype=np.float32),GRID_LEN)
    grid_y=np.repeat(np.arange(GRID_LEN,dtype=np.float32),GRID_LEN)
    return np.stack(
        ((grid_x+0.5)*GRID_SIZE,(grid_y+0.5)*GRID_SIZE),axis=-1
    ).astype(np.float32)


GRID_POSITIONS=create_grid_positions()
BASE_GRID_VELOCITY=None


def set_grid(grid_len):
    global GRID_LEN,GRID_SIZE,NUM_GRIDS,NUM_PARTICLES,MASS
    global PRESSURE_ANCHOR,GRID_POSITIONS,BASE_GRID_VELOCITY
    GRID_LEN=int(grid_len)
    GRID_SIZE=1.0/GRID_LEN
    NUM_GRIDS=GRID_LEN*GRID_LEN
    NUM_PARTICLES=PARTICLES_PER_CELL*NUM_GRIDS
    MASS=RHO0/NUM_PARTICLES
    PRESSURE_ANCHOR=NUM_GRIDS-1
    GRID_POSITIONS=create_grid_positions()
    BASE_GRID_VELOCITY=None


def base_velocity(positions):
    x=2.0*PI*positions[...,0]
    y=2.0*PI*positions[...,1]
    return np.stack(
        (np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),axis=-1
    ).astype(np.float32)


def exact_amplitude(time):
    return U0*np.exp(-8.0*PI*PI*MU*time)


def exact_velocity(positions,time):
    return exact_amplitude(time)*base_velocity(positions)


def initial_particles():
    rng=np.random.default_rng(0)
    _,points=phase1_sampler(rng,GRID_LEN,SET_COUNT)
    return np.asarray(points,dtype=np.float32)


class SimulationState:
    def __init__(self,device,positions,grid_velocity):
        self.device=wp.get_device(device)
        self.grid_len=GRID_LEN
        self.grid_size=GRID_SIZE
        self.num_grids=NUM_GRIDS
        self.num_particles=NUM_PARTICLES
        self.mass=MASS
        self.weight_eps=WEIGHT_EPS
        self.grid_pos=wp.array(GRID_POSITIONS,dtype=wp.vec2,device=self.device)
        self.particle_pos=wp.array(positions,dtype=wp.vec2,device=self.device)
        self.grid_idx=wp.empty(NUM_PARTICLES,dtype=int,device=self.device)
        self.grid_mass=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.grid_momentum=wp.zeros(
            (NUM_GRIDS,2),dtype=float,device=self.device
        )
        self.grid_velocity=wp.array(
            grid_velocity,dtype=float,device=self.device
        )
        self.old_grid_velocity=wp.empty(
            (NUM_GRIDS,2),dtype=float,device=self.device
        )
        self.grid_density=wp.full(
            NUM_GRIDS,value=RHO0,dtype=float,device=self.device
        )
        self.divergence=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.grid_pressure=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.pressure_rhs=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.pressure_rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.pressure_solver=kernels.create_pressure_cg(
            self.grid_pressure,self.pressure_rhs,GRID_LEN,NUM_GRIDS,
            PRESSURE_ANCHOR,CG_TOL,CG_ATOL,CG_MAXITER,CG_CHECK_EVERY,False
        )
        wp.launch(
            kernels.compute_grid_indices,
            dim=NUM_PARTICLES,
            inputs=[
                self.particle_pos,self.grid_idx,GRID_SIZE,GRID_LEN,
                NUM_PARTICLES,
            ],
            device=self.device,
        )

    def clear_transfer(self):
        wp.launch(
            kernels.clear_transfer_grid,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,NUM_GRIDS,
            ],
            device=self.device,
        )

    def normalize_transfer(self):
        wp.launch(
            kernels.normalize_grid_velocity,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,GRID_SIZE,MASS_EPS,NUM_GRIDS,
            ],
            device=self.device,
        )


def apply_grid_physics(state):
    wp.launch(
        kernels.copy_grid_velocity,
        dim=NUM_GRIDS,
        inputs=[state.grid_velocity,state.old_grid_velocity,NUM_GRIDS],
        device=state.device,
    )
    wp.launch(
        kernels.apply_viscosity,
        dim=NUM_GRIDS,
        inputs=[
            state.grid_velocity,state.old_grid_velocity,DT,MU,GRID_SIZE,
            GRID_LEN,NUM_GRIDS,
        ],
        device=state.device,
    )
    wp.launch(
        kernels.compute_divergence,
        dim=NUM_GRIDS,
        inputs=[
            state.grid_velocity,state.divergence,GRID_SIZE,GRID_LEN,NUM_GRIDS,
        ],
        device=state.device,
    )
    wp.launch(
        kernels.clear_scalar,
        dim=1,
        inputs=[state.pressure_rhs_mean],
        device=state.device,
    )
    wp.launch(
        kernels.build_pressure_rhs,
        dim=NUM_GRIDS,
        inputs=[
            state.grid_density,state.divergence,state.pressure_rhs,
            state.pressure_rhs_mean,RHO0,DT,BETA,GRID_SIZE,NUM_GRIDS,
        ],
        device=state.device,
    )
    wp.launch(
        kernels.center_pressure_rhs,
        dim=NUM_GRIDS,
        inputs=[
            state.pressure_rhs,state.pressure_rhs_mean,
            PRESSURE_ANCHOR,NUM_GRIDS,
        ],
        device=state.device,
    )
    state.grid_pressure.zero_()
    state.pressure_solver()
    wp.launch(
        kernels.update_grid_velocity_pressure,
        dim=NUM_GRIDS,
        inputs=[
            state.grid_velocity,state.grid_pressure,RHO0,DT,GRID_SIZE,
            GRID_LEN,NUM_GRIDS,
        ],
        device=state.device,
    )


def update_particles(state,model):
    wp.launch(
        kernels.update_particle_position,
        dim=NUM_PARTICLES,
        inputs=[
            state.particle_pos,model.velocity(),state.grid_idx,DT,
            GRID_SIZE,GRID_LEN,NUM_PARTICLES,
        ],
        device=state.device,
    )


def compute_metrics(state,step):
    global BASE_GRID_VELOCITY
    if BASE_GRID_VELOCITY is None:
        BASE_GRID_VELOCITY=base_velocity(GRID_POSITIONS).astype(np.float64)
    time=step*DT
    velocity=state.grid_velocity.numpy().astype(np.float64)
    density=state.grid_density.numpy().astype(np.float64)
    base=BASE_GRID_VELOCITY
    exact_amp=exact_amplitude(time)
    exact=exact_amp*base
    velocity_error=np.sqrt(
        np.mean(np.sum((velocity-exact)**2,axis=-1))
        /(np.mean(np.sum(exact**2,axis=-1))+MASS_EPS)
    )
    density_error=np.sqrt(
        np.mean((density-RHO0)**2)/(RHO0*RHO0+MASS_EPS)
    )
    numerator=np.sum(velocity*base,dtype=np.float64)
    denominator=np.sum(base*base,dtype=np.float64)+MASS_EPS
    amp=numerator/denominator
    amp_error=abs(amp-exact_amp)/(abs(exact_amp)+MASS_EPS)
    residual_field=velocity-amp*base
    residual=np.sqrt(
        np.sum(residual_field*residual_field,dtype=np.float64)
        /(np.sum((amp*base)*(amp*base),dtype=np.float64)+MASS_EPS)
    )
    return (
        float(step),float(time),float(velocity_error),
        float(density_error),float(amp),float(exact_amp),
        float(amp_error),float(residual),
    )


def write_metrics(path,rows):
    np.savetxt(
        path,
        np.asarray(rows,dtype=np.float64),
        fmt="%.10e",
        header=" ".join(METRIC_COLUMNS),
        comments="",
    )


def run_method(model_factory,name,output_suffix=""):
    print(f"run={name},steps={STEPS},grid={GRID_LEN},dt={DT}")
    positions=initial_particles()
    grid_velocity=exact_velocity(GRID_POSITIONS,0.0).astype(np.float32)
    state=SimulationState(DEVICE,positions,grid_velocity)
    model=model_factory(state)
    model.initialize(state)
    particle_frames=np.empty((STEPS+1,NUM_PARTICLES,2),dtype=np.float32)
    metrics=[]
    particle_frames[0]=state.particle_pos.numpy()
    metrics.append(compute_metrics(state,0))
    for step in range(1,STEPS+1):
        for _ in range(SUBSTEP):
            model.p2g(state)
            apply_grid_physics(state)
            model.g2p(state)
            update_particles(state,model)
        particle_frames[step]=state.particle_pos.numpy()
        metrics.append(compute_metrics(state,step))
        if step%50==0 or step==STEPS:
            print(f"run={name},step={step}/{STEPS}")
    npz_path=os.path.join(OUTPUT_DIR,f"{name}{output_suffix}.npz")
    csv_path=os.path.join(OUTPUT_DIR,f"{name}{output_suffix}.csv")
    np.savez(
        npz_path,
        particle_pos=particle_frames,
        metrics=np.asarray(metrics,dtype=np.float64),
        metric_columns=np.asarray(METRIC_COLUMNS),
        dt=np.asarray([DT],dtype=np.float32),
        mu=np.asarray([MU],dtype=np.float32),
        grid_len=np.asarray([GRID_LEN],dtype=np.int32),
    )
    write_metrics(csv_path,metrics)
    print(f"saved={npz_path}")
    print(f"saved={csv_path}")
    return npz_path,csv_path


def main():
    for grid_len in GRID_RESOLUTIONS:
        set_grid(grid_len)
        output_suffix=f"_{GRID_LEN}"
        methods=(
            (
                "APIC",
                lambda state:APICModel(DEVICE,NUM_PARTICLES,APIC_LAMBDA),
            ),
            (
                "PolyPIC",
                lambda state:PolyPICModel(
                    DEVICE,NUM_PARTICLES,POLYPIC_LAMBDA,
                    POLYPIC_EIGEN_TOLERANCE,
                ),
            ),
            (
                "learnedPG",
                lambda state:LearnedPGModel(DEVICE,GRID_LEN,NUM_PARTICLES),
            ),
        )
        for name,factory in methods:
            run_method(factory,name,output_suffix)


if __name__=="__main__":
    main()
