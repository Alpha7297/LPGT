import os
import sys
import time

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
WARP_CACHE_DIR=os.path.join(ROOT,"outputs","warp_cache")
MPL_CACHE_DIR=os.path.join(ROOT,"outputs","matplotlib_cache")
OUTPUT_DIR=os.path.join(ROOT,"outputs","green_vortex")
os.environ.setdefault("WARP_CACHE_PATH",WARP_CACHE_DIR)
os.environ.setdefault("MPLCONFIGDIR",MPL_CACHE_DIR)
os.makedirs(WARP_CACHE_DIR,exist_ok=True)
os.makedirs(MPL_CACHE_DIR,exist_ok=True)
os.makedirs(OUTPUT_DIR,exist_ok=True)
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

import warp as wp

from random_points.generate import PARTICLES_PER_CELL,SET_COUNT,phase1_sampler
from model import green_kernels as kernels
from model import train
from model.green_apic import APICModel
from model.green_polypic import PolyPICModel


DEVICE="cuda:0"
GRID_LEN=64
STEPS=100
SUBSTEP=1
RHO0=1.0
U0=1.0
DT=0.01
MU=0.001
BETA=0.05
WEIGHT_EPS=1.0e-8
MASS_EPS=1.0e-8
APIC_LAMBDA=1.0e-8
POLYPIC_LAMBDA=1.0e-4
POLYPIC_EIGEN_TOLERANCE=1.0e-6
PRESSURE_ANCHOR=-1
CG_TOL=1.0e-6
CG_ATOL=1.0e-8
CG_MAXITER=1000
CG_CHECK_EVERY=10
ATTENTION_CHECKPOINT=os.path.join(
    ROOT,"phase2","checkpoints","model_latest.npz"
)
ATTENTION_KERNEL=("biweight",train.KERNEL_RADIUS_H)
METHODS=("PIC","APIC","PolyPIC","attention")
PI=np.pi
METRIC_COLUMNS=(
    "step","time","velocity_l2","density_l2",
    "amp","exact_amp","amp_l2","residual",
)


@wp.kernel
def pic_p2g_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=cell//grid_len
        velocity=particle_velocity[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=kernels.grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                displacement=kernels.periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])*
                    kernels.interpolation_kernel(normalized[1])
                )
                weighted_mass=particle_mass*weight
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(grid_momentum,grid,0,weighted_mass*velocity[0])
                wp.atomic_add(grid_momentum,grid,1,weighted_mass*velocity[1])


@wp.kernel
def pic_g2p_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_size:float,
    grid_len:int,
    weight_eps:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        cell_x=cell%grid_len
        cell_y=cell//grid_len
        velocity=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                grid=kernels.grid_id(cell_x+offset_x,cell_y+offset_y,grid_len)
                normalized=kernels.periodic_diff(
                    grid_pos[grid],particle_pos[particle]
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(normalized[0])*
                    kernels.interpolation_kernel(normalized[1])
                )
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        particle_velocity[particle]=velocity/wp.max(weight_sum,weight_eps)


@wp.kernel
def copy_vec2_to_array2d(
    source:wp.array(dtype=wp.vec2),
    target:wp.array2d(dtype=float),
    count:int,
):
    i=wp.tid()
    if i<count:
        value=source[i]
        target[i,0]=value[0]
        target[i,1]=value[1]


@wp.kernel
def copy_array2d_to_vec2(
    source:wp.array2d(dtype=float),
    target:wp.array(dtype=wp.vec2),
    count:int,
):
    i=wp.tid()
    if i<count:
        target[i]=wp.vec2(source[i,0],source[i,1])


@wp.kernel
def mac_output_to_center_grid(
    source:wp.array2d(dtype=float),
    target:wp.array2d(dtype=float),
    grid_len:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        x=grid%grid_len
        y=grid//grid_len
        left=kernels.grid_id(x-1,y,grid_len)
        down=kernels.grid_id(x,y-1,grid_len)
        target[grid,0]=0.5*(source[left,0]+source[grid,0])
        target[grid,1]=0.5*(source[down,1]+source[grid,1])


def set_warp_cache():
    try:
        wp.config.kernel_cache_dir=WARP_CACHE_DIR
    except AttributeError:
        pass


def create_grid_positions(grid_len):
    grid_size=1.0/float(grid_len)
    grid_x=np.tile(np.arange(grid_len,dtype=np.float32),grid_len)
    grid_y=np.repeat(np.arange(grid_len,dtype=np.float32),grid_len)
    return np.stack(
        ((grid_x+0.5)*grid_size,(grid_y+0.5)*grid_size),axis=-1
    ).astype(np.float32)


def base_velocity(positions):
    x=2.0*PI*positions[...,0]
    y=2.0*PI*positions[...,1]
    return np.stack(
        (np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),axis=-1
    ).astype(np.float32)


def exact_amplitude(time_value):
    return U0*np.exp(-8.0*PI*PI*MU*time_value)


def exact_velocity(positions,time_value):
    return (exact_amplitude(time_value)*base_velocity(positions)).astype(
        np.float32
    )


def initial_particles(grid_len):
    rng=np.random.default_rng(0)
    try:
        _,points=phase1_sampler(rng,grid_len,SET_COUNT)
        return np.asarray(points,dtype=np.float32)
    except (FileNotFoundError,ValueError):
        subgrid=2*int(grid_len)
        coord=(np.arange(subgrid,dtype=np.float32)+0.5)/float(subgrid)
        x=np.tile(coord,subgrid)
        y=np.repeat(coord,subgrid)
        return np.stack((x,y),axis=-1).astype(np.float32)


def center_grid_to_mac_faces(grid_velocity,grid_len):
    velocity=np.asarray(grid_velocity,dtype=np.float32).reshape(
        grid_len,grid_len,2
    )
    face_u=0.5*(np.roll(velocity[...,0],1,axis=1)+velocity[...,0])
    face_v=0.5*(np.roll(velocity[...,1],1,axis=0)+velocity[...,1])
    return face_u.reshape(-1).astype(np.float32),face_v.reshape(-1).astype(
        np.float32
    )


def make_transfer_sample(points,particle_velocity,face_u,face_v,grid_len):
    grid_count=int(grid_len)*int(grid_len)
    return {
        "grid_len":int(grid_len),
        "grid_count":grid_count,
        "particle_count":int(points.shape[0]),
        "set_id":-1,
        "translation":np.zeros(2,dtype=np.float32),
        "kernel_name":ATTENTION_KERNEL[0],
        "kernel_radius":float(ATTENTION_KERNEL[1]),
        "points":np.asarray(points,dtype=np.float32),
        "particle_velocity_exact":np.asarray(
            particle_velocity,dtype=np.float32
        ),
        "face_u":np.asarray(face_u,dtype=np.float32),
        "face_v":np.asarray(face_v,dtype=np.float32),
        "grid_target":np.zeros((grid_count,2),dtype=np.float32),
    }


class SimulationState:
    def __init__(self,device,positions,grid_velocity,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=int(grid_len)
        self.grid_size=1.0/float(self.grid_len)
        self.num_grids=self.grid_len*self.grid_len
        self.num_particles=int(positions.shape[0])
        self.mass=RHO0/float(self.num_particles)
        self.weight_eps=WEIGHT_EPS
        self.pressure_anchor=self.num_grids-1
        self.grid_positions=create_grid_positions(self.grid_len)
        self.grid_pos=wp.array(
            self.grid_positions,dtype=wp.vec2,device=self.device
        )
        self.particle_pos=wp.array(positions,dtype=wp.vec2,device=self.device)
        self.grid_idx=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_velocity=wp.array(
            grid_velocity,dtype=float,device=self.device
        )
        self.old_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_density=wp.full(
            self.num_grids,value=RHO0,dtype=float,device=self.device
        )
        self.divergence=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_pressure=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pressure_rhs=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pressure_rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.pressure_solver=kernels.create_pressure_cg(
            self.grid_pressure,self.pressure_rhs,self.grid_len,self.num_grids,
            self.pressure_anchor,CG_TOL,CG_ATOL,CG_MAXITER,CG_CHECK_EVERY,
            False,
        )
        wp.launch(
            kernels.compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_size,self.grid_len,
                self.num_particles,
            ],
            device=self.device,
        )

    def clear_transfer(self):
        wp.launch(
            kernels.clear_transfer_grid,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,self.num_grids,
            ],
            device=self.device,
        )

    def normalize_transfer(self):
        wp.launch(
            kernels.normalize_grid_velocity,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,self.grid_size,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )


class PICModel:
    name="PIC"

    def __init__(self,device,num_particles):
        self.device=wp.get_device(device)
        self.particle_velocity=wp.empty(
            int(num_particles),dtype=wp.vec2,device=self.device
        )

    def initialize(self,state):
        self.g2p(state)

    def p2g(self,state):
        state.clear_transfer()
        wp.launch(
            pic_p2g_kernel,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,self.particle_velocity,state.grid_idx,
                state.grid_pos,state.grid_mass,state.grid_momentum,
                state.mass,state.grid_size,state.grid_len,state.num_particles,
            ],
            device=self.device,
        )
        state.normalize_transfer()

    def g2p(self,state):
        wp.launch(
            pic_g2p_kernel,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,state.grid_idx,state.grid_pos,
                state.grid_velocity,self.particle_velocity,state.grid_size,
                state.grid_len,state.weight_eps,state.num_particles,
            ],
            device=self.device,
        )

    def velocity(self):
        return self.particle_velocity


class AttentionModel:
    name="attention"

    def __init__(self,device,num_particles,checkpoint_path=None):
        self.device=wp.get_device(device)
        self.num_particles=int(num_particles)
        self.checkpoint_path=checkpoint_path or ATTENTION_CHECKPOINT
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Missing attention checkpoint: {self.checkpoint_path}"
            )
        self.network=train.create_model(device=self.device)
        self.epoch=train.load_checkpoint(self.network,self.checkpoint_path)
        self.particle_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.particle_velocity_2d=wp.empty(
            (self.num_particles,2),dtype=float,device=self.device
        )

    def initialize(self,state):
        self.g2p(state)

    def _scatter_density_with_pic(self,state):
        state.clear_transfer()
        wp.launch(
            pic_p2g_kernel,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,self.particle_velocity,state.grid_idx,
                state.grid_pos,state.grid_mass,state.grid_momentum,
                state.mass,state.grid_size,state.grid_len,state.num_particles,
            ],
            device=self.device,
        )
        state.normalize_transfer()

    def _copy_particle_output(self,pred_particle,state):
        self.particle_velocity_2d=pred_particle
        wp.launch(
            copy_array2d_to_vec2,
            dim=state.num_particles,
            inputs=[
                self.particle_velocity_2d,self.particle_velocity,
                state.num_particles,
            ],
            device=self.device,
        )

    def p2g(self,state):
        self._scatter_density_with_pic(state)
        points=state.particle_pos.numpy().astype(np.float32)
        particle_velocity=self.particle_velocity_2d.numpy().astype(np.float32)
        face_u=np.zeros(state.num_grids,dtype=np.float32)
        face_v=np.zeros(state.num_grids,dtype=np.float32)
        sample=make_transfer_sample(
            points,particle_velocity,face_u,face_v,state.grid_len
        )
        warp_sample=train.to_warp_one_step_sample(sample,self.device)
        pred_grid=self.network.p2g_with_neighbors(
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
        wp.launch(
            mac_output_to_center_grid,
            dim=state.num_grids,
            inputs=[
                pred_grid,state.grid_velocity,state.grid_len,state.num_grids,
            ],
            device=self.device,
        )

    def g2p(self,state):
        points=state.particle_pos.numpy().astype(np.float32)
        grid_velocity=state.grid_velocity.numpy().astype(np.float32)
        face_u,face_v=center_grid_to_mac_faces(grid_velocity,state.grid_len)
        particle_guess=np.zeros((state.num_particles,2),dtype=np.float32)
        sample=make_transfer_sample(
            points,particle_guess,face_u,face_v,state.grid_len
        )
        warp_sample=train.to_warp_one_step_sample(sample,self.device)
        pred_particle=self.network.g2p_with_neighbors(
            warp_sample["particle_pos0"],
            warp_sample["particle_velocity0"],
            warp_sample["face_u0"],
            warp_sample["face_v0"],
            warp_sample["g2p_neighbors"],
            warp_sample["particle_count"],
            warp_sample["grid_count"],
            warp_sample["grid_len"],
            train.G2P_MAX_CONTEXT,
        )
        self._copy_particle_output(pred_particle,state)

    def velocity(self):
        return self.particle_velocity


def apply_grid_physics(state):
    wp.launch(
        kernels.copy_grid_velocity,
        dim=state.num_grids,
        inputs=[state.grid_velocity,state.old_grid_velocity,state.num_grids],
        device=state.device,
    )
    wp.launch(
        kernels.apply_viscosity,
        dim=state.num_grids,
        inputs=[
            state.grid_velocity,state.old_grid_velocity,DT,MU,
            state.grid_size,state.grid_len,state.num_grids,
        ],
        device=state.device,
    )
    wp.launch(
        kernels.compute_divergence,
        dim=state.num_grids,
        inputs=[
            state.grid_velocity,state.divergence,state.grid_size,
            state.grid_len,state.num_grids,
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
        dim=state.num_grids,
        inputs=[
            state.grid_density,state.divergence,state.pressure_rhs,
            state.pressure_rhs_mean,RHO0,DT,BETA,state.grid_size,
            state.num_grids,
        ],
        device=state.device,
    )
    wp.launch(
        kernels.center_pressure_rhs,
        dim=state.num_grids,
        inputs=[
            state.pressure_rhs,state.pressure_rhs_mean,
            state.pressure_anchor,state.num_grids,
        ],
        device=state.device,
    )
    state.grid_pressure.zero_()
    state.pressure_solver()
    wp.launch(
        kernels.update_grid_velocity_pressure,
        dim=state.num_grids,
        inputs=[
            state.grid_velocity,state.grid_pressure,RHO0,DT,state.grid_size,
            state.grid_len,state.num_grids,
        ],
        device=state.device,
    )


def update_particles(state,model):
    wp.launch(
        kernels.update_particle_position,
        dim=state.num_particles,
        inputs=[
            state.particle_pos,model.velocity(),state.grid_idx,DT,
            state.grid_size,state.grid_len,state.num_particles,
        ],
        device=state.device,
    )


def compute_metrics(state,step,base_grid_velocity):
    time_value=step*DT
    velocity=state.grid_velocity.numpy().astype(np.float64)
    density=state.grid_density.numpy().astype(np.float64)
    base=base_grid_velocity.astype(np.float64)
    exact_amp=exact_amplitude(time_value)
    exact=exact_amp*base
    velocity_error=np.sqrt(
        np.mean(np.sum((velocity-exact)**2,axis=-1))/
        (np.mean(np.sum(exact**2,axis=-1))+MASS_EPS)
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
        np.sum(residual_field*residual_field,dtype=np.float64)/
        (np.sum((amp*base)*(amp*base),dtype=np.float64)+MASS_EPS)
    )
    return (
        float(step),float(time_value),float(velocity_error),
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


def make_model(name,device,num_particles,checkpoint_path=None):
    normalized=name.lower()
    if normalized=="pic":
        return PICModel(device,num_particles)
    if normalized=="apic":
        return APICModel(device,num_particles,APIC_LAMBDA)
    if normalized=="polypic":
        return PolyPICModel(
            device,num_particles,POLYPIC_LAMBDA,POLYPIC_EIGEN_TOLERANCE
        )
    if normalized=="attention":
        return AttentionModel(device,num_particles,checkpoint_path)
    raise ValueError(f"Unknown GreenVortex method: {name}")


def run_method(name,grid_len=GRID_LEN,steps=STEPS,device=DEVICE,output_dir=OUTPUT_DIR,checkpoint_path=None,save_particles=True):
    grid_len=int(grid_len)
    steps=int(steps)
    output_suffix=f"_{grid_len}_{steps}"
    grid_positions=create_grid_positions(grid_len)
    positions=initial_particles(grid_len)
    grid_velocity=exact_velocity(grid_positions,0.0)
    state=SimulationState(device,positions,grid_velocity,grid_len)
    model=make_model(name,device,state.num_particles,checkpoint_path)
    start=time.perf_counter()
    print(f"run={name},steps={steps},grid={grid_len},particles={state.num_particles}")
    if name.lower()=="attention":
        print(f"attention_checkpoint={model.checkpoint_path},epoch={model.epoch}")
    model.initialize(state)
    base=base_velocity(grid_positions).astype(np.float64)
    particle_frames=None
    if save_particles:
        particle_frames=np.empty(
            (steps+1,state.num_particles,2),dtype=np.float32
        )
        particle_frames[0]=state.particle_pos.numpy()
    metrics=[compute_metrics(state,0,base)]
    for step in range(1,steps+1):
        for _ in range(SUBSTEP):
            model.p2g(state)
            apply_grid_physics(state)
            model.g2p(state)
            update_particles(state,model)
        if save_particles:
            particle_frames[step]=state.particle_pos.numpy()
        metrics.append(compute_metrics(state,step,base))
        if step%25==0 or step==steps:
            latest=metrics[-1]
            print(
                f"run={name},step={step}/{steps},"
                f"vel_l2={latest[2]:.6e},amp_l2={latest[6]:.6e},"
                f"residual={latest[7]:.6e}"
            )
    elapsed=time.perf_counter()-start
    rows=np.asarray(metrics,dtype=np.float64)
    os.makedirs(output_dir,exist_ok=True)
    csv_path=os.path.join(output_dir,f"{name}{output_suffix}.csv")
    npz_path=os.path.join(output_dir,f"{name}{output_suffix}.npz")
    write_metrics(csv_path,rows)
    payload={
        "metrics":rows,
        "metric_columns":np.asarray(METRIC_COLUMNS),
        "dt":np.asarray([DT],dtype=np.float32),
        "mu":np.asarray([MU],dtype=np.float32),
        "grid_len":np.asarray([grid_len],dtype=np.int32),
        "steps":np.asarray([steps],dtype=np.int32),
        "elapsed_seconds":np.asarray([elapsed],dtype=np.float64),
    }
    if particle_frames is not None:
        payload["particle_pos"]=particle_frames
    if name.lower()=="attention":
        payload["checkpoint_path"]=np.asarray([model.checkpoint_path])
        payload["checkpoint_epoch"]=np.asarray([model.epoch],dtype=np.int64)
    np.savez(npz_path,**payload)
    print(f"saved={csv_path}")
    print(f"saved={npz_path}")
    return {
        "name":name,
        "metrics":rows,
        "csv_path":csv_path,
        "npz_path":npz_path,
        "elapsed_seconds":elapsed,
    }


def plot_results(results,grid_len,steps,output_dir):
    import matplotlib.pyplot as plt

    paths=[]
    metric_indices=(2,6,7)
    metric_names=("velocity_l2","amp_l2","residual")
    figure,axes=plt.subplots(1,3,figsize=(13.0,3.8),dpi=160)
    for axis,metric_index,metric_name in zip(axes,metric_indices,metric_names):
        for result in results:
            rows=result["metrics"]
            axis.plot(rows[:,0],rows[:,metric_index],label=result["name"])
        axis.set_title(metric_name)
        axis.set_xlabel("step")
        axis.set_yscale("log")
        axis.grid(True,alpha=0.25)
    axes[0].set_ylabel("relative error")
    axes[-1].legend(loc="best",fontsize=8)
    figure.tight_layout()
    path=os.path.join(output_dir,f"green_vortex_errors_{grid_len}_{steps}.png")
    figure.savefig(path,bbox_inches="tight")
    plt.close(figure)
    paths.append(path)
    return paths


def write_summary(results,grid_len,steps,output_dir):
    rows=[]
    for result in results:
        final=result["metrics"][-1]
        rows.append(
            (
                result["name"],final[2],final[3],final[6],final[7],
                result["elapsed_seconds"],result["csv_path"],result["npz_path"],
            )
        )
    summary_path=os.path.join(output_dir,f"summary_{grid_len}_{steps}.csv")
    with open(summary_path,"w",encoding="utf-8") as file:
        file.write(
            "method,velocity_l2,density_l2,amp_l2,residual,"
            "elapsed_seconds,csv_path,npz_path\n"
        )
        for row in rows:
            file.write(
                f"{row[0]},{row[1]:.10e},{row[2]:.10e},"
                f"{row[3]:.10e},{row[4]:.10e},{row[5]:.6f},"
                f"{row[6]},{row[7]}\n"
            )
    report_path=os.path.join(output_dir,f"report_{grid_len}_{steps}.md")
    with open(report_path,"w",encoding="utf-8") as file:
        file.write(f"# GreenVortex {steps} Steps\n\n")
        file.write(f"- grid_len: {grid_len}\n")
        file.write(f"- dt: {DT}\n")
        file.write(f"- mu: {MU}\n")
        file.write(f"- attention checkpoint: {ATTENTION_CHECKPOINT}\n\n")
        file.write("| method | velocity_l2 | density_l2 | amp_l2 | residual |\n")
        file.write("|---|---:|---:|---:|---:|\n")
        for row in rows:
            file.write(
                f"| {row[0]} | {row[1]:.6e} | {row[2]:.6e} | "
                f"{row[3]:.6e} | {row[4]:.6e} |\n"
            )
    return summary_path,report_path


def main(steps=STEPS,grid_len=GRID_LEN,methods=METHODS,device=DEVICE,checkpoint_path=None,output_dir=OUTPUT_DIR,save_particles=True):
    set_warp_cache()
    wp.init()
    os.makedirs(output_dir,exist_ok=True)
    selected=tuple(methods)
    results=[]
    for name in selected:
        results.append(
            run_method(
                name,grid_len=grid_len,steps=steps,device=device,
                output_dir=output_dir,checkpoint_path=checkpoint_path,
                save_particles=save_particles,
            )
        )
    plot_paths=plot_results(results,grid_len,steps,output_dir)
    summary_path,report_path=write_summary(results,grid_len,steps,output_dir)
    print(f"saved={summary_path}")
    print(f"saved={report_path}")
    for path in plot_paths:
        print(f"saved={path}")
    return {
        "results":results,
        "summary_path":summary_path,
        "report_path":report_path,
        "plot_paths":plot_paths,
    }


if __name__=="__main__":
    main()
