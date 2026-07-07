import json
import os
import sys
import time

import numpy as np
import warp as wp
from warp.optim import Adam


PHASE7_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE7_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase7")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
LOG_PATH=os.path.join(OUTPUT_DIR,"train_log.jsonl")
STATE_PATH=os.path.join(OUTPUT_DIR,"state.json")
CONTROL_PATH=os.path.join(OUTPUT_DIR,"control.json")
PHASE7_PHASE1_LATEST=os.path.join(CHECKPOINT_DIR,"phase1_latest.npz")
PHASE7_PHASE2_LATEST=os.path.join(CHECKPOINT_DIR,"phase2_latest.npz")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(CHECKPOINT_DIR,exist_ok=True)
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)
if PHASE7_DIR not in sys.path:
    sys.path.insert(0,PHASE7_DIR)


import kernel
from diff.phase1 import train as phase1_train
from diff.phase2 import train as phase2_train
from random_points.generate import JITTER_FRACTION,SET_COUNT,phase1_sampler
from model import Phase7Model,clear_parameter_gradients,save_phase_checkpoint


DEVICE="cuda:0"
TRAIN_SEED=7
RESOLUTION_SEED=11
TRAIN_GRID_RESOLUTIONS=(32,40,48,56,64,72)
VALIDATION_GRID_RESOLUTIONS=(44,52,60,72)
BATCH_SIZE=1
MAX_UPDATES=50000
LOG_INTERVAL=100
CHECKPOINT_INTERVAL=500
TEACHER_SCALE=5
DT=0.01
MU=0.001
BETA=0.05
RHO0=1.0
U_REF=1.0
MASS_EPS=1.0e-8
WEIGHT_EPS=1.0e-8
APIC_LAMBDA=1.0e-8
CG_TOL=1.0e-6
CG_ATOL=1.0e-8
CG_MAXITER=1000
CG_CHECK_EVERY=10
GRADIENT_CLIP=1.0
WEIGHT_DECAY=1.0e-5
INITIAL_K=2
MIN_K=1
MAX_K=16
K_STAGES=(2,4,8,16)
LR=1.0e-4
MIN_LR=1.0e-6
LR_DECAY=0.5
LR_GROWTH=1.2
AUTO_WINDOW=20
PLATEAU_REL_TOL=0.01
SPIKE_RATIO=1.5
LOSS_EPS=1.0e-8
LAMBDA_U=1.0
LAMBDA_V=1.0
LAMBDA_RHO=0.0
LAMBDA_DIV=0.0


def create_grid_positions(grid_len):
    grid_size=1.0/grid_len
    grid_x=np.tile(np.arange(grid_len,dtype=np.float32),grid_len)
    grid_y=np.repeat(np.arange(grid_len,dtype=np.float32),grid_len)
    return np.stack(
        ((grid_x+0.5)*grid_size,(grid_y+0.5)*grid_size),axis=-1
    ).astype(np.float32)


def sample_initial_positions(rng,grid_len):
    set_id,points=phase1_sampler(rng,grid_len,SET_COUNT)
    translation=rng.random(2).astype(np.float32)
    positions=np.mod(points+translation,1.0).astype(np.float32)
    return set_id,positions


def sample_jittered_positions(rng,grid_len):
    subgrid_len=2*grid_len
    count=subgrid_len*subgrid_len
    coordinate=np.arange(subgrid_len,dtype=np.float32)+0.5
    x=np.tile(coordinate,subgrid_len)
    y=np.repeat(coordinate,subgrid_len)
    base=np.stack((x,y),axis=-1)
    jitter=rng.uniform(
        -JITTER_FRACTION,JITTER_FRACTION,size=(count,2)
    ).astype(np.float32)
    points=((base+jitter)/float(subgrid_len)).astype(np.float32)
    translation=rng.random(2).astype(np.float32)
    return np.mod(points+translation,1.0).astype(np.float32)


def write_json(path,data):
    temporary=path+".tmp"
    with open(temporary,"w",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,indent=2)
        file.write("\n")
    os.replace(temporary,path)


def append_jsonl(path,data):
    with open(path,"a",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,sort_keys=True)
        file.write("\n")


def default_control():
    return {
        "stop":False,
        "save_now":False,
        "K":None,
        "lr":None,
        "mode":"joint",
        "auto":True,
        "note":"",
    }


def ensure_control_file():
    if not os.path.exists(CONTROL_PATH):
        write_json(CONTROL_PATH,default_control())


def read_control():
    ensure_control_file()
    with open(CONTROL_PATH,"r",encoding="utf-8") as file:
        data=json.load(file)
    base=default_control()
    base.update(data)
    return base


def phase7_resume_checkpoints():
    if (
        os.path.isfile(PHASE7_PHASE1_LATEST)
        and os.path.isfile(PHASE7_PHASE2_LATEST)
    ):
        return PHASE7_PHASE1_LATEST,PHASE7_PHASE2_LATEST
    return None,None


def checkpoint_training_state(path):
    with np.load(path,allow_pickle=False) as checkpoint:
        update=int(checkpoint["update"][0])
        K=int(checkpoint["K"][0]) if "K" in checkpoint else INITIAL_K
        lr=float(checkpoint["lr"][0]) if "lr" in checkpoint else LR
    return update,K,lr


def fast_forward_rngs(data_rng,resolution_rng,updates):
    for _ in range(updates):
        grid_len=int(resolution_rng.choice(TRAIN_GRID_RESOLUTIONS))
        sample_initial_positions(data_rng,grid_len)
        teacher_grid_len=grid_len*TEACHER_SCALE
        sample_jittered_positions(data_rng,teacher_grid_len)
        phase1_train.sample_fourier_field(data_rng)


def next_k(current):
    for value in K_STAGES:
        if value>current:
            return min(value,MAX_K)
    return current


def optimizer_for(parameters,learning_rate):
    return Adam(
        [parameter.reshape((parameter.size,)) for parameter in parameters],
        lr=learning_rate,
        betas=(0.9,0.999),
        eps=1.0e-8,
    )


def clip_gradients(parameters,device):
    norm_square=wp.zeros(1,dtype=float,device=device)
    gradients=[]
    for parameter in parameters:
        gradient=parameter.grad.reshape((parameter.size,))
        gradients.append(gradient)
        wp.launch(
            phase1_train.sum_gradient_square,
            dim=gradient.size,
            inputs=[gradient,norm_square],
            device=device,
        )
    gradient_norm=float(np.sqrt(norm_square.numpy()[0]))
    if gradient_norm>GRADIENT_CLIP:
        scale=GRADIENT_CLIP/(gradient_norm+1.0e-12)
        for gradient in gradients:
            wp.launch(
                phase1_train.scale_gradient,
                dim=gradient.size,
                inputs=[gradient,scale],
                device=device,
            )
    return gradients,gradient_norm


def apply_adamw(optimizer,parameters,learning_rate,device):
    gradients,gradient_norm=clip_gradients(parameters,device)
    decay=1.0-learning_rate*WEIGHT_DECAY
    for parameter in parameters:
        flat=parameter.reshape((parameter.size,))
        wp.launch(
            phase1_train.apply_weight_decay,
            dim=flat.size,
            inputs=[flat,decay],
            device=device,
        )
    optimizer.lr=learning_rate
    optimizer.step(gradients)
    return gradient_norm


class RolloutState:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.grid_size=1.0/grid_len
        self.num_grids=grid_len*grid_len
        self.num_particles=4*self.num_grids
        self.mass=RHO0/self.num_particles
        self.total_mass=self.mass*self.num_particles
        self.pressure_anchor=self.num_grids-1
        self.grid_pos=wp.array(
            create_grid_positions(grid_len),dtype=wp.vec2,device=self.device
        )
        self.particle_pos=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.grid_idx=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.grid_mass=wp.zeros(self.num_grids,dtype=float,device=self.device)
        self.grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_velocity=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.old_grid_velocity=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_density=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.divergence=wp.zeros(self.num_grids,dtype=float,device=self.device)
        self.pressure=wp.zeros(self.num_grids,dtype=float,device=self.device)
        self.pressure_rhs=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pressure_rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.pressure_solver=kernel.create_pressure_cg(
            self.pressure,self.pressure_rhs,grid_len,self.num_grids,
            self.pressure_anchor,CG_TOL,CG_ATOL,CG_MAXITER,CG_CHECK_EVERY,
        )

    def set_positions(self,positions):
        self.particle_pos.assign(positions)
        wp.launch(
            kernel.compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_size,self.grid_len,
                self.num_particles,
            ],
            device=self.device,
        )

    def clear_transfer(self):
        wp.launch(
            kernel.clear_grid,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,self.num_grids,
            ],
            device=self.device,
        )

    def normalize(self):
        wp.launch(
            kernel.normalize_grid,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,self.grid_size,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )

    def physics_forward(self):
        wp.launch(
            kernel.copy_grid_velocity,
            dim=self.num_grids,
            inputs=[self.grid_velocity,self.old_grid_velocity,self.num_grids],
            device=self.device,
        )
        wp.launch(
            kernel.apply_viscosity,
            dim=self.num_grids,
            inputs=[
                self.grid_velocity,self.old_grid_velocity,DT,MU,
                self.grid_size,self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.compute_divergence,
            dim=self.num_grids,
            inputs=[
                self.grid_velocity,self.divergence,self.grid_size,
                self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        self.pressure_rhs_mean.zero_()
        wp.launch(
            kernel.build_pressure_rhs,
            dim=self.num_grids,
            inputs=[
                self.grid_density,self.divergence,self.pressure_rhs,
                self.pressure_rhs_mean,RHO0,DT,BETA,self.grid_size,
                self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.center_pressure_rhs,
            dim=self.num_grids,
            inputs=[
                self.pressure_rhs,self.pressure_rhs_mean,
                self.pressure_anchor,self.num_grids,
            ],
            device=self.device,
        )
        self.pressure.zero_()
        self.pressure_solver()
        wp.launch(
            kernel.update_grid_velocity_pressure,
            dim=self.num_grids,
            inputs=[
                self.grid_velocity,self.pressure,RHO0,DT,self.grid_size,
                self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.compute_divergence,
            dim=self.num_grids,
            inputs=[
                self.grid_velocity,self.divergence,self.grid_size,
                self.grid_len,self.num_grids,
            ],
            device=self.device,
        )


class AdjointPressure:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.grid_size=1.0/grid_len
        self.num_grids=grid_len*grid_len
        self.pressure_anchor=self.num_grids-1
        self.rhs=wp.zeros(self.num_grids,dtype=float,device=self.device)
        self.rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.solution=wp.zeros(self.num_grids,dtype=float,device=self.device)
        self.grad_viscous=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grad_input=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.solver=kernel.create_pressure_cg(
            self.solution,self.rhs,grid_len,self.num_grids,
            self.pressure_anchor,CG_TOL,CG_ATOL,CG_MAXITER,CG_CHECK_EVERY,
        )

    def backward(self,grad_projected):
        self.rhs.zero_()
        self.rhs_mean.zero_()
        wp.launch(
            kernel.build_pressure_adjoint_rhs,
            dim=self.num_grids,
            inputs=[
                grad_projected,self.rhs,self.rhs_mean,RHO0,DT,
                self.grid_size,self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.center_pressure_rhs,
            dim=self.num_grids,
            inputs=[
                self.rhs,self.rhs_mean,self.pressure_anchor,self.num_grids,
            ],
            device=self.device,
        )
        self.solution.zero_()
        self.solver()
        wp.launch(
            kernel.pressure_projection_velocity_adjoint,
            dim=self.num_grids,
            inputs=[
                grad_projected,self.solution,self.grad_viscous,RHO0,DT,
                self.grid_size,self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.apply_viscosity_adjoint,
            dim=self.num_grids,
            inputs=[
                self.grad_viscous,self.grad_input,DT,MU,self.grid_size,
                self.grid_len,self.num_grids,
            ],
            device=self.device,
        )
        return self.grad_input


class TeacherState(RolloutState):
    def __init__(self,device,student_grid_len):
        super().__init__(device,student_grid_len*TEACHER_SCALE)
        self.student_grid_len=student_grid_len
        self.student_num_grids=student_grid_len*student_grid_len
        self.student_grid_size=1.0/student_grid_len
        self.particle_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.particle_affine=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.target_grid_velocity=wp.empty(
            (self.student_num_grids,2),dtype=float,device=self.device
        )
        self.target_grid_density=wp.empty(
            self.student_num_grids,dtype=float,device=self.device
        )
        self.target_particle_velocity=None

    def initialize(self,positions,grid_velocity):
        self.set_positions(positions)
        self.grid_velocity.assign(grid_velocity)
        wp.launch(
            kernel.apic_g2p,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.grid_velocity,self.particle_velocity,
                self.particle_affine,self.grid_size,self.grid_len,
                WEIGHT_EPS,APIC_LAMBDA,self.num_particles,
            ],
            device=self.device,
        )

    def step(self):
        self.clear_transfer()
        wp.launch(
            kernel.apic_p2g,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.particle_velocity,self.particle_affine,
                self.grid_idx,self.grid_pos,self.grid_mass,self.grid_momentum,
                self.mass,self.grid_size,self.grid_len,self.num_particles,
            ],
            device=self.device,
        )
        self.normalize()
        self.physics_forward()
        wp.launch(
            kernel.apic_g2p,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.grid_velocity,self.particle_velocity,
                self.particle_affine,self.grid_size,self.grid_len,
                WEIGHT_EPS,APIC_LAMBDA,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            kernel.update_particle_position,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.particle_velocity,self.grid_idx,DT,
                self.grid_size,self.grid_len,self.num_particles,
            ],
            device=self.device,
        )

    def build_targets(self,student_particle_pos,student_num_particles):
        wp.launch(
            kernel.downsample_teacher_grid,
            dim=self.student_num_grids,
            inputs=[
                self.grid_mass,self.grid_velocity,self.target_grid_velocity,
                self.target_grid_density,self.student_grid_size,self.grid_len,
                self.student_grid_len,TEACHER_SCALE,MASS_EPS,
                self.student_num_grids,
            ],
            device=self.device,
        )
        self.target_particle_velocity=wp.empty(
            student_num_particles,dtype=wp.vec2,device=self.device
        )
        wp.launch(
            kernel.sample_grid_to_particles,
            dim=student_num_particles,
            inputs=[
                student_particle_pos,self.grid_pos,self.grid_velocity,
                self.target_particle_velocity,self.grid_size,self.grid_len,
                WEIGHT_EPS,student_num_particles,
            ],
            device=self.device,
        )


def initial_teacher_grid_velocity(grid_len,field):
    positions=create_grid_positions(grid_len)
    return phase1_train.evaluate_fourier_field(positions,field)


def grid_loss_and_grad(student,target_velocity,target_density,loss_weight):
    stats=wp.zeros(5,dtype=float,device=student.device)
    wp.launch(
        kernel.accumulate_grid_loss_stats,
        dim=student.num_grids,
        inputs=[
            student.grid_velocity,target_velocity,student.grid_density,
            target_density,student.grid_mass,student.divergence,stats,
            RHO0,student.grid_size,student.num_grids,
        ],
        device=student.device,
    )
    grad=wp.empty(
        (student.num_grids,2),dtype=float,device=student.device
    )
    wp.launch(
        kernel.build_grid_loss_grad,
        dim=student.num_grids,
        inputs=[
            student.grid_velocity,target_velocity,student.grid_mass,
            student.divergence,stats,grad,LAMBDA_U*loss_weight,
            LAMBDA_DIV*loss_weight,student.grid_size,student.grid_len,
            LOSS_EPS,student.num_grids,
        ],
        device=student.device,
    )
    values=stats.numpy()
    velocity_loss=values[0]/(values[1]+LOSS_EPS)
    density_loss=values[2]/(values[3]+LOSS_EPS)
    div_loss=values[4]
    weighted=(
        LAMBDA_U*velocity_loss
        +LAMBDA_RHO*density_loss
        +LAMBDA_DIV*div_loss
    )*loss_weight
    return grad,{
        "grid_velocity_loss":float(velocity_loss),
        "density_loss":float(density_loss),
        "divergence_loss":float(div_loss),
        "grid_loss":float(weighted),
    }


def diagnostics(student):
    stats=wp.zeros(3,dtype=float,device=student.device)
    wp.launch(
        kernel.momentum_energy_stats,
        dim=student.num_grids,
        inputs=[student.grid_velocity,student.grid_mass,stats,student.num_grids],
        device=student.device,
    )
    values=stats.numpy()
    return {
        "momentum_x":float(values[0]),
        "momentum_y":float(values[1]),
        "energy":float(values[2]),
    }


def prepare_rollout_states(device,grid_len,rng):
    student=RolloutState(device,grid_len)
    teacher=TeacherState(device,grid_len)
    _,student_positions=sample_initial_positions(rng,grid_len)
    teacher_positions=sample_jittered_positions(rng,teacher.grid_len)
    field=phase1_train.sample_fourier_field(rng)
    teacher_grid_velocity=initial_teacher_grid_velocity(teacher.grid_len,field)
    student.set_positions(student_positions)
    teacher.initialize(teacher_positions,teacher_grid_velocity)
    teacher.build_targets(student.particle_pos,student.num_particles)
    initial_particle_velocity=teacher.target_particle_velocity.numpy()
    return student,teacher,student_positions,initial_particle_velocity


def save_checkpoints(model,update,losses,reason,K,lr):
    metadata={
        "phase":np.asarray([7],dtype=np.int32),
        "K":np.asarray([K],dtype=np.int32),
        "lr":np.asarray([lr],dtype=np.float32),
        "reason":reason,
    }
    p1_path=os.path.join(
        CHECKPOINT_DIR,f"phase1_model1_19400_rollout_update_{update}.npz"
    )
    p2_path=os.path.join(
        CHECKPOINT_DIR,f"phase2_model1_8000_rollout_update_{update}.npz"
    )
    latest_p1=os.path.join(CHECKPOINT_DIR,"phase1_latest.npz")
    latest_p2=os.path.join(CHECKPOINT_DIR,"phase2_latest.npz")
    save_phase_checkpoint(
        p1_path,update,model.p2g_encoder,model.p2g_model,losses,metadata
    )
    save_phase_checkpoint(
        p2_path,update,model.g2p_encoder,model.g2p_model,losses,metadata
    )
    save_phase_checkpoint(
        latest_p1,update,model.p2g_encoder,model.p2g_model,losses,metadata
    )
    save_phase_checkpoint(
        latest_p2,update,model.g2p_encoder,model.g2p_model,losses,metadata
    )
    return p1_path,p2_path


class AutoController:
    def __init__(self,K,lr):
        self.K=K
        self.lr=lr
        self.losses=[]
        self.actions=[]

    def update(self,loss):
        self.losses.append(float(loss))
        action="keep"
        if len(self.losses)>=2 and self.losses[-1]>SPIKE_RATIO*self.losses[-2]:
            self.lr=max(MIN_LR,self.lr*LR_DECAY)
            self.K=max(MIN_K,self.K//2)
            action="spike_reduce_lr_K"
        elif len(self.losses)>=AUTO_WINDOW:
            window=self.losses[-AUTO_WINDOW:]
            first=float(np.mean(window[:AUTO_WINDOW//2]))
            second=float(np.mean(window[AUTO_WINDOW//2:]))
            relative=(first-second)/(abs(first)+LOSS_EPS)
            if relative<PLATEAU_REL_TOL:
                self.lr=max(MIN_LR,self.lr*LR_DECAY)
                action="plateau_reduce_lr"
            elif relative>4.0*PLATEAU_REL_TOL and self.K<MAX_K:
                self.K=next_k(self.K)
                self.lr=min(LR,self.lr*LR_GROWTH)
                action="stable_increase_K"
        self.actions.append(action)
        return action

    def apply_control(self,control):
        action=None
        if control.get("K") is not None:
            self.K=int(control["K"])
            action="manual_K"
        if control.get("lr") is not None:
            self.lr=float(control["lr"])
            action="manual_lr" if action is None else action+"_lr"
        return action


def run_update(model,optimizers,parameters_by_mode,device,grid_len,K,lr,rng,mode):
    student,teacher,positions,particle_velocity=prepare_rollout_states(
        device,grid_len,rng
    )
    adjoint=AdjointPressure(device,grid_len)
    total_loss=0.0
    step_metrics=[]
    clear_parameter_gradients(model.parameters())
    for step in range(1,K+1):
        loss_weight=1.0/float(K)
        grid_velocity,_,grid_mass=model.learned_p2g(
            grid_len,positions,particle_velocity
        )
        wp.launch(
            kernel.copy_grid_velocity,
            dim=student.num_grids,
            inputs=[grid_velocity,student.grid_velocity,student.num_grids],
            device=student.device,
        )
        wp.launch(
            kernel.copy_grid_mass_density,
            dim=student.num_grids,
            inputs=[
                grid_mass,student.grid_mass,student.grid_density,
                student.grid_size,student.num_grids,
            ],
            device=student.device,
        )
        student.physics_forward()
        teacher.step()
        teacher.build_targets(student.particle_pos,student.num_particles)
        grid_grad,metrics=grid_loss_and_grad(
            student,teacher.target_grid_velocity,teacher.target_grid_density,
            loss_weight,
        )
        p2g_grad=adjoint.backward(grid_grad)
        model.backward_p2g(p2g_grad)
        particle_velocity_array,g2p_loss=model.learned_g2p(
            grid_len,
            student.particle_pos.numpy(),
            student.grid_velocity.numpy(),
            teacher.target_particle_velocity.numpy(),
            loss_weight*LAMBDA_V,
        )
        model.backward_g2p()
        g2p_loss_value=float(g2p_loss.numpy()[0])
        total_loss+=metrics["grid_loss"]+g2p_loss_value
        metrics["particle_loss"]=g2p_loss_value
        metrics.update(diagnostics(student))
        step_metrics.append(metrics)
        wp.launch(
            kernel.update_particle_position,
            dim=student.num_particles,
            inputs=[
                student.particle_pos,particle_velocity_array,student.grid_idx,
                DT,student.grid_size,student.grid_len,student.num_particles,
            ],
            device=student.device,
        )
        positions=student.particle_pos.numpy()
        particle_velocity=particle_velocity_array.numpy()
    grad_norms={}
    selected=parameters_by_mode[mode]
    grad_norm=apply_adamw(optimizers[mode],selected,lr,student.device)
    grad_norms[mode]=grad_norm
    clear_parameter_gradients(model.parameters())
    return total_loss,step_metrics,grad_norms


def train(
    device=DEVICE,
    max_updates=MAX_UPDATES,
    initial_K=INITIAL_K,
    initial_lr=LR,
):
    ensure_control_file()
    data_rng=np.random.default_rng(TRAIN_SEED)
    resolution_rng=np.random.default_rng(RESOLUTION_SEED)
    phase1_checkpoint,phase2_checkpoint=phase7_resume_checkpoints()
    resume_update=0
    resume_K=initial_K
    resume_lr=initial_lr
    if phase1_checkpoint is not None:
        phase1_update,phase1_K,phase1_lr=checkpoint_training_state(
            phase1_checkpoint
        )
        phase2_update,phase2_K,phase2_lr=checkpoint_training_state(
            phase2_checkpoint
        )
        if phase1_update!=phase2_update:
            raise ValueError(
                f"Phase7 latest checkpoint mismatch:"
                f" phase1={phase1_update},phase2={phase2_update}"
            )
        if phase1_K!=phase2_K or abs(phase1_lr-phase2_lr)>1.0e-12:
            raise ValueError(
                f"Phase7 latest training state mismatch:"
                f" phase1=({phase1_K},{phase1_lr}),"
                f"phase2=({phase2_K},{phase2_lr})"
            )
        resume_update=phase1_update
        resume_K=phase1_K
        resume_lr=phase1_lr
        print(
            f"phase7 resume update={resume_update},"
            f"phase1={phase1_checkpoint},phase2={phase2_checkpoint}"
        )
        fast_forward_rngs(data_rng,resolution_rng,resume_update)
        model=Phase7Model(device,phase1_checkpoint,phase2_checkpoint)
    else:
        model=Phase7Model(device)
    parameters_by_mode={
        "phase1":model.p2g_parameters(),
        "phase2":model.g2p_parameters(),
        "joint":model.parameters(),
    }
    optimizers={
        name:optimizer_for(parameters,resume_lr)
        for name,parameters in parameters_by_mode.items()
    }
    controller=AutoController(resume_K,resume_lr)
    losses=[]
    start=time.time()
    for update in range(resume_update+1,max_updates+1):
        control=read_control()
        manual_action=controller.apply_control(control)
        if control.get("stop"):
            save_checkpoints(
                model,update-1,losses,"manual_stop",controller.K,
                controller.lr,
            )
            break
        mode=str(control.get("mode") or "joint")
        if mode not in parameters_by_mode:
            raise ValueError(f"Unknown training mode {mode}")
        grid_len=int(resolution_rng.choice(TRAIN_GRID_RESOLUTIONS))
        loss,step_metrics,grad_norms=run_update(
            model,optimizers,parameters_by_mode,device,grid_len,
            controller.K,controller.lr,data_rng,mode,
        )
        losses.append(loss)
        auto_action="manual"
        if control.get("auto",True):
            auto_action=controller.update(loss)
        if manual_action is not None:
            auto_action=manual_action
        entry={
            "time":time.time(),
            "elapsed":time.time()-start,
            "update":update,
            "grid":grid_len,
            "K":controller.K,
            "lr":controller.lr,
            "mode":mode,
            "loss":float(loss),
            "grad_norms":grad_norms,
            "action":auto_action,
            "step_metrics":step_metrics,
            "control_note":control.get("note",""),
        }
        append_jsonl(LOG_PATH,entry)
        write_json(STATE_PATH,entry)
        if (
            update%LOG_INTERVAL==0
            or update==1
            or update==max_updates
        ):
            print(
                f"phase7 update={update}/{max_updates},grid={grid_len},"
                f"K={controller.K},lr={controller.lr:.3e},mode={mode},"
                f"loss={loss:.8e},action={auto_action},"
                f"grad={grad_norms.get(mode,0.0):.6e}"
            )
        if (
            update%CHECKPOINT_INTERVAL==0
            or update==max_updates
            or control.get("save_now")
        ):
            save_checkpoints(
                model,update,losses,"interval_or_manual",controller.K,
                controller.lr,
            )
    return model,losses


if __name__=="__main__":
    train()
