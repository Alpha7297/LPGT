import os
import sys


PHASE2_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE2_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase2")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(CHECKPOINT_DIR,exist_ok=True)
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)
if PHASE2_DIR not in sys.path:
    sys.path.insert(0,PHASE2_DIR)


import numpy as np
import warp as wp
from warp.optim import Adam

import kernels
import layers
from random_points.generate import GRID_RESOLUTIONS as SUPPORTED_GRID_RESOLUTIONS
from random_points.generate import PARTICLES_PER_CELL
from random_points.generate import SET_COUNT
from random_points.generate import phase1_sampler


DEVICE="cuda:0"
MODEL_NAME="model1"
TRAIN_SEED=0
RESOLUTION_SEED=1
TRAIN_GRID_RESOLUTIONS=(32,40,48,56,64,72)
BATCH_SIZE=4
MAX_UPDATES=10000
LEARNING_RATE=0.001
WEIGHT_DECAY=1.0e-5
GRADIENT_CLIP=1.0
LOG_INTERVAL=10
CHECKPOINT_INTERVAL=100

FOURIER_NORMALIZATION_GRID_LEN=256
RHO0=1.0
U_REF=1.0
MASS_EPS=1.0e-8
GRID_FEATURE_DIM=9
LATENT_DIM=16
NEIGHBOUR_FEATURE_DIM=7
NEIGHBOUR_HIDDEN_DIM=32
DELTA_VELOCITY_SCALE=1.0
AFFINE_SCALE=2.0

Vec16=wp.types.vector(length=16,dtype=wp.float32)
Vec32=wp.types.vector(length=32,dtype=wp.float32)


@wp.kernel
def compute_grid_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_size:float,
    grid_len:int,
    particles_per_sample:int,
    grids_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        x=wp.clamp(
            int(wp.floor(particle_pos[particle][0]/grid_size)),0,grid_len-1
        )
        y=wp.clamp(
            int(wp.floor(particle_pos[particle][1]/grid_size)),0,grid_len-1
        )
        batch=particle//particles_per_sample
        grid_idx[particle]=batch*grids_per_sample+y*grid_len+x


@wp.kernel
def scatter_particle_mass(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=kernels.grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len,grid_len
                )
                displacement=kernels.periodic_diff(
                    grid_pos[local_grid],particle_pos[particle],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                wp.atomic_add(
                    grid_mass,grid_base+local_grid,particle_mass*weight
                )


@wp.kernel
def gather_pic_g2p(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    mass_eps:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        velocity=wp.vec2(0.0,0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=kernels.grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len,grid_len
                )
                displacement=kernels.periodic_diff(
                    grid_pos[local_grid],particle_pos[particle],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                grid=grid_base+local_grid
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        particle_velocity[particle]=velocity/wp.max(weight_sum,mass_eps)


@wp.kernel
def scatter_particle_velocity(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_momentum:wp.array2d(dtype=float),
    particle_mass:float,
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=kernels.grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len,grid_len
                )
                displacement=kernels.periodic_diff(
                    grid_pos[local_grid],particle_pos[particle],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                weighted_mass=particle_mass*weight
                velocity=particle_velocity[particle]
                grid=grid_base+local_grid
                wp.atomic_add(
                    grid_momentum,grid,0,weighted_mass*velocity[0]
                )
                wp.atomic_add(
                    grid_momentum,grid,1,weighted_mass*velocity[1]
                )


@wp.kernel
def build_grid_features(
    grid_velocity:wp.array2d(dtype=float),
    roundtrip_momentum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    grid_density:wp.array(dtype=float),
    roundtrip_velocity:wp.array2d(dtype=float),
    roundtrip_error:wp.array(dtype=wp.vec2),
    density_error:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    velocity_scale:float,
    rho0:float,
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        local_grid=grid%grids_per_sample
        grid_base=grid-local_grid
        grid_x=local_grid%grid_len
        grid_y=local_grid//grid_len
        left=grid_base+kernels.grid_id(
            grid_x-1,grid_y,grid_len,grid_len
        )
        right=grid_base+kernels.grid_id(
            grid_x+1,grid_y,grid_len,grid_len
        )
        down=grid_base+kernels.grid_id(
            grid_x,grid_y-1,grid_len,grid_len
        )
        up=grid_base+kernels.grid_id(
            grid_x,grid_y+1,grid_len,grid_len
        )
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        rt_velocity=wp.vec2(
            roundtrip_momentum[grid,0]*inverse_mass,
            roundtrip_momentum[grid,1]*inverse_mass,
        )
        velocity=wp.vec2(grid_velocity[grid,0],grid_velocity[grid,1])
        error=(velocity-rt_velocity)/velocity_scale
        density=grid_mass[grid]/(grid_size*grid_size)
        relative_density=(density-rho0)/rho0
        derivative_scale=0.5/velocity_scale
        du_x_dx=(
            grid_velocity[right,0]-grid_velocity[left,0]
        )*derivative_scale
        du_x_dy=(
            grid_velocity[up,0]-grid_velocity[down,0]
        )*derivative_scale
        du_y_dx=(
            grid_velocity[right,1]-grid_velocity[left,1]
        )*derivative_scale
        du_y_dy=(
            grid_velocity[up,1]-grid_velocity[down,1]
        )*derivative_scale
        grid_density[grid]=density
        roundtrip_velocity[grid,0]=rt_velocity[0]
        roundtrip_velocity[grid,1]=rt_velocity[1]
        roundtrip_error[grid]=error
        density_error[grid]=relative_density
        grid_features[grid,0]=velocity[0]/velocity_scale
        grid_features[grid,1]=velocity[1]/velocity_scale
        grid_features[grid,2]=error[0]
        grid_features[grid,3]=error[1]
        grid_features[grid,4]=relative_density
        grid_features[grid,5]=du_x_dx
        grid_features[grid,6]=du_x_dy
        grid_features[grid,7]=du_y_dx
        grid_features[grid,8]=du_y_dy


@wp.kernel
def grid_neighbour_encode_gather(
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    roundtrip_error:wp.array(dtype=wp.vec2),
    density_error:wp.array(dtype=float),
    hidden_weight:wp.array2d(dtype=float),
    hidden_bias:wp.array(dtype=float),
    output_weight:wp.array2d(dtype=float),
    output_bias:wp.array(dtype=float),
    neighbour_context:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    velocity_scale:float,
    mass_eps:float,
    hidden_dim:int,
    output_dim:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        local_grid=grid%grids_per_sample
        grid_base=grid-local_grid
        grid_x=local_grid%grid_len
        grid_y=local_grid//grid_len
        gathered=Vec16(0.0)
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                if offset_x!=0 or offset_y!=0:
                    local_neighbour=kernels.grid_id(
                        grid_x+offset_x,grid_y+offset_y,grid_len,grid_len
                    )
                    neighbour=grid_base+local_neighbour
                    displacement=kernels.periodic_diff(
                        grid_pos[local_grid],grid_pos[local_neighbour],1.0,1.0
                    )/grid_size
                    weight=(
                        kernels.interpolation_kernel(displacement[0])
                        *kernels.interpolation_kernel(displacement[1])
                    )
                    velocity_difference=wp.vec2(
                        grid_velocity[grid,0]-grid_velocity[neighbour,0],
                        grid_velocity[grid,1]-grid_velocity[neighbour,1],
                    )/velocity_scale
                    density_difference=(
                        density_error[grid]-density_error[neighbour]
                    )
                    error_difference=(
                        roundtrip_error[grid]-roundtrip_error[neighbour]
                    )
                    hidden=Vec32(0.0)
                    for hidden_id in range(hidden_dim):
                        value=hidden_bias[hidden_id]
                        value+=displacement[0]*hidden_weight[0,hidden_id]
                        value+=displacement[1]*hidden_weight[1,hidden_id]
                        value+=velocity_difference[0]*hidden_weight[2,hidden_id]
                        value+=velocity_difference[1]*hidden_weight[3,hidden_id]
                        value+=density_difference*hidden_weight[4,hidden_id]
                        value+=error_difference[0]*hidden_weight[5,hidden_id]
                        value+=error_difference[1]*hidden_weight[6,hidden_id]
                        hidden[hidden_id]=value/(1.0+wp.exp(-value))
                    for output_id in range(output_dim):
                        value=output_bias[output_id]
                        for hidden_id in range(hidden_dim):
                            value+=hidden[hidden_id]*output_weight[
                                hidden_id,output_id
                            ]
                        gathered[output_id]+=weight*value
                    weight_sum+=weight
        inverse_weight=1.0/wp.max(weight_sum,mass_eps)
        for output_id in range(output_dim):
            neighbour_context[grid,output_id]=(
                gathered[output_id]*inverse_weight
            )


@wp.kernel
def gather_grid_latents(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_latent:wp.array2d(dtype=float),
    neighbour_context:wp.array2d(dtype=float),
    particle_context:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    mass_eps:float,
    num_particles:int,
):
    tid=wp.tid()
    if tid<num_particles*32:
        particle=tid//32
        feature=tid%32
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        grid_base=cell-local_cell
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        value=0.0
        weight_sum=0.0
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=kernels.grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len,grid_len
                )
                displacement=kernels.periodic_diff(
                    grid_pos[local_grid],particle_pos[particle],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                grid=grid_base+local_grid
                if feature<16:
                    value+=weight*grid_latent[grid,feature]
                else:
                    value+=weight*neighbour_context[grid,feature-16]
                weight_sum+=weight
        particle_context[particle,feature]=(
            value/wp.max(weight_sum,mass_eps)
        )


@wp.kernel
def phase2_loss(
    particle_velocity:wp.array(dtype=wp.vec2),
    target_velocity:wp.array(dtype=wp.vec2),
    loss:wp.array(dtype=float),
    particle_mass:float,
    total_mass:float,
    velocity_scale:float,
    batch_scale:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        delta=(
            particle_velocity[particle]-target_velocity[particle]
        )/velocity_scale
        wp.atomic_add(
            loss,0,
            batch_scale*particle_mass*wp.dot(delta,delta)/total_mass,
        )


@wp.kernel
def normalize_grid_velocity(
    grid_momentum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
        grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass


@wp.kernel
def sum_gradient_square(
    gradient:wp.array(dtype=float),
    norm_square:wp.array(dtype=float),
):
    tid=wp.tid()
    wp.atomic_add(norm_square,0,gradient[tid]*gradient[tid])


@wp.kernel
def scale_gradient(
    gradient:wp.array(dtype=float),
    scale:float,
):
    tid=wp.tid()
    gradient[tid]*=scale


@wp.kernel
def apply_weight_decay(
    parameter:wp.array(dtype=float),
    decay:float,
):
    tid=wp.tid()
    parameter[tid]*=decay


class FeatureEncoder:
    def __init__(self,device,seed):
        self.device=wp.get_device(device)
        self.grid_encoder=layers.MLP(
            [GRID_FEATURE_DIM,32,LATENT_DIM],self.device,seed
        )
        self.neighbour_hidden=layers.Linear(
            NEIGHBOUR_FEATURE_DIM,NEIGHBOUR_HIDDEN_DIM,self.device,seed+100
        )
        self.neighbour_output=layers.Linear(
            NEIGHBOUR_HIDDEN_DIM,LATENT_DIM,self.device,seed+101
        )

    def __call__(self,state):
        grid_latent=self.grid_encoder(state.grid_features)
        neighbour_context=wp.empty(
            (state.num_grids,LATENT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            grid_neighbour_encode_gather,
            dim=state.num_grids,
            inputs=[
                state.grid_pos,
                state.grid_velocity,
                state.roundtrip_error,
                state.density_error,
                self.neighbour_hidden.weight,
                self.neighbour_hidden.bias,
                self.neighbour_output.weight,
                self.neighbour_output.bias,
                neighbour_context,
                state.grid_size,
                state.grid_len,
                state.grids_per_sample,
                U_REF,
                MASS_EPS,
                NEIGHBOUR_HIDDEN_DIM,
                LATENT_DIM,
                state.num_grids,
            ],
            device=self.device,
        )
        return grid_latent,neighbour_context

    def parameters(self):
        return (
            self.grid_encoder.parameters()
            +self.neighbour_hidden.parameters()
            +self.neighbour_output.parameters()
        )


def create_grid_positions(grid_len):
    grid_size=1.0/grid_len
    grid_x=np.tile(np.arange(grid_len,dtype=np.float32),grid_len)
    grid_y=np.repeat(np.arange(grid_len,dtype=np.float32),grid_len)
    return np.stack(
        ((grid_x+0.5)*grid_size,(grid_y+0.5)*grid_size),axis=-1
    ).astype(np.float32)


GRID_POSITIONS={
    resolution:create_grid_positions(resolution)
    for resolution in SUPPORTED_GRID_RESOLUTIONS
}
FOURIER_NORMALIZATION_GRID_POSITIONS=create_grid_positions(
    FOURIER_NORMALIZATION_GRID_LEN
)


def build_wave_vector_set(minimum,maximum):
    vectors=[]
    limit=int(np.ceil(maximum))
    for k_x in range(-limit,limit+1):
        for k_y in range(-limit,limit+1):
            if not (k_x>0 or (k_x==0 and k_y>0)):
                continue
            length=np.sqrt(float(k_x*k_x+k_y*k_y))
            if minimum<=length<=maximum:
                vectors.append((k_x,k_y))
    return np.asarray(vectors,dtype=np.int32)


LOW_WAVE_VECTORS=build_wave_vector_set(1.0,4.0)
HIGH_WAVE_VECTORS=build_wave_vector_set(5.0,16.0)


def evaluate_fourier_field(positions,field):
    positions=np.asarray(positions,dtype=np.float64)
    wave_vectors=field["wave_vectors"].astype(np.float64)
    amplitudes=field["amplitudes"].astype(np.float64)
    phases=field["phases"].astype(np.float64)
    theta=2.0*np.pi*np.matmul(positions,wave_vectors.T)+phases
    sin_theta=np.sin(theta)
    k_x=wave_vectors[:,0]
    k_y=wave_vectors[:,1]
    factor=field["gamma"]*2.0*np.pi*amplitudes
    velocity=np.stack(
        (
            np.sum(-factor*k_y*sin_theta,axis=-1),
            np.sum(factor*k_x*sin_theta,axis=-1),
        ),
        axis=-1,
    )
    return velocity.astype(np.float32)


def sample_fourier_field(rng,high_wave_vectors=HIGH_WAVE_VECTORS):
    low_ids=rng.choice(len(LOW_WAVE_VECTORS),size=4,replace=False)
    high_ids=rng.choice(len(high_wave_vectors),size=4,replace=False)
    wave_vectors=np.concatenate(
        (LOW_WAVE_VECTORS[low_ids],high_wave_vectors[high_ids]),axis=0
    )
    lengths=np.linalg.norm(wave_vectors.astype(np.float64),axis=1)
    amplitudes=rng.uniform(0.5,1.0,size=8)/(
        2.0*np.pi*lengths*lengths
    )
    phases=rng.uniform(0.0,2.0*np.pi,size=8)
    field={
        "wave_vectors":wave_vectors,
        "amplitudes":amplitudes,
        "phases":phases,
        "gamma":1.0,
    }
    raw_velocity=evaluate_fourier_field(
        FOURIER_NORMALIZATION_GRID_POSITIONS,field
    )
    raw_rms=np.sqrt(
        np.mean(np.sum(raw_velocity.astype(np.float64)**2,axis=-1))
    )
    field["gamma"]=U_REF/(raw_rms+1.0e-8)
    return field


class StudentState:
    def __init__(self,device,batch_size,grid_len):
        if grid_len not in SUPPORTED_GRID_RESOLUTIONS:
            raise ValueError(f"Unsupported grid resolution {grid_len}")
        self.device=wp.get_device(device)
        self.batch_size=batch_size
        self.grid_len=grid_len
        self.grid_size=1.0/grid_len
        self.grids_per_sample=grid_len*grid_len
        self.particles_per_sample=PARTICLES_PER_CELL*self.grids_per_sample
        self.num_grids=batch_size*self.grids_per_sample
        self.num_particles=batch_size*self.particles_per_sample
        self.mass=RHO0/self.particles_per_sample
        self.total_mass=self.mass*self.particles_per_sample
        self.grid_pos=wp.array(
            GRID_POSITIONS[grid_len],dtype=wp.vec2,device=self.device
        )
        self.particle_pos=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.grid_idx=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_density=wp.empty(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.pic_particle_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.target_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.roundtrip_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.roundtrip_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.roundtrip_error=wp.empty(
            self.num_grids,dtype=wp.vec2,device=self.device
        )
        self.density_error=wp.empty(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_features=wp.empty(
            (self.num_grids,GRID_FEATURE_DIM),dtype=float,device=self.device
        )

    def build_reference(self,positions,grid_velocity,target_velocity):
        expected_particles=(self.num_particles,2)
        expected_grids=(self.num_grids,2)
        if positions.shape!=expected_particles:
            raise ValueError(
                f"Expected positions shape {expected_particles},got {positions.shape}"
            )
        if grid_velocity.shape!=expected_grids:
            raise ValueError(
                f"Expected grid velocity shape {expected_grids},"
                f"got {grid_velocity.shape}"
            )
        if target_velocity.shape!=expected_particles:
            raise ValueError(
                f"Expected target velocity shape {expected_particles},"
                f"got {target_velocity.shape}"
            )
        self.particle_pos.assign(positions)
        self.grid_velocity.assign(grid_velocity)
        self.target_velocity.assign(target_velocity)
        wp.launch(
            compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.grid_idx,
                self.grid_size,
                self.grid_len,
                self.particles_per_sample,
                self.grids_per_sample,
                self.num_particles,
            ],
            device=self.device,
        )
        self.grid_mass.zero_()
        wp.launch(
            scatter_particle_mass,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.grid_idx,
                self.grid_pos,
                self.grid_mass,
                self.mass,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            gather_pic_g2p,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.grid_idx,
                self.grid_pos,
                self.grid_velocity,
                self.pic_particle_velocity,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                MASS_EPS,
                self.num_particles,
            ],
            device=self.device,
        )
        self.roundtrip_momentum.zero_()
        wp.launch(
            scatter_particle_velocity,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.pic_particle_velocity,
                self.grid_idx,
                self.grid_pos,
                self.roundtrip_momentum,
                self.mass,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            build_grid_features,
            dim=self.num_grids,
            inputs=[
                self.grid_velocity,
                self.roundtrip_momentum,
                self.grid_mass,
                self.grid_density,
                self.roundtrip_velocity,
                self.roundtrip_error,
                self.density_error,
                self.grid_features,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                U_REF,
                RHO0,
                MASS_EPS,
                self.num_grids,
            ],
            device=self.device,
        )


class ModelContext:
    def __init__(self,state,grid_latent,neighbour_context):
        self.state=state
        self.device=state.device
        self.grid_latent=grid_latent
        self.neighbour_context=neighbour_context
        self.batch_size=state.batch_size
        self.grid_len=state.grid_len
        self.grid_size=state.grid_size
        self.grids_per_sample=state.grids_per_sample
        self.particles_per_sample=state.particles_per_sample
        self.num_grids=state.num_grids
        self.num_particles=state.num_particles
        self.mass=state.mass
        self.total_mass=state.total_mass
        self.delta_velocity_scale=DELTA_VELOCITY_SCALE*U_REF
        self.affine_scale=AFFINE_SCALE*U_REF/state.grid_size
        self.mass_eps=MASS_EPS

    def concatenate(self,left,right):
        return layers.concatenate_2d(left,right)

    def particle_decoder_input(self):
        particle_context=wp.empty(
            (self.num_particles,2*LATENT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            gather_grid_latents,
            dim=self.num_particles*2*LATENT_DIM,
            inputs=[
                self.state.particle_pos,
                self.state.grid_idx,
                self.state.grid_pos,
                self.grid_latent,
                self.neighbour_context,
                particle_context,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                self.mass_eps,
                self.num_particles,
            ],
            device=self.device,
        )
        return particle_context


def create_model(model_name,device,seed):
    if model_name=="model1":
        import model1
        return model1.Model1(layers.MLP,device,seed)
    if model_name=="model2":
        import model2
        return model2.Model2(layers.MLP,device,seed)
    raise ValueError(f"Unknown model {model_name}")


def learning_rate_at(update):
    if update<=3000:
        return 0.001
    if update<=4500:
        return 0.0003
    return 0.0001


def clip_gradients(parameters,device):
    norm_square=wp.zeros(1,dtype=float,device=device)
    gradients=[]
    for parameter in parameters:
        gradient=parameter.grad.reshape((parameter.size,))
        gradients.append(gradient)
        wp.launch(
            sum_gradient_square,
            dim=gradient.size,
            inputs=[gradient,norm_square],
            device=device,
        )
    gradient_norm=float(np.sqrt(norm_square.numpy()[0]))
    if gradient_norm>GRADIENT_CLIP:
        scale=GRADIENT_CLIP/(gradient_norm+1.0e-12)
        for gradient in gradients:
            wp.launch(
                scale_gradient,
                dim=gradient.size,
                inputs=[gradient,scale],
                device=device,
            )
    return gradients,gradient_norm


def apply_adamw(optimizer,parameters,learning_rate,device):
    gradients,gradient_norm=clip_gradients(parameters,device)
    decay=1.0-learning_rate*WEIGHT_DECAY
    for parameter in parameters:
        flat_parameter=parameter.reshape((parameter.size,))
        wp.launch(
            apply_weight_decay,
            dim=flat_parameter.size,
            inputs=[flat_parameter,decay],
            device=device,
        )
    optimizer.lr=learning_rate
    optimizer.step(gradients)
    return gradient_norm


def clear_parameter_gradients(parameters):
    for parameter in parameters:
        parameter.grad.zero_()


def save_checkpoint(model_name,update,encoder,model,losses):
    parameters=encoder.parameters()+model.parameters()
    data={
        f"parameter_{index}":parameter.numpy()
        for index,parameter in enumerate(parameters)
    }
    data["update"]=np.asarray([update],dtype=np.int64)
    data["losses"]=np.asarray(losses,dtype=np.float32)
    path=os.path.join(CHECKPOINT_DIR,f"{model_name}_{update}.npz")
    np.savez(path,**data)
    return path


def sample_initial_positions(rng,grid_len):
    set_id,points=phase1_sampler(rng,grid_len,SET_COUNT)
    translation=rng.random(2).astype(np.float32)
    positions=np.mod(points+translation,1.0).astype(np.float32)
    return set_id,positions


def prepare_batch(rng,state,high_wave_vectors=HIGH_WAVE_VECTORS):
    positions=[]
    grid_velocities=[]
    target_velocities=[]
    set_ids=[]
    for _ in range(state.batch_size):
        set_id,sample_positions=sample_initial_positions(rng,state.grid_len)
        field=sample_fourier_field(rng,high_wave_vectors)
        grid_velocity=evaluate_fourier_field(
            GRID_POSITIONS[state.grid_len],field
        )
        target_velocity=evaluate_fourier_field(sample_positions,field)
        set_ids.append(set_id)
        positions.append(sample_positions)
        grid_velocities.append(grid_velocity)
        target_velocities.append(target_velocity)
    state.build_reference(
        np.concatenate(positions,axis=0),
        np.concatenate(grid_velocities,axis=0),
        np.concatenate(target_velocities,axis=0),
    )
    return set_ids


def train_batch(state,encoder,model):
    loss=wp.zeros(1,dtype=float,device=state.device,requires_grad=True)
    tape=wp.Tape()
    with tape:
        grid_latent,neighbour_context=encoder(state)
        context=ModelContext(state,grid_latent,neighbour_context)
        output=model.forward(context)
        wp.launch(
            phase2_loss,
            dim=state.num_particles,
            inputs=[
                output["velocity"],
                state.target_velocity,
                loss,
                state.mass,
                state.total_mass,
                U_REF,
                1.0/float(state.batch_size),
                state.num_particles,
            ],
            device=state.device,
        )
    tape.backward(loss)
    return float(loss.numpy()[0])


def reconstruct_grid_velocity(state,particle_velocity):
    grid_momentum=wp.zeros(
        (state.num_grids,2),dtype=float,device=state.device
    )
    grid_velocity=wp.empty(
        (state.num_grids,2),dtype=float,device=state.device
    )
    wp.launch(
        scatter_particle_velocity,
        dim=state.num_particles,
        inputs=[
            state.particle_pos,
            particle_velocity,
            state.grid_idx,
            state.grid_pos,
            grid_momentum,
            state.mass,
            state.grid_size,
            state.grid_len,
            state.grids_per_sample,
            state.num_particles,
        ],
        device=state.device,
    )
    wp.launch(
        normalize_grid_velocity,
        dim=state.num_grids,
        inputs=[
            grid_momentum,
            state.grid_mass,
            grid_velocity,
            MASS_EPS,
            state.num_grids,
        ],
        device=state.device,
    )
    return grid_velocity,grid_momentum


def train(
    model_name=MODEL_NAME,
    device=DEVICE,
    max_updates=MAX_UPDATES,
    batch_size=BATCH_SIZE,
):
    if batch_size<=0:
        raise ValueError("batch_size must be positive")
    data_rng=np.random.default_rng(TRAIN_SEED)
    resolution_rng=np.random.default_rng(RESOLUTION_SEED)
    state_cache={}
    encoder=FeatureEncoder(device,TRAIN_SEED+10)
    model=create_model(model_name,device,TRAIN_SEED+1000)
    parameters=encoder.parameters()+model.parameters()
    optimizer_parameters=[
        parameter.reshape((parameter.size,)) for parameter in parameters
    ]
    optimizer=Adam(
        optimizer_parameters,
        lr=LEARNING_RATE,
        betas=(0.9,0.999),
        eps=1.0e-8,
    )
    losses=[]
    for update in range(1,max_updates+1):
        grid_len=int(resolution_rng.choice(TRAIN_GRID_RESOLUTIONS))
        if grid_len not in state_cache:
            state_cache[grid_len]=StudentState(device,batch_size,grid_len)
        state=state_cache[grid_len]
        clear_parameter_gradients(parameters)
        prepare_batch(data_rng,state)
        update_loss=train_batch(state,encoder,model)
        learning_rate=learning_rate_at(update)
        gradient_norm=apply_adamw(
            optimizer,parameters,learning_rate,state.device
        )
        clear_parameter_gradients(parameters)
        losses.append(update_loss)
        if update%LOG_INTERVAL==0 or update==1 or update==max_updates:
            print(
                f"model={model_name},update={update}/{max_updates},"
                f"grid={grid_len}x{grid_len},"
                f"particles={state.particles_per_sample},"
                f"loss={update_loss:.8e},grad_norm={gradient_norm:.6e},"
                f"lr={learning_rate:.1e}"
            )
        if update%CHECKPOINT_INTERVAL==0 or update==max_updates:
            save_checkpoint(model_name,update,encoder,model,losses)
    return encoder,model,losses


if __name__=="__main__":
    train(model_name="model1")
    train(model_name="model2")
