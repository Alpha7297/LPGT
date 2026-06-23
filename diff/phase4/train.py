import os
import sys


PHASE4_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE4_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase4")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(CHECKPOINT_DIR,exist_ok=True)
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)
if PHASE4_DIR not in sys.path:
    sys.path.insert(0,PHASE4_DIR)


import numpy as np
import warp as wp
from warp.optim import Adam

import kernels
from random_points.generate import GRID_RESOLUTIONS as SUPPORTED_GRID_RESOLUTIONS
from random_points.generate import PARTICLES_PER_CELL
from random_points.generate import SET_COUNT
from random_points.generate import phase1_sampler


DEVICE="cuda:0"
MODEL_NAME="model2"
TRAIN_SEED=0
RESOLUTION_SEED=1
TRAIN_GRID_RESOLUTIONS=(32,40,48,56,64,72)
BATCH_SIZE=4
MAX_UPDATES=50000
LEARNING_RATE=0.001
WEIGHT_DECAY=1.0e-5
GRADIENT_CLIP=1.0
LOG_INTERVAL=10
CHECKPOINT_INTERVAL=100

FOURIER_NORMALIZATION_GRID_LEN=256
RHO0=1.0
U_REF=1.0
MASS_EPS=1.0e-8
PARTICLE_FEATURE_DIM=11
EDGE_FEATURE_DIM=7
GRADIENT_EDGE_FEATURE_DIM=11
LATENT_DIM=16
EDGE_HIDDEN_DIM=32
GRID_FEATURE_DIM=35
DELTA_VELOCITY_SCALE=1.0
GRADIENT_RANK_TOLERANCE=1.0e-6
GRADIENT_CANDIDATE_RADIUS=3

Vec16=wp.types.vector(length=16,dtype=wp.float32)
Vec32=wp.types.vector(length=32,dtype=wp.float32)


@wp.kernel
def init_linear_weight(
    weight:wp.array2d(dtype=float),
    in_dim:int,
    out_dim:int,
    bound:float,
    seed:int,
):
    tid=wp.tid()
    if tid<in_dim*out_dim:
        in_id=tid//out_dim
        out_id=tid%out_dim
        state=wp.rand_init(seed,tid)
        weight[in_id,out_id]=wp.randf(state,-bound,bound)


@wp.kernel
def linear_forward(
    inputs:wp.array2d(dtype=float),
    weight:wp.array2d(dtype=float),
    bias:wp.array(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    in_dim:int,
    out_dim:int,
):
    tid=wp.tid()
    if tid<batch_size*out_dim:
        batch_id=tid//out_dim
        out_id=tid%out_dim
        value=bias[out_id]
        for in_id in range(in_dim):
            value+=inputs[batch_id,in_id]*weight[in_id,out_id]
        outputs[batch_id,out_id]=value


@wp.kernel
def silu_2d_forward(
    inputs:wp.array2d(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    feature_dim:int,
):
    tid=wp.tid()
    if tid<batch_size*feature_dim:
        batch_id=tid//feature_dim
        feature_id=tid%feature_dim
        value=inputs[batch_id,feature_id]
        outputs[batch_id,feature_id]=value/(1.0+wp.exp(-value))


@wp.kernel
def concatenate_2d_forward(
    left:wp.array2d(dtype=float),
    right:wp.array2d(dtype=float),
    outputs:wp.array2d(dtype=float),
    batch_size:int,
    left_dim:int,
    right_dim:int,
):
    tid=wp.tid()
    if tid<batch_size*(left_dim+right_dim):
        batch_id=tid//(left_dim+right_dim)
        feature=tid%(left_dim+right_dim)
        if feature<left_dim:
            outputs[batch_id,feature]=left[batch_id,feature]
        else:
            outputs[batch_id,feature]=right[batch_id,feature-left_dim]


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
        x=wp.clamp(int(wp.floor(particle_pos[particle][0]/grid_size)),0,grid_len-1)
        y=wp.clamp(int(wp.floor(particle_pos[particle][1]/grid_size)),0,grid_len-1)
        batch=particle//particles_per_sample
        grid_idx[particle]=batch*grids_per_sample+y*grid_len+x


@wp.kernel
def scatter_pic_p2g(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    particles_per_sample:int,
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
                weighted_mass=mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    grid_momentum,grid,0,weighted_mass*particle_vel[particle][0]
                )
                wp.atomic_add(
                    grid_momentum,grid,1,weighted_mass*particle_vel[particle][1]
                )


@wp.kernel
def normalize_pic_grid(
    grid_mass:wp.array(dtype=float),
    grid_momentum:wp.array2d(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    grid_size:float,
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        grid_velocity[grid,0]=grid_momentum[grid,0]*inverse_mass
        grid_velocity[grid,1]=grid_momentum[grid,1]*inverse_mass
        grid_density[grid]=grid_mass[grid]/(grid_size*grid_size)


@wp.kernel
def build_particle_features(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    roundtrip_error:wp.array(dtype=wp.vec2),
    density_error:wp.array(dtype=float),
    particle_features:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    velocity_scale:float,
    rho0:float,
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
        gathered_velocity=wp.vec2(0.0,0.0)
        gathered_density=0.0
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
                gathered_velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                gathered_density+=weight*grid_density[grid]
                weight_sum+=weight
        inverse_weight=1.0/wp.max(weight_sum,mass_eps)
        gathered_velocity*=inverse_weight
        gathered_density*=inverse_weight
        error=(particle_vel[particle]-gathered_velocity)/velocity_scale
        relative_density=(gathered_density-rho0)/rho0
        cell_offset=kernels.periodic_diff(
            particle_pos[particle],grid_pos[local_cell],1.0,1.0
        )/grid_size
        roundtrip_error[particle]=error
        density_error[particle]=relative_density
        particle_features[particle,0]=cell_offset[0]
        particle_features[particle,1]=cell_offset[1]
        particle_features[particle,2]=particle_vel[particle][0]/velocity_scale
        particle_features[particle,3]=particle_vel[particle][1]/velocity_scale
        particle_features[particle,4]=error[0]
        particle_features[particle,5]=error[1]
        particle_features[particle,6]=relative_density


@wp.kernel
def reconstruct_particle_velocity_gradient(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    particle_features:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    particles_per_sample:int,
    velocity_scale:float,
    rank_tolerance:float,
    candidate_radius:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        local_particle=particle%particles_per_sample
        particle_base=particle-local_particle
        subgrid_len=2*grid_len
        subgrid_x=local_particle%subgrid_len
        subgrid_y=local_particle//subgrid_len
        # Weighted least-squares fit in normalized local coordinates.
        moment_xx=float(0.0)
        moment_xy=float(0.0)
        moment_yy=float(0.0)
        velocity_x_x=float(0.0)
        velocity_x_y=float(0.0)
        velocity_y_x=float(0.0)
        velocity_y_y=float(0.0)
        for offset_x in range(-candidate_radius,candidate_radius+1):
            for offset_y in range(-candidate_radius,candidate_radius+1):
                neighbor_x=(subgrid_x+offset_x+subgrid_len)%subgrid_len
                neighbor_y=(subgrid_y+offset_y+subgrid_len)%subgrid_len
                neighbor=particle_base+neighbor_y*subgrid_len+neighbor_x
                displacement=kernels.periodic_diff(
                    particle_pos[neighbor],particle_pos[particle],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                if weight>0.0:
                    velocity_difference=(
                        particle_vel[neighbor]-particle_vel[particle]
                    )/velocity_scale
                    moment_xx+=weight*displacement[0]*displacement[0]
                    moment_xy+=weight*displacement[0]*displacement[1]
                    moment_yy+=weight*displacement[1]*displacement[1]
                    velocity_x_x+=weight*velocity_difference[0]*displacement[0]
                    velocity_x_y+=weight*velocity_difference[0]*displacement[1]
                    velocity_y_x+=weight*velocity_difference[1]*displacement[0]
                    velocity_y_y+=weight*velocity_difference[1]*displacement[1]
        determinant=moment_xx*moment_yy-moment_xy*moment_xy
        scale=wp.max(moment_xx*moment_yy,1.0)
        gradient_x_x=float(0.0)
        gradient_x_y=float(0.0)
        gradient_y_x=float(0.0)
        gradient_y_y=float(0.0)
        if determinant>rank_tolerance*scale:
            inverse_determinant=1.0/determinant
            gradient_x_x=(
                velocity_x_x*moment_yy-velocity_x_y*moment_xy
            )*inverse_determinant
            gradient_x_y=(
                velocity_x_y*moment_xx-velocity_x_x*moment_xy
            )*inverse_determinant
            gradient_y_x=(
                velocity_y_x*moment_yy-velocity_y_y*moment_xy
            )*inverse_determinant
            gradient_y_y=(
                velocity_y_y*moment_xx-velocity_y_x*moment_xy
            )*inverse_determinant
        particle_features[particle,7]=gradient_x_x
        particle_features[particle,8]=gradient_x_y
        particle_features[particle,9]=gradient_y_x
        particle_features[particle,10]=gradient_y_y


@wp.kernel
def edge_encode_gather(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    roundtrip_error:wp.array(dtype=wp.vec2),
    density_error:wp.array(dtype=float),
    particle_features:wp.array2d(dtype=float),
    hidden_weight:wp.array2d(dtype=float),
    hidden_bias:wp.array(dtype=float),
    output_weight:wp.array2d(dtype=float),
    output_bias:wp.array(dtype=float),
    edge_context:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    particles_per_sample:int,
    velocity_scale:float,
    mass_eps:float,
    candidate_radius:int,
    edge_feature_dim:int,
    hidden_dim:int,
    output_dim:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        local_particle=particle%particles_per_sample
        particle_base=particle-local_particle
        subgrid_len=2*grid_len
        subgrid_x=local_particle%subgrid_len
        subgrid_y=local_particle//subgrid_len
        gathered=Vec16(0.0)
        weight_sum=float(0.0)
        for offset_x in range(-candidate_radius,candidate_radius+1):
            for offset_y in range(-candidate_radius,candidate_radius+1):
                neighbor_x=(subgrid_x+offset_x+subgrid_len)%subgrid_len
                neighbor_y=(subgrid_y+offset_y+subgrid_len)%subgrid_len
                neighbor=particle_base+neighbor_y*subgrid_len+neighbor_x
                displacement=kernels.periodic_diff(
                    particle_pos[particle],particle_pos[neighbor],1.0,1.0
                )/grid_size
                weight=(
                    kernels.interpolation_kernel(displacement[0])
                    *kernels.interpolation_kernel(displacement[1])
                )
                if weight>0.0:
                    velocity_difference=(
                        particle_vel[particle]-particle_vel[neighbor]
                    )/velocity_scale
                    error_difference=(
                        roundtrip_error[particle]-roundtrip_error[neighbor]
                    )
                    density_difference=(
                        density_error[particle]-density_error[neighbor]
                    )
                    gradient_x_x=(
                        particle_features[particle,7]
                        -particle_features[neighbor,7]
                    )
                    gradient_x_y=(
                        particle_features[particle,8]
                        -particle_features[neighbor,8]
                    )
                    gradient_y_x=(
                        particle_features[particle,9]
                        -particle_features[neighbor,9]
                    )
                    gradient_y_y=(
                        particle_features[particle,10]
                        -particle_features[neighbor,10]
                    )
                    hidden=Vec32(0.0)
                    for hidden_id in range(hidden_dim):
                        value=hidden_bias[hidden_id]
                        value+=displacement[0]*hidden_weight[0,hidden_id]
                        value+=displacement[1]*hidden_weight[1,hidden_id]
                        value+=velocity_difference[0]*hidden_weight[2,hidden_id]
                        value+=velocity_difference[1]*hidden_weight[3,hidden_id]
                        value+=error_difference[0]*hidden_weight[4,hidden_id]
                        value+=error_difference[1]*hidden_weight[5,hidden_id]
                        value+=density_difference*hidden_weight[6,hidden_id]
                        if edge_feature_dim>7:
                            value+=gradient_x_x*hidden_weight[7,hidden_id]
                            value+=gradient_x_y*hidden_weight[8,hidden_id]
                            value+=gradient_y_x*hidden_weight[9,hidden_id]
                            value+=gradient_y_y*hidden_weight[10,hidden_id]
                        hidden[hidden_id]=value/(1.0+wp.exp(-value))
                    for output_id in range(output_dim):
                        value=output_bias[output_id]
                        for hidden_id in range(hidden_dim):
                            value+=hidden[hidden_id]*output_weight[hidden_id,output_id]
                        gathered[output_id]+=weight*value
                    weight_sum+=weight
        inverse_weight=1.0/wp.max(weight_sum,mass_eps)
        for output_id in range(output_dim):
            edge_context[particle,output_id]=gathered[output_id]*inverse_weight


@wp.kernel
def scatter_model1_features(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    density_error:wp.array(dtype=float),
    particle_latent:wp.array2d(dtype=float),
    edge_context:wp.array2d(dtype=float),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_feature_sum:wp.array2d(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    velocity_scale:float,
    num_particles:int,
):
    tid=wp.tid()
    if tid<num_particles*35:
        particle=tid//35
        feature=tid%35
        if feature<16:
            value=particle_latent[particle,feature]
        elif feature<32:
            value=edge_context[particle,feature-16]
        elif feature==32:
            value=particle_vel[particle][0]/velocity_scale
        elif feature==33:
            value=particle_vel[particle][1]/velocity_scale
        else:
            value=density_error[particle]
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
                grid=grid_base+local_grid
                wp.atomic_add(
                    grid_feature_sum,grid,feature,mass*weight*value
                )


@wp.kernel
def normalize_model1_features(
    grid_feature_sum:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    mass_eps:float,
    num_grids:int,
):
    tid=wp.tid()
    if tid<num_grids*35:
        grid=tid//35
        feature=tid%35
        grid_features[grid,feature]=(
            grid_feature_sum[grid,feature]/wp.max(grid_mass[grid],mass_eps)
        )


@wp.kernel
def phase1_loss(
    grid_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    loss:wp.array(dtype=float),
    total_mass:float,
    velocity_scale:float,
    batch_scale:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        delta_x=(grid_velocity[grid,0]-target_velocity[grid,0])/velocity_scale
        delta_y=(grid_velocity[grid,1]-target_velocity[grid,1])/velocity_scale
        wp.atomic_add(
            loss,0,
            batch_scale*grid_mass[grid]
            *(delta_x*delta_x+delta_y*delta_y)/total_mass,
        )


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


def silu_2d(inputs):
    outputs=wp.empty(
        inputs.shape,dtype=float,device=inputs.device,requires_grad=True
    )
    wp.launch(
        silu_2d_forward,
        dim=inputs.shape[0]*inputs.shape[1],
        inputs=[inputs,outputs,inputs.shape[0],inputs.shape[1]],
        device=inputs.device,
    )
    return outputs


def concatenate_2d(left,right):
    outputs=wp.empty(
        (left.shape[0],left.shape[1]+right.shape[1]),
        dtype=float,
        device=left.device,
        requires_grad=True,
    )
    wp.launch(
        concatenate_2d_forward,
        dim=outputs.size,
        inputs=[
            left,right,outputs,left.shape[0],left.shape[1],right.shape[1]
        ],
        device=left.device,
    )
    return outputs


class Linear:
    def __init__(self,in_dim,out_dim,device,seed,zero=False):
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.device=wp.get_device(device)
        if zero:
            self.weight=wp.zeros(
                (in_dim,out_dim),dtype=float,device=self.device,requires_grad=True
            )
        else:
            self.weight=wp.empty(
                (in_dim,out_dim),dtype=float,device=self.device,requires_grad=True
            )
            bound=np.sqrt(6.0/float(in_dim+out_dim))
            wp.launch(
                init_linear_weight,
                dim=in_dim*out_dim,
                inputs=[self.weight,in_dim,out_dim,bound,seed],
                device=self.device,
            )
        self.bias=wp.zeros(
            out_dim,dtype=float,device=self.device,requires_grad=True
        )

    def __call__(self,inputs):
        outputs=wp.empty(
            (inputs.shape[0],self.out_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            linear_forward,
            dim=outputs.size,
            inputs=[
                inputs,self.weight,self.bias,outputs,
                inputs.shape[0],self.in_dim,self.out_dim,
            ],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return [self.weight,self.bias]


class MLP:
    def __init__(self,dimensions,device,seed,zero_last=False):
        self.layers=[]
        for layer_id in range(len(dimensions)-1):
            self.layers.append(
                Linear(
                    dimensions[layer_id],
                    dimensions[layer_id+1],
                    device,
                    seed+layer_id,
                    zero=zero_last and layer_id==len(dimensions)-2,
                )
            )

    def __call__(self,inputs):
        outputs=inputs
        for layer_id,layer in enumerate(self.layers):
            outputs=layer(outputs)
            if layer_id<len(self.layers)-1:
                outputs=silu_2d(outputs)
        return outputs

    def parameters(self):
        parameters=[]
        for layer in self.layers:
            parameters.extend(layer.parameters())
        return parameters


class FeatureEncoder:
    def __init__(self,device,seed,edge_feature_dim=EDGE_FEATURE_DIM):
        self.device=wp.get_device(device)
        self.edge_feature_dim=edge_feature_dim
        self.particle_encoder=MLP(
            [PARTICLE_FEATURE_DIM,32,LATENT_DIM],self.device,seed
        )
        self.edge_hidden=Linear(
            edge_feature_dim,EDGE_HIDDEN_DIM,self.device,seed+100
        )
        self.edge_output=Linear(
            EDGE_HIDDEN_DIM,LATENT_DIM,self.device,seed+101
        )

    def __call__(self,state):
        particle_latent=self.particle_encoder(state.particle_features)
        edge_context=wp.empty(
            (state.num_particles,LATENT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            edge_encode_gather,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,
                state.particle_vel,
                state.roundtrip_error,
                state.density_error,
                state.particle_features,
                self.edge_hidden.weight,
                self.edge_hidden.bias,
                self.edge_output.weight,
                self.edge_output.bias,
                edge_context,
                state.grid_size,
                state.grid_len,
                state.particles_per_sample,
                U_REF,
                MASS_EPS,
                3,
                self.edge_feature_dim,
                EDGE_HIDDEN_DIM,
                LATENT_DIM,
                state.num_particles,
            ],
            device=self.device,
        )
        return particle_latent,edge_context

    def parameters(self):
        return (
            self.particle_encoder.parameters()
            +self.edge_hidden.parameters()
            +self.edge_output.parameters()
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
    amplitudes=rng.uniform(0.5,1.0,size=8)/(2.0*np.pi*lengths*lengths)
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
        self.particle_vel=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.grid_idx=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pic_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.pic_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_density=wp.empty(
            self.num_grids,dtype=float,device=self.device
        )
        self.target_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.roundtrip_error=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.density_error=wp.empty(
            self.num_particles,dtype=float,device=self.device
        )
        self.particle_features=wp.empty(
            (self.num_particles,PARTICLE_FEATURE_DIM),
            dtype=float,
            device=self.device,
        )

    def build_reference(self,positions,particle_velocity,target_velocity):
        expected_particles=(self.num_particles,2)
        expected_grids=(self.num_grids,2)
        if positions.shape!=expected_particles:
            raise ValueError(
                f"Expected positions shape {expected_particles},got {positions.shape}"
            )
        if particle_velocity.shape!=expected_particles:
            raise ValueError(
                f"Expected particle velocity shape {expected_particles},"
                f"got {particle_velocity.shape}"
            )
        if target_velocity.shape!=expected_grids:
            raise ValueError(
                f"Expected target velocity shape {expected_grids},"
                f"got {target_velocity.shape}"
            )
        self.particle_pos.assign(positions)
        self.particle_vel.assign(particle_velocity)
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
        self.pic_momentum.zero_()
        wp.launch(
            scatter_pic_p2g,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.particle_vel,
                self.grid_idx,
                self.grid_pos,
                self.grid_mass,
                self.pic_momentum,
                self.mass,
                self.grid_size,
                self.grid_len,
                self.particles_per_sample,
                self.grids_per_sample,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_pic_grid,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,
                self.pic_momentum,
                self.pic_velocity,
                self.grid_density,
                self.grid_size,
                MASS_EPS,
                self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            build_particle_features,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.particle_vel,
                self.grid_idx,
                self.grid_pos,
                self.pic_velocity,
                self.grid_density,
                self.roundtrip_error,
                self.density_error,
                self.particle_features,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                U_REF,
                RHO0,
                MASS_EPS,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            reconstruct_particle_velocity_gradient,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.particle_vel,
                self.particle_features,
                self.grid_size,
                self.grid_len,
                self.particles_per_sample,
                U_REF,
                GRADIENT_RANK_TOLERANCE,
                GRADIENT_CANDIDATE_RADIUS,
                self.num_particles,
            ],
            device=self.device,
        )


class ModelContext:
    def __init__(self,state,particle_latent,edge_context):
        self.state=state
        self.device=state.device
        self.particle_latent=particle_latent
        self.edge_context=edge_context
        self.batch_size=state.batch_size
        self.grid_len=state.grid_len
        self.grid_size=state.grid_size
        self.grids_per_sample=state.grids_per_sample
        self.particles_per_sample=state.particles_per_sample
        self.num_grids=state.num_grids
        self.num_particles=state.num_particles
        self.mass=state.mass
        self.total_mass=state.total_mass
        self.velocity_scale=U_REF
        self.delta_velocity_scale=DELTA_VELOCITY_SCALE*U_REF
        self.mass_eps=MASS_EPS

    def concatenate(self,left,right):
        return concatenate_2d(left,right)

    def model1_grid_features(self):
        grid_feature_sum=wp.zeros(
            (self.num_grids,GRID_FEATURE_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_features=wp.empty(
            (self.num_grids,GRID_FEATURE_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            scatter_model1_features,
            dim=self.num_particles*GRID_FEATURE_DIM,
            inputs=[
                self.state.particle_pos,
                self.state.particle_vel,
                self.state.density_error,
                self.particle_latent,
                self.edge_context,
                self.state.grid_idx,
                self.state.grid_pos,
                grid_feature_sum,
                self.mass,
                self.grid_size,
                self.grid_len,
                self.grids_per_sample,
                self.velocity_scale,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_model1_features,
            dim=self.num_grids*GRID_FEATURE_DIM,
            inputs=[
                grid_feature_sum,
                self.state.grid_mass,
                grid_features,
                self.mass_eps,
                self.num_grids,
            ],
            device=self.device,
        )
        return grid_features


def create_model(model_name,device,seed):
    if model_name=="model1":
        import model1
        return model1.Model1(MLP,device,seed)
    if model_name=="model2":
        import model2
        return model2.Model2(MLP,device,seed)
    raise ValueError(f"Unknown model {model_name}")


def edge_feature_dim_for_model(model_name):
    if model_name=="model2":
        return GRADIENT_EDGE_FEATURE_DIM
    return EDGE_FEATURE_DIM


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
    particle_velocities=[]
    target_velocities=[]
    set_ids=[]
    for _ in range(state.batch_size):
        set_id,sample_positions=sample_initial_positions(rng,state.grid_len)
        field=sample_fourier_field(rng,high_wave_vectors)
        particle_velocity=evaluate_fourier_field(sample_positions,field)
        target_velocity=evaluate_fourier_field(
            GRID_POSITIONS[state.grid_len],field
        )
        set_ids.append(set_id)
        positions.append(sample_positions)
        particle_velocities.append(particle_velocity)
        target_velocities.append(target_velocity)
    state.build_reference(
        np.concatenate(positions,axis=0),
        np.concatenate(particle_velocities,axis=0),
        np.concatenate(target_velocities,axis=0),
    )
    return set_ids


def train_batch(state,encoder,model):
    loss=wp.zeros(1,dtype=float,device=state.device,requires_grad=True)
    tape=wp.Tape()
    with tape:
        particle_latent,edge_context=encoder(state)
        context=ModelContext(state,particle_latent,edge_context)
        output=model.forward(context)
        wp.launch(
            phase1_loss,
            dim=state.num_grids,
            inputs=[
                output["velocity"],
                state.target_velocity,
                state.grid_mass,
                loss,
                state.total_mass,
                U_REF,
                1.0/float(state.batch_size),
                state.num_grids,
            ],
            device=state.device,
        )
    tape.backward(loss)
    return float(loss.numpy()[0])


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
    encoder=FeatureEncoder(
        device,TRAIN_SEED+10,edge_feature_dim_for_model(model_name)
    )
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
                f"grid={grid_len}x{grid_len},particles={state.particles_per_sample},"
                f"loss={update_loss:.8e},grad_norm={gradient_norm:.6e},"
                f"lr={learning_rate:.1e}"
            )
        if update%CHECKPOINT_INTERVAL==0 or update==max_updates:
            save_checkpoint(model_name,update,encoder,model,losses)
    return encoder,model,losses


if __name__=="__main__":
    train(model_name=MODEL_NAME)
