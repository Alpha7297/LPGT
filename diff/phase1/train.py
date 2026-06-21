import os
import sys


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase1")
POISSON_DATA_DIR=os.path.join(OUTPUT_DIR,"poisson")
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(POISSON_DATA_DIR,exist_ok=True)
os.makedirs(CHECKPOINT_DIR,exist_ok=True)
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np
import warp as wp
from warp.optim import Adam

import kernels
from random_points.generate import phase1_sampler


DEVICE="cuda:0"
MODEL_NAME="model1"
TRAIN_SEED=0
BATCH_SIZE=4
MAX_UPDATES=10000
LEARNING_RATE=0.001
WEIGHT_DECAY=1.0e-5
GRADIENT_CLIP=1.0
LOG_INTERVAL=10
CHECKPOINT_INTERVAL=100

TEACHER_GRID_LEN=256
TEACHER_GRID_HEI=256
TEACHER_NUM_GRIDS=TEACHER_GRID_LEN*TEACHER_GRID_HEI
STUDENT_GRID_LEN=64
STUDENT_GRID_HEI=64
STUDENT_GRID_SIZE=1.0/STUDENT_GRID_LEN
STUDENT_NUM_GRIDS=STUDENT_GRID_LEN*STUDENT_GRID_HEI
NUM_PARTICLES=4*TEACHER_NUM_GRIDS
BLUE_NOISE_SET_COUNT=16
BLUE_NOISE_MIN_DISTANCE=0.7/512.0
RHO0=1.0
MASS=RHO0/NUM_PARTICLES
TOTAL_MASS=MASS*NUM_PARTICLES
U_REF=1.0
MASS_EPS=1.0e-8
FEATURE_DIM=9
LATENT_DIM=16
GRID_FEATURE_DIM=20
REGULARIZER_WEIGHT=1.0e-4

POISSON_DISK_SAMPLER=phase1_sampler


@wp.kernel
def compute_grid_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    particles_per_sample:int,
    grids_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        x=wp.clamp(int(wp.floor(particle_pos[particle][0]/grid_size)),0,grid_len-1)
        y=wp.clamp(int(wp.floor(particle_pos[particle][1]/grid_size)),0,grid_hei-1)
        batch=particle//particles_per_sample
        grid_idx[particle]=batch*grids_per_sample+y*grid_len+x


@wp.kernel
def scatter_student_reference(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    teacher_affine:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
    pic_momentum:wp.array2d(dtype=float),
    target_momentum:wp.array2d(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    grids_per_sample:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            local_cell=cell%grids_per_sample
            grid_base=cell-local_cell
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=local_cell%grid_len
            cell_y=local_cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    local_grid=kernels.grid_id(
                        cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei
                    )
                    grid=grid_base+local_grid
                    displacement=kernels.periodic_diff(
                        grid_pos[local_grid],particle_pos[particle],domain_x,domain_y
                    )
                    normalized=displacement/grid_size
                    weight=(
                        kernels.interpolation_kernel(normalized[0])
                        *kernels.interpolation_kernel(normalized[1])
                    )
                    weighted_mass=weight*mass
                    pic_velocity=particle_vel[particle]
                    target_velocity=pic_velocity+teacher_affine[particle]*displacement
                    wp.atomic_add(grid_mass,grid,weighted_mass)
                    wp.atomic_add(
                        pic_momentum,grid,0,weighted_mass*pic_velocity[0]
                    )
                    wp.atomic_add(
                        pic_momentum,grid,1,weighted_mass*pic_velocity[1]
                    )
                    wp.atomic_add(
                        target_momentum,grid,0,weighted_mass*target_velocity[0]
                    )
                    wp.atomic_add(
                        target_momentum,grid,1,weighted_mass*target_velocity[1]
                    )


@wp.kernel
def normalize_student_reference(
    grid_mass:wp.array(dtype=float),
    pic_momentum:wp.array2d(dtype=float),
    target_momentum:wp.array2d(dtype=float),
    pic_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    grid_rho:wp.array(dtype=float),
    grid_size:float,
    mass_eps:float,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        inverse_mass=1.0/(grid_mass[grid]+mass_eps)
        pic_velocity[grid,0]=pic_momentum[grid,0]*inverse_mass
        pic_velocity[grid,1]=pic_momentum[grid,1]*inverse_mass
        target_velocity[grid,0]=target_momentum[grid,0]*inverse_mass
        target_velocity[grid,1]=target_momentum[grid,1]*inverse_mass
        grid_rho[grid]=grid_mass[grid]/(grid_size*grid_size)


@wp.kernel
def compute_centered_velocity_gradient(
    grid_velocity:wp.array2d(dtype=float),
    grid_gradient:wp.array(dtype=wp.mat22),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        local_grid=grid%grids_per_sample
        grid_base=grid-local_grid
        x=local_grid%grid_len
        y=local_grid//grid_len
        left=grid_base+kernels.grid_id(x-1,y,grid_len,grid_hei)
        right=grid_base+kernels.grid_id(x+1,y,grid_len,grid_hei)
        down=grid_base+kernels.grid_id(x,y-1,grid_len,grid_hei)
        up=grid_base+kernels.grid_id(x,y+1,grid_len,grid_hei)
        scale=0.5/grid_size
        grid_gradient[grid]=wp.mat22(
            (grid_velocity[right,0]-grid_velocity[left,0])*scale,
            (grid_velocity[up,0]-grid_velocity[down,0])*scale,
            (grid_velocity[right,1]-grid_velocity[left,1])*scale,
            (grid_velocity[up,1]-grid_velocity[down,1])*scale,
        )


@wp.kernel
def build_particle_features(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_rho:wp.array(dtype=float),
    grid_velocity:wp.array2d(dtype=float),
    grid_gradient:wp.array(dtype=wp.mat22),
    particle_features:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    grids_per_sample:int,
    num_grids:int,
    rho0:float,
    velocity_scale:float,
    mass_eps:float,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            local_cell=cell%grids_per_sample
            grid_base=cell-local_cell
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=local_cell%grid_len
            cell_y=local_cell//grid_len
            average_velocity=wp.vec2(0.0,0.0)
            average_gradient=wp.mat22(0.0,0.0,0.0,0.0)
            average_rho=0.0
            weight_sum=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    local_grid=kernels.grid_id(
                        cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei
                    )
                    grid=grid_base+local_grid
                    displacement=kernels.periodic_diff(
                        grid_pos[local_grid],particle_pos[particle],domain_x,domain_y
                    )/grid_size
                    weight=(
                        kernels.interpolation_kernel(displacement[0])
                        *kernels.interpolation_kernel(displacement[1])
                    )
                    average_velocity+=weight*wp.vec2(
                        grid_velocity[grid,0],grid_velocity[grid,1]
                    )
                    average_gradient+=weight*grid_gradient[grid]
                    average_rho+=weight*grid_rho[grid]
                    weight_sum+=weight
            inverse_weight=1.0/wp.max(weight_sum,mass_eps)
            average_velocity*=inverse_weight
            average_gradient*=inverse_weight
            average_rho*=inverse_weight
            cell_offset=kernels.periodic_diff(
                particle_pos[particle],grid_pos[local_cell],domain_x,domain_y
            )/grid_size
            residual=(particle_vel[particle]-average_velocity)/velocity_scale
            gradient_scale=grid_size/velocity_scale
            particle_features[particle,0]=cell_offset[0]
            particle_features[particle,1]=cell_offset[1]
            particle_features[particle,2]=residual[0]
            particle_features[particle,3]=residual[1]
            particle_features[particle,4]=gradient_scale*average_gradient[0,0]
            particle_features[particle,5]=gradient_scale*average_gradient[0,1]
            particle_features[particle,6]=gradient_scale*average_gradient[1,0]
            particle_features[particle,7]=gradient_scale*average_gradient[1,1]
            particle_features[particle,8]=(average_rho-rho0)/rho0


@wp.kernel
def scatter_particle_latent_batch(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_latent_sum:wp.array2d(dtype=float),
    grid_latent_weight:wp.array(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    grids_per_sample:int,
    num_grids:int,
    latent_dim:int,
):
    tid=wp.tid()
    if tid<num_particles*latent_dim:
        particle=tid//latent_dim
        feature=tid%latent_dim
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            local_cell=cell%grids_per_sample
            grid_base=cell-local_cell
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=local_cell%grid_len
            cell_y=local_cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    local_grid=kernels.grid_id(
                        cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei
                    )
                    grid=grid_base+local_grid
                    distance=kernels.periodic_diff(
                        grid_pos[local_grid],particle_pos[particle],domain_x,domain_y
                    )/grid_size
                    weight=(
                        kernels.interpolation_kernel(distance[0])
                        *kernels.interpolation_kernel(distance[1])
                        *mass
                    )
                    wp.atomic_add(
                        grid_latent_sum,grid,feature,
                        weight*particle_latent[particle,feature],
                    )
                    if feature==0:
                        wp.atomic_add(grid_latent_weight,grid,weight)


@wp.kernel
def gather_grid_context_batch(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_context:wp.array2d(dtype=float),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    particle_context:wp.array2d(dtype=float),
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    grids_per_sample:int,
    num_grids:int,
    context_dim:int,
):
    tid=wp.tid()
    if tid<num_particles*context_dim:
        particle=tid//context_dim
        feature=tid%context_dim
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            local_cell=cell%grids_per_sample
            grid_base=cell-local_cell
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=local_cell%grid_len
            cell_y=local_cell//grid_len
            value=0.0
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    local_grid=kernels.grid_id(
                        cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei
                    )
                    grid=grid_base+local_grid
                    distance=kernels.periodic_diff(
                        grid_pos[local_grid],particle_pos[particle],domain_x,domain_y
                    )/grid_size
                    weight=(
                        kernels.interpolation_kernel(distance[0])
                        *kernels.interpolation_kernel(distance[1])
                    )
                    value+=weight*grid_context[grid,feature]
            particle_context[particle,feature]=value


@wp.kernel
def assemble_grid_features(
    grid_latent:wp.array2d(dtype=float),
    pic_velocity:wp.array2d(dtype=float),
    grid_rho:wp.array(dtype=float),
    grid_mass:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    rho0:float,
    grid_size:float,
    velocity_scale:float,
    num_grids:int,
    latent_dim:int,
):
    grid=wp.tid()
    if grid<num_grids:
        for feature in range(latent_dim):
            grid_features[grid,feature]=grid_latent[grid,feature]
        grid_features[grid,16]=pic_velocity[grid,0]/velocity_scale
        grid_features[grid,17]=pic_velocity[grid,1]/velocity_scale
        grid_features[grid,18]=(grid_rho[grid]-rho0)/rho0
        grid_features[grid,19]=grid_mass[grid]/(rho0*grid_size*grid_size)


@wp.kernel
def scale_affine_output(
    raw_affine:wp.array2d(dtype=float),
    particle_affine:wp.array(dtype=wp.mat22),
    affine_scale:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        particle_affine[particle]=affine_scale*wp.mat22(
            wp.tanh(raw_affine[particle,0]),
            wp.tanh(raw_affine[particle,1]),
            wp.tanh(raw_affine[particle,2]),
            wp.tanh(raw_affine[particle,3]),
        )


@wp.kernel
def scatter_affine_p2g(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_vel:wp.array(dtype=wp.vec2),
    particle_affine:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_momentum:wp.array2d(dtype=float),
    mass:float,
    grid_size:float,
    grid_len:int,
    grid_hei:int,
    num_particles:int,
    grids_per_sample:int,
    num_grids:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        if cell>=0 and cell<num_grids:
            local_cell=cell%grids_per_sample
            grid_base=cell-local_cell
            domain_x=grid_size*float(grid_len)
            domain_y=grid_size*float(grid_hei)
            cell_x=local_cell%grid_len
            cell_y=local_cell//grid_len
            for offset_x in range(-2,3):
                for offset_y in range(-2,3):
                    local_grid=kernels.grid_id(
                        cell_x+offset_x,cell_y+offset_y,grid_len,grid_hei
                    )
                    grid=grid_base+local_grid
                    displacement=kernels.periodic_diff(
                        grid_pos[local_grid],particle_pos[particle],domain_x,domain_y
                    )
                    normalized=displacement/grid_size
                    weight=(
                        kernels.interpolation_kernel(normalized[0])
                        *kernels.interpolation_kernel(normalized[1])
                    )
                    velocity=particle_vel[particle]+particle_affine[particle]*displacement
                    weighted_mass=weight*mass
                    wp.atomic_add(grid_momentum,grid,0,weighted_mass*velocity[0])
                    wp.atomic_add(grid_momentum,grid,1,weighted_mass*velocity[1])


@wp.kernel
def normalize_grid_momentum(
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
def affine_regularizer(
    particle_affine:wp.array(dtype=wp.mat22),
    regularizer:wp.array(dtype=float),
    grid_size:float,
    velocity_scale:float,
    particles_per_sample:int,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        affine=particle_affine[particle]*(grid_size/velocity_scale)
        value=(
            affine[0,0]*affine[0,0]
            +affine[0,1]*affine[0,1]
            +affine[1,0]*affine[1,0]
            +affine[1,1]*affine[1,1]
        )
        batch=particle//particles_per_sample
        wp.atomic_add(regularizer,batch,value/float(particles_per_sample))


@wp.kernel
def phase1_loss(
    grid_velocity:wp.array2d(dtype=float),
    target_velocity:wp.array2d(dtype=float),
    grid_mass:wp.array(dtype=float),
    regularizer:wp.array(dtype=float),
    loss:wp.array(dtype=float),
    total_mass:float,
    velocity_scale:float,
    regularizer_weight:float,
    batch_scale:float,
    mass_eps:float,
    grids_per_sample:int,
    num_grids:int,
):
    grid=wp.tid()
    if grid<num_grids:
        delta_x=(grid_velocity[grid,0]-target_velocity[grid,0])/velocity_scale
        delta_y=(grid_velocity[grid,1]-target_velocity[grid,1])/velocity_scale
        value=(
            grid_mass[grid]*(delta_x*delta_x+delta_y*delta_y)
            /(total_mass+mass_eps)
        )
        wp.atomic_add(loss,0,batch_scale*value)
        local_grid=grid%grids_per_sample
        if local_grid==0:
            batch=grid//grids_per_sample
            wp.atomic_add(
                loss,0,batch_scale*regularizer_weight*regularizer[batch]
            )


@wp.kernel
def sum_gradient_square(
    gradient:wp.array(dtype=float),
    norm_square:wp.array(dtype=float),
):
    index=wp.tid()
    wp.atomic_add(norm_square,0,gradient[index]*gradient[index])


@wp.kernel
def scale_gradient(
    gradient:wp.array(dtype=float),
    scale:float,
):
    index=wp.tid()
    gradient[index]*=scale


@wp.kernel
def apply_weight_decay(
    parameter:wp.array(dtype=float),
    decay:float,
):
    index=wp.tid()
    parameter[index]*=decay


def silu_2d(inputs):
    batch_size=inputs.shape[0]
    feature_dim=inputs.shape[1]
    outputs=wp.empty(inputs.shape,dtype=float,device=inputs.device,requires_grad=True)
    wp.launch(
        kernels.silu_2d_forward,
        dim=batch_size*feature_dim,
        inputs=[inputs,outputs,batch_size,feature_dim],
        device=inputs.device,
    )
    return outputs


def silu_4d(inputs):
    batch_size,height,width,channels=inputs.shape
    outputs=wp.empty(inputs.shape,dtype=float,device=inputs.device,requires_grad=True)
    wp.launch(
        kernels.silu_4d_forward,
        dim=batch_size*height*width*channels,
        inputs=[inputs,outputs,batch_size,height,width,channels],
        device=inputs.device,
    )
    return outputs


def concatenate_2d(left,right):
    batch_size=left.shape[0]
    left_dim=left.shape[1]
    right_dim=right.shape[1]
    outputs=wp.empty(
        (batch_size,left_dim+right_dim),
        dtype=float,
        device=left.device,
        requires_grad=True,
    )
    wp.launch(
        kernels.concatenate_2d_forward,
        dim=batch_size*(left_dim+right_dim),
        inputs=[left,right,outputs,batch_size,left_dim,right_dim],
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
                kernels.init_linear_weight,
                dim=in_dim*out_dim,
                inputs=[self.weight,in_dim,out_dim,bound,seed],
                device=self.device,
            )
        self.bias=wp.zeros(out_dim,dtype=float,device=self.device,requires_grad=True)

    def __call__(self,inputs):
        outputs=wp.empty(
            (inputs.shape[0],self.out_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            kernels.linear_forward,
            dim=inputs.shape[0]*self.out_dim,
            inputs=[
                inputs,
                self.weight,
                self.bias,
                outputs,
                inputs.shape[0],
                self.in_dim,
                self.out_dim,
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


class CircularConv2D:
    def __init__(self,in_channels,out_channels,device,seed,kernel_size=3):
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.kernel_size=kernel_size
        self.device=wp.get_device(device)
        self.weight=wp.empty(
            (out_channels,kernel_size,kernel_size,in_channels),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        self.bias=wp.zeros(
            out_channels,dtype=float,device=self.device,requires_grad=True
        )
        fan_in=in_channels*kernel_size*kernel_size
        fan_out=out_channels*kernel_size*kernel_size
        bound=np.sqrt(6.0/float(fan_in+fan_out))
        wp.launch(
            kernels.init_conv2d_weight,
            dim=self.weight.size,
            inputs=[
                self.weight,
                in_channels,
                out_channels,
                kernel_size,
                bound,
                seed,
            ],
            device=self.device,
        )

    def __call__(self,inputs):
        batch_size,height,width,_=inputs.shape
        outputs=wp.empty(
            (batch_size,height,width,self.out_channels),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            kernels.circular_conv2d_forward,
            dim=outputs.size,
            inputs=[
                inputs,
                self.weight,
                self.bias,
                outputs,
                batch_size,
                height,
                width,
                self.in_channels,
                self.out_channels,
                self.kernel_size,
            ],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return [self.weight,self.bias]


class ResidualBlock:
    def __init__(self,channels,device,seed):
        self.channels=channels
        self.device=wp.get_device(device)
        self.conv1=CircularConv2D(channels,channels,self.device,seed)
        self.conv2=CircularConv2D(channels,channels,self.device,seed+1)

    def __call__(self,inputs):
        hidden=silu_4d(self.conv1(inputs))
        residual=self.conv2(hidden)
        outputs=wp.empty(
            inputs.shape,dtype=float,device=self.device,requires_grad=True
        )
        wp.launch(
            kernels.add_4d_forward,
            dim=outputs.size,
            inputs=[
                inputs,
                residual,
                outputs,
                inputs.shape[0],
                inputs.shape[1],
                inputs.shape[2],
                self.channels,
            ],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return self.conv1.parameters()+self.conv2.parameters()


class PeriodicCNN:
    def __init__(self,in_channels,out_channels,device,seed):
        self.input_conv=CircularConv2D(in_channels,32,device,seed)
        self.blocks=[]
        for block_id in range(4):
            self.blocks.append(
                ResidualBlock(32,device,seed+1+2*block_id)
            )
        self.output_conv=CircularConv2D(32,out_channels,device,seed+9)

    def __call__(self,inputs):
        outputs=silu_4d(self.input_conv(inputs))
        for block in self.blocks:
            outputs=block(outputs)
        return self.output_conv(outputs)

    def parameters(self):
        parameters=self.input_conv.parameters()
        for block in self.blocks:
            parameters.extend(block.parameters())
        parameters.extend(self.output_conv.parameters())
        return parameters


def create_grid_positions(grid_len,grid_hei):
    grid_size=1.0/grid_len
    grid_x=np.tile(np.arange(grid_len,dtype=np.float32),grid_hei)
    grid_y=np.repeat(np.arange(grid_hei,dtype=np.float32),grid_len)
    return np.stack(
        ((grid_x+0.5)*grid_size,(grid_y+0.5)*grid_size),axis=-1
    ).astype(np.float32)


TEACHER_GRID_POSITIONS=create_grid_positions(
    TEACHER_GRID_LEN,TEACHER_GRID_HEI
)
STUDENT_GRID_POSITIONS=create_grid_positions(
    STUDENT_GRID_LEN,STUDENT_GRID_HEI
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
    cos_theta=np.cos(theta)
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
    gradient_factor=field["gamma"]*4.0*np.pi*np.pi*amplitudes
    gradient=np.empty(positions.shape[:-1]+(2,2),dtype=np.float64)
    gradient[...,0,0]=np.sum(
        -gradient_factor*k_x*k_y*cos_theta,axis=-1
    )
    gradient[...,0,1]=np.sum(
        -gradient_factor*k_y*k_y*cos_theta,axis=-1
    )
    gradient[...,1,0]=np.sum(
        gradient_factor*k_x*k_x*cos_theta,axis=-1
    )
    gradient[...,1,1]=np.sum(
        gradient_factor*k_x*k_y*cos_theta,axis=-1
    )
    return velocity.astype(np.float32),gradient.astype(np.float32)


def sample_fourier_field(rng):
    low_ids=rng.choice(len(LOW_WAVE_VECTORS),size=4,replace=False)
    high_ids=rng.choice(len(HIGH_WAVE_VECTORS),size=4,replace=False)
    wave_vectors=np.concatenate(
        (LOW_WAVE_VECTORS[low_ids],HIGH_WAVE_VECTORS[high_ids]),axis=0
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
    raw_velocity,_=evaluate_fourier_field(TEACHER_GRID_POSITIONS,field)
    raw_rms=np.sqrt(np.mean(np.sum(raw_velocity.astype(np.float64)**2,axis=-1)))
    field["gamma"]=U_REF/(raw_rms+1.0e-8)
    return field


def sample_initial_positions(rng,poisson_disk_sampler):
    """读取一个周期 Poisson 点集并施加随机平移。

    回调签名为
    sampler(rng,num_particles,min_distance,set_count,output_dir)->float32[N,2]。
    回调负责生成、缓存或从 16 个离线点集中选择一个点集。
    """
    if poisson_disk_sampler is None:
        raise NotImplementedError(
            "Provide poisson_disk_sampler(rng,num_particles,min_distance,"
            "set_count,output_dir). "
            "It must return one precomputed periodic point set with shape "
            f"({NUM_PARTICLES},2)."
        )
    positions=np.asarray(
        poisson_disk_sampler(
            rng,
            NUM_PARTICLES,
            BLUE_NOISE_MIN_DISTANCE,
            BLUE_NOISE_SET_COUNT,
            POISSON_DATA_DIR,
        ),
        dtype=np.float32,
    )
    if positions.shape!=(NUM_PARTICLES,2):
        raise ValueError(
            f"Poisson sampler must return shape ({NUM_PARTICLES},2),got {positions.shape}"
        )
    if not np.isfinite(positions).all():
        raise ValueError("Poisson sampler returned non-finite positions")
    translation=rng.random(2).astype(np.float32)
    return np.mod(positions+translation,1.0).astype(np.float32)


class StudentState:
    def __init__(self,device,batch_size):
        self.device=wp.get_device(device)
        self.batch_size=batch_size
        self.num_particles=batch_size*NUM_PARTICLES
        self.num_grids=batch_size*STUDENT_NUM_GRIDS
        self.grid_pos=wp.array(
            STUDENT_GRID_POSITIONS,dtype=wp.vec2,device=self.device
        )
        self.particle_pos=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.particle_vel=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.teacher_affine=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.grid_idx=wp.empty(self.num_particles,dtype=int,device=self.device)
        self.grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pic_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.target_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.pic_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.target_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.grid_rho=wp.empty(
            self.num_grids,dtype=float,device=self.device
        )
        self.grid_gradient=wp.empty(
            self.num_grids,dtype=wp.mat22,device=self.device
        )
        self.particle_features=wp.empty(
            (self.num_particles,FEATURE_DIM),dtype=float,device=self.device
        )

    def build_reference(self,positions,velocity,teacher_affine):
        self.particle_pos.assign(positions)
        self.particle_vel.assign(velocity)
        self.teacher_affine.assign(teacher_affine)
        wp.launch(
            compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.grid_idx,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                NUM_PARTICLES,
                STUDENT_NUM_GRIDS,
                self.num_particles,
            ],
            device=self.device,
        )
        self.grid_mass.zero_()
        self.pic_momentum.zero_()
        self.target_momentum.zero_()
        wp.launch(
            scatter_student_reference,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.particle_vel,
                self.teacher_affine,
                self.grid_idx,
                self.grid_pos,
                self.grid_mass,
                self.pic_momentum,
                self.target_momentum,
                MASS,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                self.num_particles,
                STUDENT_NUM_GRIDS,
                self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_student_reference,
            dim=self.num_grids,
            inputs=[
                self.grid_mass,
                self.pic_momentum,
                self.target_momentum,
                self.pic_velocity,
                self.target_velocity,
                self.grid_rho,
                STUDENT_GRID_SIZE,
                MASS_EPS,
                self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            compute_centered_velocity_gradient,
            dim=self.num_grids,
            inputs=[
                self.pic_velocity,
                self.grid_gradient,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                STUDENT_NUM_GRIDS,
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
                self.grid_rho,
                self.pic_velocity,
                self.grid_gradient,
                self.particle_features,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                self.num_particles,
                STUDENT_NUM_GRIDS,
                self.num_grids,
                RHO0,
                U_REF,
                MASS_EPS,
            ],
            device=self.device,
        )


class ModelContext:
    def __init__(self,state,particle_latent):
        self.state=state
        self.device=state.device
        self.particle_latent=particle_latent
        self.particle_pos=state.particle_pos
        self.particle_vel=state.particle_vel
        self.grid_idx=state.grid_idx
        self.grid_pos=state.grid_pos
        self.grid_mass=state.grid_mass
        self.pic_momentum=state.pic_momentum
        self.pic_velocity=state.pic_velocity
        self.grid_rho=state.grid_rho
        self.batch_size=state.batch_size
        self.particles_per_sample=NUM_PARTICLES
        self.grids_per_sample=STUDENT_NUM_GRIDS
        self.num_particles=state.num_particles
        self.num_grids=state.num_grids
        self.velocity_scale=U_REF
        self.momentum_scale=RHO0*STUDENT_GRID_SIZE*STUDENT_GRID_SIZE*U_REF
        self.total_mass=TOTAL_MASS
        self.mass_eps=MASS_EPS

    def concatenate(self,left,right):
        return concatenate_2d(left,right)

    def grid_features(self):
        grid_latent_sum=wp.zeros(
            (self.num_grids,LATENT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_latent_weight=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        grid_latent=wp.empty(
            (self.num_grids,LATENT_DIM),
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
            scatter_particle_latent_batch,
            dim=self.num_particles*LATENT_DIM,
            inputs=[
                self.particle_pos,
                self.particle_latent,
                self.grid_idx,
                self.grid_pos,
                grid_latent_sum,
                grid_latent_weight,
                MASS,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                self.num_particles,
                STUDENT_NUM_GRIDS,
                self.num_grids,
                LATENT_DIM,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.normalize_grid_latent,
            dim=self.num_grids*LATENT_DIM,
            inputs=[
                grid_latent_sum,
                grid_latent_weight,
                grid_latent,
                MASS_EPS,
                self.num_grids,
                LATENT_DIM,
            ],
            device=self.device,
        )
        wp.launch(
            assemble_grid_features,
            dim=self.num_grids,
            inputs=[
                grid_latent,
                self.pic_velocity,
                self.grid_rho,
                self.grid_mass,
                grid_features,
                RHO0,
                STUDENT_GRID_SIZE,
                U_REF,
                self.num_grids,
                LATENT_DIM,
            ],
            device=self.device,
        )
        return grid_features.reshape(
            (
                self.batch_size,
                STUDENT_GRID_HEI,
                STUDENT_GRID_LEN,
                GRID_FEATURE_DIM,
            )
        )

    def gather_grid_context(self,grid_context):
        particle_context=wp.empty(
            (self.num_particles,LATENT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            gather_grid_context_batch,
            dim=self.num_particles*LATENT_DIM,
            inputs=[
                self.particle_pos,
                grid_context,
                self.grid_idx,
                self.grid_pos,
                particle_context,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                self.num_particles,
                STUDENT_NUM_GRIDS,
                self.num_grids,
                LATENT_DIM,
            ],
            device=self.device,
        )
        return particle_context

    def affine_from_raw(self,raw_affine):
        particle_affine=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device,requires_grad=True
        )
        wp.launch(
            scale_affine_output,
            dim=self.num_particles,
            inputs=[
                raw_affine,
                particle_affine,
                2.0*U_REF/STUDENT_GRID_SIZE,
                self.num_particles,
            ],
            device=self.device,
        )
        return particle_affine

    def affine_p2g(self,particle_affine):
        grid_momentum=wp.zeros(
            (self.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        grid_velocity=wp.empty(
            (self.num_grids,2),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            scatter_affine_p2g,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,
                self.particle_vel,
                particle_affine,
                self.grid_idx,
                self.grid_pos,
                grid_momentum,
                MASS,
                STUDENT_GRID_SIZE,
                STUDENT_GRID_LEN,
                STUDENT_GRID_HEI,
                self.num_particles,
                STUDENT_NUM_GRIDS,
                self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            normalize_grid_momentum,
            dim=self.num_grids,
            inputs=[
                grid_momentum,
                self.grid_mass,
                grid_velocity,
                MASS_EPS,
                self.num_grids,
            ],
            device=self.device,
        )
        return grid_momentum,grid_velocity

    def affine_regularizer(self,particle_affine):
        regularizer=wp.zeros(
            self.batch_size,dtype=float,device=self.device,requires_grad=True
        )
        wp.launch(
            affine_regularizer,
            dim=self.num_particles,
            inputs=[
                particle_affine,
                regularizer,
                STUDENT_GRID_SIZE,
                U_REF,
                NUM_PARTICLES,
                self.num_particles,
            ],
            device=self.device,
        )
        return regularizer


def create_model(model_name,device,seed):
    if model_name=="model1":
        import model1
        model=model1.Model1(MLP,device,seed)
    elif model_name=="model2":
        import model2
        model=model2.Model2(MLP,PeriodicCNN,device,seed)
    elif model_name=="model3":
        import model3
        model=model3.Model3(MLP,PeriodicCNN,device,seed)
    else:
        raise ValueError(f"Unknown model {model_name}")
    return model


def learning_rate_at(update):
    if update<=30000:
        return 0.001
    if update<=45000:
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
    data={f"parameter_{index}":parameter.numpy() for index,parameter in enumerate(parameters)}
    data["update"]=np.asarray([update],dtype=np.int64)
    data["losses"]=np.asarray(losses,dtype=np.float32)
    path=os.path.join(CHECKPOINT_DIR,f"{model_name}_{update}.npz")
    np.savez(path,**data)
    return path


def prepare_batch(rng,poisson_disk_sampler,student):
    positions=[]
    velocities=[]
    gradients=[]
    for _ in range(student.batch_size):
        sample_positions=sample_initial_positions(rng,poisson_disk_sampler)
        field=sample_fourier_field(rng)
        sample_velocity,sample_gradient=evaluate_fourier_field(
            sample_positions,field
        )
        positions.append(sample_positions)
        velocities.append(sample_velocity)
        gradients.append(sample_gradient)
    student.build_reference(
        np.concatenate(positions,axis=0),
        np.concatenate(velocities,axis=0),
        np.concatenate(gradients,axis=0),
    )


def train_batch(
    student,
    encoder,
    model,
):
    loss=wp.zeros(1,dtype=float,device=student.device,requires_grad=True)
    tape=wp.Tape()
    with tape:
        particle_latent=encoder(student.particle_features)
        context=ModelContext(student,particle_latent)
        output=model.forward(context)
        wp.launch(
            phase1_loss,
            dim=student.num_grids,
            inputs=[
                output["velocity"],
                student.target_velocity,
                student.grid_mass,
                output["regularizer"],
                loss,
                TOTAL_MASS,
                U_REF,
                REGULARIZER_WEIGHT,
                1.0/float(student.batch_size),
                MASS_EPS,
                STUDENT_NUM_GRIDS,
                student.num_grids,
            ],
            device=student.device,
        )
    tape.backward(loss)
    return float(loss.numpy()[0])


def train(
    model_name=MODEL_NAME,
    poisson_disk_sampler=POISSON_DISK_SAMPLER,
    device=DEVICE,
    max_updates=MAX_UPDATES,
    batch_size=BATCH_SIZE,
):
    if batch_size<=0:
        raise ValueError("batch_size must be positive")
    if poisson_disk_sampler is None:
        raise NotImplementedError(
            "Set POISSON_DISK_SAMPLER or pass poisson_disk_sampler to train()."
        )
    rng=np.random.default_rng(TRAIN_SEED)
    student=StudentState(device,batch_size)
    encoder=MLP([FEATURE_DIM,32,32,LATENT_DIM],device,TRAIN_SEED+10)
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
        clear_parameter_gradients(parameters)
        prepare_batch(rng,poisson_disk_sampler,student)
        update_loss=train_batch(student,encoder,model)
        learning_rate=learning_rate_at(update)
        gradient_norm=apply_adamw(
            optimizer,parameters,learning_rate,student.device
        )
        clear_parameter_gradients(parameters)
        losses.append(update_loss)
        if update%LOG_INTERVAL==0 or update==1 or update==max_updates:
            print(
                f"model={model_name},update={update}/{max_updates},"
                f"loss={update_loss:.8e},grad_norm={gradient_norm:.6e},"
                f"lr={learning_rate:.1e}"
            )
        if update%CHECKPOINT_INTERVAL==0 or update==max_updates:
            save_checkpoint(model_name,update,encoder,model,losses)
    return encoder,model,losses


if __name__=="__main__":
    train(model_name="model1")
    train(model_name="model2")
    train(model_name="model3")
