import os
import sys


PHASE5_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE5_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
REPORT_PATH=os.path.join(PHASE5_DIR,"dd_test.md")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np
import warp as wp
from warp.fem.linalg import symmetric_eigenvalues_qr

from diff.phase2 import train as phase2_train
from diff.phase3 import model2 as apic_model


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=288
TEST_GRID_RESOLUTIONS=(32,40,44,48,52,56,60,64,72)
LOG_INTERVAL=9
MASS_EPS=1.0e-8
WEIGHT_EPS=1.0e-8
APIC_RANK_TOLERANCE=1.0e-6
HESSIAN_EIGEN_TOLERANCE=1.0e-6
HESSIAN_RANK_TOLERANCE=1.0e-5
HESSIAN_CONDITION_RATIO_MIN=1.0e-5
METHOD_NAMES=("APIC_LS","Kernel_D1","Kernel_D2")
METRIC_NAMES=("G2P_1","P2G_2","G2P_3")
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)

Vec6=wp.types.vector(length=6,dtype=wp.float32)
Mat23=wp.types.matrix(shape=(2,3),dtype=wp.float32)
Mat66=wp.types.matrix(shape=(6,6),dtype=wp.float32)


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y+grid_len)%grid_len*grid_len+(x+grid_len)%grid_len


@wp.func
def periodic_diff(a:wp.vec2,b:wp.vec2):
    difference=a-b
    difference[0]-=wp.floor(difference[0]+0.5)
    difference[1]-=wp.floor(difference[1]+0.5)
    return difference


@wp.func
def interpolation_kernel(value:float):
    absolute=wp.abs(value)
    result=0.0
    if absolute<0.5:
        result=0.75-absolute*absolute
    elif absolute<1.5:
        distance=1.5-absolute
        result=0.5*distance*distance
    return result


@wp.func
def interpolation_kernel_first(value:float):
    absolute=wp.abs(value)
    result=0.0
    if absolute<0.5:
        result=-2.0*value
    elif absolute<1.5:
        if value>=0.0:
            result=value-1.5
        else:
            result=value+1.5
    return result


@wp.func
def interpolation_kernel_second(value:float):
    absolute=wp.abs(value)
    result=0.0
    if absolute<0.5:
        result=-2.0
    elif absolute<1.5:
        result=1.0
    return result


@wp.func
def polynomial_basis(position:wp.vec2):
    x=position[0]
    y=position[1]
    return Vec6(1.0,x,y,x*x,x*y,y*y)


@wp.kernel(enable_backward=False)
def derivative_G2P(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_velocity:wp.array2d(dtype=float),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_gradient:wp.array(dtype=wp.mat22),
    particle_hessian:wp.array(dtype=Mat23),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    weight_eps:float,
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
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                grid=grid_base+local_grid
                velocity+=weight*wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )
                weight_sum+=weight
        velocity/=wp.max(weight_sum,weight_eps)

        gradient=wp.mat22(0.0,0.0,0.0,0.0)
        hessian=Mat23(0.0)
        inverse_h=1.0/grid_size
        inverse_h2=inverse_h*inverse_h
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                value_x=interpolation_kernel(normalized[0])
                value_y=interpolation_kernel(normalized[1])
                first_x=interpolation_kernel_first(normalized[0])
                first_y=interpolation_kernel_first(normalized[1])
                second_x=interpolation_kernel_second(normalized[0])
                second_y=interpolation_kernel_second(normalized[1])
                derivative_x=-first_x*value_y*inverse_h
                derivative_y=-value_x*first_y*inverse_h
                derivative_xx=second_x*value_y*inverse_h2
                derivative_xy=first_x*first_y*inverse_h2
                derivative_yy=value_x*second_y*inverse_h2
                grid=grid_base+local_grid
                delta=wp.vec2(
                    grid_velocity[grid,0],grid_velocity[grid,1]
                )-velocity
                gradient[0,0]+=delta[0]*derivative_x
                gradient[0,1]+=delta[0]*derivative_y
                gradient[1,0]+=delta[1]*derivative_x
                gradient[1,1]+=delta[1]*derivative_y
                hessian[0,0]+=delta[0]*derivative_xx
                hessian[0,1]+=delta[0]*derivative_xy
                hessian[0,2]+=delta[0]*derivative_yy
                hessian[1,0]+=delta[1]*derivative_xx
                hessian[1,1]+=delta[1]*derivative_xy
                hessian[1,2]+=delta[1]*derivative_yy
        particle_velocity[particle]=velocity
        particle_gradient[particle]=gradient
        particle_hessian[particle]=hessian


@wp.kernel(enable_backward=False)
def derivative_P2G_first(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_gradient:wp.array(dtype=wp.mat22),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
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
        velocity=particle_velocity[particle]
        gradient=particle_gradient[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                displacement=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                transfer_velocity=velocity+gradient*displacement
                weighted_mass=particle_mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    grid_momentum,grid,0,
                    weighted_mass*transfer_velocity[0],
                )
                wp.atomic_add(
                    grid_momentum,grid,1,
                    weighted_mass*transfer_velocity[1],
                )


@wp.kernel(enable_backward=False)
def derivative_P2G_second(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_gradient:wp.array(dtype=wp.mat22),
    particle_hessian:wp.array(dtype=Mat23),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    grid_mass:wp.array(dtype=float),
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
        velocity=particle_velocity[particle]
        gradient=particle_gradient[particle]
        hessian=particle_hessian[particle]
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                displacement=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )
                normalized=displacement/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                x=displacement[0]
                y=displacement[1]
                quadratic=wp.vec2(
                    0.5*(
                        hessian[0,0]*x*x
                        +2.0*hessian[0,1]*x*y
                        +hessian[0,2]*y*y
                    ),
                    0.5*(
                        hessian[1,0]*x*x
                        +2.0*hessian[1,1]*x*y
                        +hessian[1,2]*y*y
                    ),
                )
                transfer_velocity=(
                    velocity+gradient*displacement+quadratic
                )
                weighted_mass=particle_mass*weight
                grid=grid_base+local_grid
                wp.atomic_add(grid_mass,grid,weighted_mass)
                wp.atomic_add(
                    grid_momentum,grid,0,
                    weighted_mass*transfer_velocity[0],
                )
                wp.atomic_add(
                    grid_momentum,grid,1,
                    weighted_mass*transfer_velocity[1],
                )


@wp.kernel(enable_backward=False)
def classify_quadratic_moment(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_idx:wp.array(dtype=int),
    grid_pos:wp.array(dtype=wp.vec2),
    coefficient_rank:wp.array(dtype=int),
    condition_ratio:wp.array(dtype=float),
    grid_size:float,
    grid_len:int,
    grids_per_sample:int,
    eigen_tolerance:float,
    rank_tolerance:float,
    num_particles:int,
):
    particle=wp.tid()
    if particle<num_particles:
        cell=grid_idx[particle]
        local_cell=cell%grids_per_sample
        cell_x=local_cell%grid_len
        cell_y=local_cell//grid_len
        moment=Mat66(0.0)
        for offset_x in range(-1,2):
            for offset_y in range(-1,2):
                local_grid=grid_id(
                    cell_x+offset_x,cell_y+offset_y,grid_len
                )
                normalized=periodic_diff(
                    grid_pos[local_grid],particle_pos[particle]
                )/grid_size
                weight=(
                    interpolation_kernel(normalized[0])
                    *interpolation_kernel(normalized[1])
                )
                basis=polynomial_basis(normalized)
                moment+=weight*wp.outer(basis,basis)
        eigenvalues,_=symmetric_eigenvalues_qr(
            moment,eigen_tolerance
        )
        maximum=0.0
        for index in range(6):
            maximum=wp.max(maximum,eigenvalues[index])
        cutoff=rank_tolerance*maximum
        minimum=maximum
        rank=0
        for index in range(6):
            value=eigenvalues[index]
            if value>cutoff and maximum>0.0:
                minimum=wp.min(minimum,value)
                rank+=1
        ratio=0.0
        if maximum>0.0 and rank>0:
            ratio=minimum/maximum
        coefficient_rank[particle]=rank
        condition_ratio[particle]=ratio


class TransferState:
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
        self.target_particle_velocity=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.apic_velocity_1=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.apic_velocity_2=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.apic_affine_1=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.apic_affine_2=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.apic_valid_1=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.apic_valid_2=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.apic_grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.apic_grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.apic_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.derivative_velocity_1=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.derivative_gradient_1=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.derivative_hessian_1=wp.empty(
            self.num_particles,dtype=Mat23,device=self.device
        )
        self.d1_velocity_2=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.d1_gradient_2=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.d1_hessian_2=wp.empty(
            self.num_particles,dtype=Mat23,device=self.device
        )
        self.d2_velocity_2=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.d2_gradient_2=wp.empty(
            self.num_particles,dtype=wp.mat22,device=self.device
        )
        self.d2_hessian_2=wp.empty(
            self.num_particles,dtype=Mat23,device=self.device
        )
        self.d1_grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.d1_grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.d1_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.d2_grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.d2_grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.d2_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.quadratic_rank=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.quadratic_ratio=wp.empty(
            self.num_particles,dtype=float,device=self.device
        )

    def set_sample(self,positions,grid_velocity,target_velocity):
        self.particle_pos.assign(positions)
        self.initial_grid_velocity.assign(grid_velocity)
        self.target_particle_velocity.assign(target_velocity)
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

    def hessian_valid(self):
        wp.launch(
            classify_quadratic_moment,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.quadratic_rank,self.quadratic_ratio,
                self.grid_size,self.grid_len,self.num_grids,
                HESSIAN_EIGEN_TOLERANCE,HESSIAN_RANK_TOLERANCE,
                self.num_particles,
            ],
            device=self.device,
        )
        ranks=self.quadratic_rank.numpy()
        ratios=self.quadratic_ratio.numpy()
        valid=(
            (ranks==6)&np.isfinite(ratios)
            &(ratios>=HESSIAN_CONDITION_RATIO_MIN)
        )
        return bool(np.all(valid))

    def run_apic(self):
        wp.launch(
            apic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.apic_velocity_1,
                self.apic_affine_1,self.apic_valid_1,
                self.grid_size,self.grid_len,self.num_grids,
                WEIGHT_EPS,APIC_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        self.apic_grid_mass.zero_()
        self.apic_grid_momentum.zero_()
        wp.launch(
            apic_model.P2G,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.apic_velocity_1,
                self.apic_affine_1,self.grid_idx,self.grid_pos,
                self.apic_grid_mass,self.apic_grid_momentum,self.mass,
                self.grid_size,self.grid_len,self.num_grids,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.apic_grid_mass,self.apic_grid_momentum,
                self.apic_grid_velocity,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.apic_grid_velocity,self.apic_velocity_2,
                self.apic_affine_2,self.apic_valid_2,
                self.grid_size,self.grid_len,self.num_grids,
                WEIGHT_EPS,APIC_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        invalid_first=int(np.count_nonzero(self.apic_valid_1.numpy()!=1))
        invalid_second=int(np.count_nonzero(self.apic_valid_2.numpy()!=1))
        return (
            self.apic_velocity_1,self.apic_grid_velocity,
            self.apic_velocity_2,self.apic_grid_mass,
            invalid_first,invalid_second,
        )

    def run_derivatives(self):
        wp.launch(
            derivative_G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.derivative_velocity_1,
                self.derivative_gradient_1,self.derivative_hessian_1,
                self.grid_size,self.grid_len,self.num_grids,
                WEIGHT_EPS,self.num_particles,
            ],
            device=self.device,
        )
        self.d1_grid_mass.zero_()
        self.d1_grid_momentum.zero_()
        wp.launch(
            derivative_P2G_first,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.derivative_velocity_1,
                self.derivative_gradient_1,self.grid_idx,self.grid_pos,
                self.d1_grid_mass,self.d1_grid_momentum,self.mass,
                self.grid_size,self.grid_len,self.num_grids,
                self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.d1_grid_mass,self.d1_grid_momentum,
                self.d1_grid_velocity,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            derivative_G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.d1_grid_velocity,self.d1_velocity_2,
                self.d1_gradient_2,self.d1_hessian_2,
                self.grid_size,self.grid_len,self.num_grids,
                WEIGHT_EPS,self.num_particles,
            ],
            device=self.device,
        )
        self.d2_grid_mass.zero_()
        self.d2_grid_momentum.zero_()
        wp.launch(
            derivative_P2G_second,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.derivative_velocity_1,
                self.derivative_gradient_1,self.derivative_hessian_1,
                self.grid_idx,self.grid_pos,self.d2_grid_mass,
                self.d2_grid_momentum,self.mass,self.grid_size,
                self.grid_len,self.num_grids,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            apic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.d2_grid_mass,self.d2_grid_momentum,
                self.d2_grid_velocity,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            derivative_G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.d2_grid_velocity,self.d2_velocity_2,
                self.d2_gradient_2,self.d2_hessian_2,
                self.grid_size,self.grid_len,self.num_grids,
                WEIGHT_EPS,self.num_particles,
            ],
            device=self.device,
        )
        d1_output=(
            self.derivative_velocity_1,self.d1_grid_velocity,
            self.d1_velocity_2,self.d1_grid_mass,
        )
        d2_output=(
            self.derivative_velocity_1,self.d2_grid_velocity,
            self.d2_velocity_2,self.d2_grid_mass,
        )
        return d1_output,d2_output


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


def output_metrics(output,target_particle_velocity,target_grid_velocity):
    velocity_1,grid_velocity,velocity_2,grid_mass=output
    values={
        "G2P_1":particle_error(velocity_1,target_particle_velocity),
        "P2G_2":grid_error(grid_velocity,target_grid_velocity,grid_mass),
        "G2P_3":particle_error(velocity_2,target_particle_velocity),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise FloatingPointError(f"Non-finite transfer metrics: {values}")
    return values


def create_metrics():
    return {
        resolution:{
            method:{metric:[] for metric in METRIC_NAMES}
            for method in METHOD_NAMES
        }
        for resolution in TEST_GRID_RESOLUTIONS
    }


def record_metrics(entry,values):
    for metric in METRIC_NAMES:
        entry[metric].append(values[metric])


def mean(values):
    return float(np.mean(values,dtype=np.float64)) if values else float("nan")


def summarize(metrics,method):
    entries=[metrics[resolution][method] for resolution in TEST_GRID_RESOLUTIONS]
    return {
        "samples":sum(len(entry["G2P_1"]) for entry in entries),
        **{
            metric:mean([
                mean(entry[metric]) for entry in entries if entry[metric]
            ])
            for metric in METRIC_NAMES
        },
    }


def affine_difference(apic_affine,derivative_gradient):
    difference=(
        apic_affine.numpy().astype(np.float64)
        -derivative_gradient.numpy().astype(np.float64)
    )
    return float(np.mean(np.sum(difference*difference,axis=(1,2))))


def derivative_identity_check():
    fractions=(0.13,0.37,0.71)
    maximum=0.0
    for fraction in fractions:
        positions=np.asarray((-0.5,0.5,1.5),dtype=np.float64)-fraction
        values=np.asarray([
            interpolation_kernel_numpy(value) for value in positions
        ])
        first=np.asarray([
            -interpolation_kernel_first_numpy(value) for value in positions
        ])
        second=np.asarray([
            interpolation_kernel_second_numpy(value) for value in positions
        ])
        checks=(
            abs(np.sum(values)-1.0),abs(np.sum(first)),
            abs(np.sum(second)),
            abs(np.sum((positions+fraction)*first)-1.0),
            abs(np.sum((positions+fraction)**2*second)-2.0),
        )
        maximum=max(maximum,*checks)
    return maximum


def interpolation_kernel_numpy(value):
    absolute=abs(value)
    if absolute<0.5:
        return 0.75-absolute*absolute
    if absolute<1.5:
        return 0.5*(1.5-absolute)**2
    return 0.0


def interpolation_kernel_first_numpy(value):
    absolute=abs(value)
    if absolute<0.5:
        return -2.0*value
    if absolute<1.5:
        return value-1.5 if value>=0.0 else value+1.5
    return 0.0


def interpolation_kernel_second_numpy(value):
    absolute=abs(value)
    if absolute<0.5:
        return -2.0
    if absolute<1.5:
        return 1.0
    return 0.0


def evaluate_dataset(dataset_name,high_wave_vectors,device,sample_count):
    rng=np.random.default_rng(TEST_SEED)
    state_cache={}
    full_metrics=create_metrics()
    valid_metrics=create_metrics()
    affine_differences={resolution:[] for resolution in TEST_GRID_RESOLUTIONS}
    apic_invalid=[0,0]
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
        target_velocity=phase2_train.evaluate_fourier_field(positions,field)
        state.set_sample(positions,grid_velocity,target_velocity)
        valid=state.hessian_valid()
        apic_output=state.run_apic()
        apic_invalid[0]+=apic_output[4]
        apic_invalid[1]+=apic_output[5]
        d1_output,d2_output=state.run_derivatives()
        outputs={
            "APIC_LS":apic_output[:4],
            "Kernel_D1":d1_output,
            "Kernel_D2":d2_output,
        }
        for method,output in outputs.items():
            values=output_metrics(output,target_velocity,grid_velocity)
            record_metrics(full_metrics[grid_len][method],values)
            if valid:
                record_metrics(valid_metrics[grid_len][method],values)
        affine_differences[grid_len].append(affine_difference(
            state.apic_affine_1,state.derivative_gradient_1
        ))
        completed=sample_index+1
        if completed%LOG_INTERVAL==0 or completed==sample_count:
            print(
                f"dataset={dataset_name},sample={completed}/{sample_count},"
                f"grid={grid_len}x{grid_len}"
            )
    for subset_name,metrics in (
        ("full",full_metrics),("Hessian_valid",valid_metrics)
    ):
        for method in METHOD_NAMES:
            summary=summarize(metrics,method)
            print(
                f"result={dataset_name},subset={subset_name},method={method},"
                f"samples={summary['samples']},"
                f"E_G2P_1={summary['G2P_1']:.8e},"
                f"E_P2G_2={summary['P2G_2']:.8e},"
                f"E_G2P_3={summary['G2P_3']:.8e}"
            )
    return {
        "full":full_metrics,
        "hessian_valid":valid_metrics,
        "affine_difference":affine_differences,
        "apic_invalid":apic_invalid,
    }


def format_value(value):
    return f"{value:.8e}" if np.isfinite(value) else "—"


def summary_rows(results):
    rows=[]
    for dataset_name,dataset in results.items():
        for subset_name,subset_key in (
            ("全样本","full"),("Hessian有效","hessian_valid")
        ):
            for method in METHOD_NAMES:
                summary=summarize(dataset[subset_key],method)
                rows.append(
                    f"| {dataset_name} | {subset_name} | {method} | "
                    f"{summary['samples']} | "
                    f"{format_value(summary['G2P_1'])} | "
                    f"{format_value(summary['P2G_2'])} | "
                    f"{format_value(summary['G2P_3'])} |"
                )
    return rows


def detail_rows(results):
    rows=[]
    for dataset_name,dataset in results.items():
        for subset_name,subset_key in (
            ("全样本","full"),("Hessian有效","hessian_valid")
        ):
            metrics=dataset[subset_key]
            for resolution in TEST_GRID_RESOLUTIONS:
                for method in METHOD_NAMES:
                    entry=metrics[resolution][method]
                    rows.append(
                        f"| {dataset_name} | {subset_name} | {resolution} | "
                        f"{method} | {len(entry['G2P_1'])} | "
                        f"{format_value(mean(entry['G2P_1']))} | "
                        f"{format_value(mean(entry['P2G_2']))} | "
                        f"{format_value(mean(entry['G2P_3']))} |"
                    )
    return rows


def write_report(results,sample_count,identity_error):
    valid_counts=[
        summarize(dataset["hessian_valid"],"Kernel_D2")["samples"]
        for dataset in results.values()
    ]
    if len(set(valid_counts))!=1:
        raise RuntimeError(
            f"Hessian-valid sample counts differ by dataset: {valid_counts}"
        )
    valid_count=valid_counts[0]
    iid_d1=summarize(results["IID"]["full"],"Kernel_D1")
    iid_d2=summarize(results["IID"]["full"],"Kernel_D2")
    ood_d1=summarize(results["Fourier OOD"]["full"],"Kernel_D1")
    ood_d2=summarize(results["Fourier OOD"]["full"],"Kernel_D2")
    iid_apic=summarize(results["IID"]["full"],"APIC_LS")
    ood_apic=summarize(results["Fourier OOD"]["full"],"APIC_LS")
    iid_p2g_change=100.0*(iid_d2["P2G_2"]/iid_d1["P2G_2"]-1.0)
    ood_p2g_change=100.0*(ood_d2["P2G_2"]/ood_d1["P2G_2"]-1.0)
    iid_final_change=100.0*(iid_d2["G2P_3"]/iid_d1["G2P_3"]-1.0)
    ood_final_change=100.0*(ood_d2["G2P_3"]/ood_d1["G2P_3"]-1.0)
    iid_p2g_vs_apic=100.0*(iid_d2["P2G_2"]/iid_apic["P2G_2"]-1.0)
    ood_p2g_vs_apic=100.0*(ood_d2["P2G_2"]/ood_apic["P2G_2"]-1.0)
    iid_final_vs_apic=100.0*(iid_d2["G2P_3"]/iid_apic["G2P_3"]-1.0)
    ood_final_vs_apic=100.0*(ood_d2["G2P_3"]/ood_apic["G2P_3"]-1.0)
    affine_summary={
        dataset_name:mean([
            mean(values) for values in dataset["affine_difference"].values()
            if values
        ])
        for dataset_name,dataset in results.items()
    }
    lines=[
        "# Phase 5 Kernel Derivative Hessian测试",
        "",
        "## 1. 结论",
        "",
        "当前APIC实现使用核权重下的局部加权最小二乘：",
        "",
        "$$",
        "C_p=B_pD_p^{-1}.",
        "$$",
        "",
        "`Kernel_D1`直接对二次B-spline插值核求一阶导，"
        "`Kernel_D2`进一步求二阶导得到每个速度分量的Hessian。"
        "两种导数方法均不求解或求逆局部系数矩阵。",
        "",
        f"每个数据集测试{sample_count}个样本；Hessian有效子集为"
        f"{valid_count}个样本。四个统计组是IID全集、IID Hessian有效集、"
        "Fourier OOD全集和Fourier OOD Hessian有效集。",
        "",
        "| 数据集 | 统计范围 | 方法 | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        *summary_rows(results),
        "",
        f"相对Kernel_D1，加入核二阶导Hessian后，IID/OOD全样本的"
        f"P2G误差变化分别为`{iid_p2g_change:+.2f}%`和"
        f"`{ood_p2g_change:+.2f}%`，最终G2P误差变化分别为"
        f"`{iid_final_change:+.2f}%`和`{ood_final_change:+.2f}%`。",
        "",
        f"相对当前APIC，Kernel_D2在IID/OOD全样本上的P2G误差变化为"
        f"`{iid_p2g_vs_apic:+.2f}%`和`{ood_p2g_vs_apic:+.2f}%`，最终G2P误差变化为"
        f"`{iid_final_vs_apic:+.2f}%`和`{ood_final_vs_apic:+.2f}%`。"
        "因此，核二阶导在OOD的P2G阶段有明显收益，但没有形成跨数据集、"
        "跨完整roundtrip的一致优势。",
        "",
        "## 2. APIC最小二乘与核导数是否相同",
        "",
        "当前APIC先用核权重插值得到粒子速度，再构造",
        "",
        "$$",
        "B_p=\\sum_gw_{gp}(u_g-v_p)d_{gp}^T,\\qquad",
        "D_p=\\sum_gw_{gp}d_{gp}d_{gp}^T,\\qquad",
        "C_p^{LS}=B_pD_p^{-1}.",
        "$$",
        "",
        "核导数方法计算的是样条插值场对粒子坐标的导数：",
        "",
        "$$",
        "C_p^{DD}=\\sum_g(u_g-v_p)\\otimes\\nabla_{r_p}w_{gp}.",
        "$$",
        "",
        "两者对常数场都给出零梯度，对线性场都精确恢复同一个梯度；"
        "但对一般非线性grid场，它们是不同的线性算子，并不相等。"
        f"本次测试中两者第一次G2P affine的平均平方差为：IID "
        f"`{affine_summary['IID']:.8e}`，Fourier OOD "
        f"`{affine_summary['Fourier OOD']:.8e}`。",
        "",
        "## 3. 核二阶导重建",
        "",
        "令一维二次B-spline为$N(\\xi)$，二维权重为"
        "$w=N(\\xi_x)N(\\xi_y)$。对粒子坐标求导时：",
        "",
        "$$",
        "\\partial_{xx}w=\\frac{N''(\\xi_x)N(\\xi_y)}{h^2},\\qquad",
        "\\partial_{xy}w=\\frac{N'(\\xi_x)N'(\\xi_y)}{h^2},\\qquad",
        "\\partial_{yy}w=\\frac{N(\\xi_x)N''(\\xi_y)}{h^2}.",
        "$$",
        "",
        "每个粒子的两个速度分量分别保存$xx,xy,yy$三个二阶导数。"
        "P2G使用二阶Taylor形式：",
        "",
        "$$",
        "u_{p\\rightarrow g}=v_p+C_pd_{gp}"
        "+\\frac12"
        "\\begin{bmatrix}d_{gp}^TH_{p,x}d_{gp}\\\\"
        "d_{gp}^TH_{p,y}d_{gp}\\end{bmatrix}.",
        "$$",
        "",
        f"核的partition-of-unity、一阶线性重建和二阶重建恒等式"
        f"最大float64残差为`{identity_error:.8e}`。",
        "",
        "## 4. 稳定性边界",
        "",
        "DD方法没有局部矩阵、特征值截断或求逆，因此不会出现PolyPIC"
        "那种rank不足导致的样本跳过。本次所有DD样本均产生有限结果。"
        "报告中的Hessian有效子集只用于与Phase 3相同样本配对；该分类器"
        "只计算旧二阶矩矩阵的rank和condition，不参与DD transfer。",
        "",
        "但“不求逆”不等于数学意义上的绝对稳定。二阶导包含$1/h^2$"
        "缩放，会放大高频误差与噪声；二次B-spline只有$C^1$连续，"
        "其二阶导在分段节点处不连续。本实验验证的是无奇异求逆和"
        "全样本可执行性，精度仍必须由结果判断。",
        "",
        "## 5. 逐分辨率结果",
        "",
        "| 数据集 | 统计范围 | grid | 方法 | 样本数 | $E_{G2P}^{(1)}$ | "
        "$E_{P2G}^{(2)}$ | $E_{G2P}^{(3)}$ |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        *detail_rows(results),
        "",
        "## 6. 固定设置",
        "",
        f"- device：`{DEVICE}`",
        f"- seed：`{TEST_SEED}`",
        f"- 每个数据集样本数：`{sample_count}`",
        "- grid分辨率：`32,40,44,48,52,56,60,64,72`",
        "- IID高频范围：$5\\leq|k|\\leq16$",
        "- Fourier OOD高频范围：$17\\leq|k|\\leq20$",
        f"- Hessian condition ratio下限：`{HESSIAN_CONDITION_RATIO_MIN}`",
        f"- APIC invalid：IID `{results['IID']['apic_invalid']}`，"
        f"OOD `{results['Fourier OOD']['apic_invalid']}`",
        "",
    ]
    with open(REPORT_PATH,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
    print(f"saved={REPORT_PATH}")


def main(sample_count=TEST_SAMPLE_COUNT):
    if sample_count<=0:
        raise ValueError("sample_count must be positive")
    identity_error=derivative_identity_check()
    results={
        "IID":evaluate_dataset(
            "IID",phase2_train.HIGH_WAVE_VECTORS,DEVICE,sample_count
        ),
        "Fourier OOD":evaluate_dataset(
            "Fourier OOD",OOD_HIGH_WAVE_VECTORS,DEVICE,sample_count
        ),
    }
    write_report(results,sample_count,identity_error)


if __name__=="__main__":
    main()
