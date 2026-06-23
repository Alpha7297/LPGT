import json
import os
import sys


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase4")
RESULT_PATH=os.path.join(OUTPUT_DIR,"eval_results.json")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
os.makedirs(OUTPUT_DIR,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np
import warp as wp

from diff import layers
from diff.phase2 import model1 as phase2_model1
from diff.phase2 import train as phase2_train
from diff.phase3 import model1 as pic_model
from diff.phase3 import model2 as apic_model
from diff.phase3 import model3 as polypic_model
from diff.phase3 import model4 as learned_model
from diff.phase4 import model2 as phase4_model2
from diff.phase4 import train as phase4_train


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=288
TEST_GRID_RESOLUTIONS=(32,40,44,48,52,56,60,64,72)
SEEN_GRID_RESOLUTIONS=(32,40,48,56,64,72)
UNSEEN_GRID_RESOLUTIONS=(44,52,60)
METHOD_NAMES=("PIC","APIC","PolyPIC-2","Phase4_Learned_PG")
LOG_INTERVAL=9
MASS_EPS=1.0e-8
WEIGHT_EPS=1.0e-8
APIC_RANK_TOLERANCE=1.0e-6
POLYPIC_EIGEN_TOLERANCE=1.0e-6
POLYPIC_RANK_TOLERANCE=1.0e-5
POLYPIC_CONDITION_RATIO_MIN=1.0e-5
POLYNOMIAL_ERROR_TOLERANCE=2.0e-4
PHASE4_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase4","checkpoints","model2_47200.npz"
)
PHASE4_MODEL_NAME="model2"
PHASE4_EXPECTED_UPDATE=47200
PHASE2_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase2","checkpoints","model1_8000.npz"
)
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)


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


class TransferState:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.grid_size=1.0/grid_len
        self.grids_per_sample=grid_len*grid_len
        self.particles_per_sample=(
            phase2_train.PARTICLES_PER_CELL*self.grids_per_sample
        )
        self.num_grids=self.grids_per_sample
        self.num_particles=self.particles_per_sample
        self.mass=phase2_train.RHO0/self.particles_per_sample
        self.grid_pos=wp.array(
            phase2_train.GRID_POSITIONS[grid_len],
            dtype=wp.vec2,
            device=self.device,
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
        self.pic_velocity_1=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.pic_velocity_2=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.pic_grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.pic_grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.pic_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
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
        self.polypic_velocity_1=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.polypic_velocity_2=wp.empty(
            self.num_particles,dtype=wp.vec2,device=self.device
        )
        self.polypic_coefficients_1=wp.empty(
            self.num_particles,dtype=polypic_model.Mat26,device=self.device
        )
        self.polypic_coefficients_2=wp.empty(
            self.num_particles,dtype=polypic_model.Mat26,device=self.device
        )
        self.polypic_rank_1=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.polypic_rank_2=wp.empty(
            self.num_particles,dtype=int,device=self.device
        )
        self.polypic_ratio_1=wp.empty(
            self.num_particles,dtype=float,device=self.device
        )
        self.polypic_ratio_2=wp.empty(
            self.num_particles,dtype=float,device=self.device
        )
        self.polypic_grid_mass=wp.zeros(
            self.num_grids,dtype=float,device=self.device
        )
        self.polypic_grid_momentum=wp.zeros(
            (self.num_grids,2),dtype=float,device=self.device
        )
        self.polypic_grid_velocity=wp.empty(
            (self.num_grids,2),dtype=float,device=self.device
        )

    def set_sample(self,positions,grid_velocity,target_velocity):
        self.particle_pos.assign(positions)
        self.initial_grid_velocity.assign(grid_velocity)
        self.target_particle_velocity.assign(target_velocity)
        wp.launch(
            phase2_train.compute_grid_indices,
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

    def run_pic(self):
        wp.launch(
            pic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.pic_velocity_1,
                self.grid_size,self.grid_len,self.grids_per_sample,
                WEIGHT_EPS,self.num_particles,
            ],
            device=self.device,
        )
        self.pic_grid_mass.zero_()
        self.pic_grid_momentum.zero_()
        wp.launch(
            pic_model.P2G,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.pic_velocity_1,self.grid_idx,
                self.grid_pos,self.pic_grid_mass,self.pic_grid_momentum,
                self.mass,self.grid_size,self.grid_len,
                self.grids_per_sample,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            pic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.pic_grid_mass,self.pic_grid_momentum,
                self.pic_grid_velocity,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            pic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.pic_grid_velocity,self.pic_velocity_2,
                self.grid_size,self.grid_len,self.grids_per_sample,
                WEIGHT_EPS,self.num_particles,
            ],
            device=self.device,
        )
        return (
            self.pic_velocity_1,self.pic_grid_velocity,
            self.pic_velocity_2,self.pic_grid_mass,
        )

    def run_apic(self):
        wp.launch(
            apic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.apic_velocity_1,
                self.apic_affine_1,self.apic_valid_1,
                self.grid_size,self.grid_len,self.grids_per_sample,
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
                self.apic_grid_mass,self.apic_grid_momentum,
                self.mass,self.grid_size,self.grid_len,
                self.grids_per_sample,self.num_particles,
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
                self.grid_size,self.grid_len,self.grids_per_sample,
                WEIGHT_EPS,APIC_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        invalid_1=int(np.count_nonzero(self.apic_valid_1.numpy()!=1))
        invalid_2=int(np.count_nonzero(self.apic_valid_2.numpy()!=1))
        return (
            self.apic_velocity_1,self.apic_grid_velocity,
            self.apic_velocity_2,self.apic_grid_mass,
            invalid_1,invalid_2,
        )

    def polypic_condition(self,stage):
        if stage==1:
            ranks=self.polypic_rank_1.numpy()
            ratios=self.polypic_ratio_1.numpy()
        else:
            ranks=self.polypic_rank_2.numpy()
            ratios=self.polypic_ratio_2.numpy()
        finite=np.isfinite(ratios)
        valid=(
            (ranks==6)&finite
            &(ratios>=POLYPIC_CONDITION_RATIO_MIN)
        )
        effective_ratio=np.where((ranks==6)&finite,ratios,0.0)
        minimum=float(np.min(effective_ratio))
        return bool(np.all(valid)),minimum,int(np.count_nonzero(~valid))

    def run_polypic(self):
        wp.launch(
            polypic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.initial_grid_velocity,self.polypic_velocity_1,
                self.polypic_coefficients_1,self.polypic_rank_1,
                self.polypic_ratio_1,self.grid_size,self.grid_len,
                self.grids_per_sample,POLYPIC_EIGEN_TOLERANCE,
                POLYPIC_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        valid,minimum,invalid_count=self.polypic_condition(1)
        if not valid:
            return None,"first_G2P",minimum,invalid_count
        self.polypic_grid_mass.zero_()
        self.polypic_grid_momentum.zero_()
        wp.launch(
            polypic_model.P2G,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.polypic_coefficients_1,
                self.grid_idx,self.grid_pos,self.polypic_grid_mass,
                self.polypic_grid_momentum,self.mass,self.grid_size,
                self.grid_len,self.grids_per_sample,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            polypic_model.normalize_P2G,
            dim=self.num_grids,
            inputs=[
                self.polypic_grid_mass,self.polypic_grid_momentum,
                self.polypic_grid_velocity,MASS_EPS,self.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            polypic_model.G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,
                self.polypic_grid_velocity,self.polypic_velocity_2,
                self.polypic_coefficients_2,self.polypic_rank_2,
                self.polypic_ratio_2,self.grid_size,self.grid_len,
                self.grids_per_sample,POLYPIC_EIGEN_TOLERANCE,
                POLYPIC_RANK_TOLERANCE,self.num_particles,
            ],
            device=self.device,
        )
        valid,minimum,invalid_count=self.polypic_condition(2)
        if not valid:
            return None,"second_G2P",minimum,invalid_count
        output=(
            self.polypic_velocity_1,self.polypic_grid_velocity,
            self.polypic_velocity_2,self.polypic_grid_mass,
        )
        return output,None,minimum,0


class FrozenPhase4LearnedPG:
    def __init__(self,device):
        self.device=wp.get_device(device)
        self.p2g_encoder=phase4_train.FeatureEncoder(
            self.device,phase4_train.TRAIN_SEED+10,
            phase4_train.edge_feature_dim_for_model(PHASE4_MODEL_NAME)
        )
        self.p2g_model=phase4_model2.Model2(
            phase4_train.MLP,self.device,phase4_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE4_CHECKPOINT,self.p2g_encoder,self.p2g_model,
            PHASE4_EXPECTED_UPDATE
        )
        self.g2p_encoder=phase2_train.FeatureEncoder(
            self.device,phase2_train.TRAIN_SEED+10
        )
        self.g2p_model=phase2_model1.Model1(
            layers.MLP,self.device,phase2_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE2_CHECKPOINT,self.g2p_encoder,self.g2p_model,8000
        )
        self.p2g_states={}
        self.g2p_states={}

    def states(self,grid_len):
        if grid_len not in self.p2g_states:
            self.p2g_states[grid_len]=phase4_train.StudentState(
                self.device,1,grid_len
            )
            self.g2p_states[grid_len]=phase2_train.StudentState(
                self.device,1,grid_len
            )
        return self.p2g_states[grid_len],self.g2p_states[grid_len]

    def learned_g2p(
        self,state,positions,grid_velocity,target_velocity
    ):
        state.build_reference(positions,grid_velocity,target_velocity)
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
                state.mass,phase2_train.DELTA_VELOCITY_SCALE*phase2_train.U_REF,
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

    def learned_p2g(
        self,state,positions,particle_velocity,target_grid_velocity
    ):
        particle_values=particle_velocity.numpy()
        state.build_reference(
            positions,particle_values,target_grid_velocity
        )
        particle_latent,edge_context=self.p2g_encoder(state)
        context=phase4_train.ModelContext(
            state,particle_latent,edge_context
        )
        grid_features=context.model1_grid_features()
        raw_output=self.p2g_model.decoder(grid_features)
        grid_mass=wp.zeros(
            state.num_grids,dtype=float,device=self.device
        )
        pic_grid_momentum=wp.zeros(
            (state.num_grids,2),dtype=float,device=self.device
        )
        raw_delta_velocity=wp.empty(
            (state.num_grids,2),dtype=float,device=self.device
        )
        total_delta_momentum=wp.zeros(
            (state.batch_size,2),dtype=float,device=self.device
        )
        delta_velocity=wp.empty(
            (state.num_grids,2),dtype=float,device=self.device
        )
        grid_momentum=wp.empty(
            (state.num_grids,2),dtype=float,device=self.device
        )
        grid_velocity=wp.empty(
            (state.num_grids,2),dtype=float,device=self.device
        )
        wp.launch(
            learned_model.P2G,
            dim=state.num_particles,
            inputs=[
                state.particle_pos,state.particle_vel,state.grid_idx,
                state.grid_pos,grid_mass,pic_grid_momentum,state.mass,
                state.grid_size,state.grid_len,state.grids_per_sample,
                state.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            learned_model.decode_P2G_correction,
            dim=state.num_grids,
            inputs=[
                raw_output,grid_mass,raw_delta_velocity,
                total_delta_momentum,
                phase4_train.DELTA_VELOCITY_SCALE*phase4_train.U_REF,
                state.grids_per_sample,state.num_grids,
            ],
            device=self.device,
        )
        wp.launch(
            learned_model.apply_P2G_correction,
            dim=state.num_grids,
            inputs=[
                raw_delta_velocity,total_delta_momentum,grid_mass,
                pic_grid_momentum,delta_velocity,grid_momentum,
                grid_velocity,state.total_mass,MASS_EPS,
                state.grids_per_sample,state.num_grids,
            ],
            device=self.device,
        )
        return grid_velocity,grid_mass

    def run(self,grid_len,positions,grid_velocity,target_velocity):
        p2g_state,g2p_state=self.states(grid_len)
        velocity_1=self.learned_g2p(
            g2p_state,positions,grid_velocity,target_velocity
        )
        roundtrip_grid_velocity,grid_mass=self.learned_p2g(
            p2g_state,positions,velocity_1,grid_velocity
        )
        velocity_2=self.learned_g2p(
            g2p_state,positions,roundtrip_grid_velocity.numpy(),
            target_velocity,
        )
        return velocity_1,roundtrip_grid_velocity,velocity_2,grid_mass


def interpolation_kernel(value):
    absolute=abs(value)
    if absolute<0.5:
        return 0.75-absolute*absolute
    if absolute<1.5:
        return 0.5*(1.5-absolute)*(1.5-absolute)
    return 0.0


def moment_diagnostics(fraction):
    moment=np.zeros((6,6),dtype=np.float64)
    for offset_x in range(-1,2):
        for offset_y in range(-1,2):
            x=offset_x+0.5-fraction[0]
            y=offset_y+0.5-fraction[1]
            weight=interpolation_kernel(x)*interpolation_kernel(y)
            basis=np.asarray((1.0,x,y,x*x,x*y,y*y))
            moment+=weight*np.outer(basis,basis)
    singular=np.linalg.eigvalsh(moment)
    maximum=float(singular[-1])
    minimum=float(max(singular[0],0.0))
    rank=int(np.count_nonzero(
        singular>POLYPIC_RANK_TOLERANCE*maximum
    ))
    condition=float(maximum/minimum) if minimum>0.0 else float("inf")
    return minimum,condition,rank


def polynomial_fields(positions):
    x=positions[:,0].astype(np.float64)
    y=positions[:,1].astype(np.float64)
    return {
        "constant":np.stack((0.7+0.0*x,-0.4+0.0*x),axis=-1),
        "linear":np.stack(
            (0.2+0.3*x-0.4*y,-0.1+0.2*x+0.5*y),axis=-1
        ),
        "quadratic":np.stack(
            (
                0.1+0.2*x-0.3*y+0.4*x*x-0.2*x*y+0.1*y*y,
                -0.2+0.1*x+0.3*y-0.1*x*x+0.25*x*y+0.2*y*y,
            ),
            axis=-1,
        ),
    }


def polypic_reconstruction_check(device):
    grid_len=32
    grid_size=1.0/grid_len
    cell_x=12
    cell_y=13
    rng=np.random.default_rng(TEST_SEED)
    random_fractions=rng.uniform(0.05,0.95,size=(8,2))
    special_fractions=np.asarray(
        (
            (0.0,0.0),(0.5,0.0),(0.5,0.5),
            (1.0e-6,0.25),(1.0-1.0e-6,0.75),
        ),
        dtype=np.float64,
    )
    fractions=np.concatenate((random_fractions,special_fractions),axis=0)
    positions=np.stack(
        (
            (cell_x+fractions[:,0])*grid_size,
            (cell_y+fractions[:,1])*grid_size,
        ),
        axis=-1,
    ).astype(np.float32)
    grid_idx=np.full(
        len(positions),cell_y*grid_len+cell_x,dtype=np.int32
    )
    wp_positions=wp.array(positions,dtype=wp.vec2,device=device)
    wp_grid_idx=wp.array(grid_idx,dtype=int,device=device)
    wp_grid_pos=wp.array(
        phase2_train.GRID_POSITIONS[grid_len],dtype=wp.vec2,device=device
    )
    velocity=wp.empty(len(positions),dtype=wp.vec2,device=device)
    coefficients=wp.empty(
        len(positions),dtype=polypic_model.Mat26,device=device
    )
    rank=wp.empty(len(positions),dtype=int,device=device)
    ratio=wp.empty(len(positions),dtype=float,device=device)
    grid_fields=polynomial_fields(phase2_train.GRID_POSITIONS[grid_len])
    particle_fields=polynomial_fields(positions)
    valid_fraction_count=0
    moment_results=[]
    for index,fraction in enumerate(fractions):
        minimum,condition,numerical_rank=moment_diagnostics(fraction)
        valid=(
            numerical_rank==6
            and condition<=1.0/POLYPIC_CONDITION_RATIO_MIN
        )
        if valid:
            valid_fraction_count+=1
        status="valid" if valid else "skip_ill_conditioned"
        print(
            f"polypic_check=moment,offset={index},"
            f"fraction=({fraction[0]:.8f},{fraction[1]:.8f}),"
            f"min_singular={minimum:.8e},condition={condition:.8e},"
            f"rank={numerical_rank},status={status}"
        )
        moment_results.append({
            "offset":index,
            "fraction":[float(fraction[0]),float(fraction[1])],
            "minimum_singular":minimum,
            "condition":condition if np.isfinite(condition) else None,
            "rank":numerical_rank,
            "valid":valid,
        })
    if valid_fraction_count==0:
        raise RuntimeError("No non-degenerate PolyPIC reconstruction offset")
    reconstruction_results={}
    for field_name,grid_values in grid_fields.items():
        wp_grid_velocity=wp.array(
            grid_values.astype(np.float32),dtype=float,device=device
        )
        wp.launch(
            polypic_model.G2P,
            dim=len(positions),
            inputs=[
                wp_positions,wp_grid_idx,wp_grid_pos,wp_grid_velocity,
                velocity,coefficients,rank,ratio,grid_size,grid_len,
                grid_len*grid_len,POLYPIC_EIGEN_TOLERANCE,
                POLYPIC_RANK_TOLERANCE,len(positions),
            ],
            device=device,
        )
        rank_values=rank.numpy()
        ratio_values=ratio.numpy()
        valid=(
            (rank_values==6)&np.isfinite(ratio_values)
            &(ratio_values>=POLYPIC_CONDITION_RATIO_MIN)
        )
        error=np.linalg.norm(
            velocity.numpy().astype(np.float64)-particle_fields[field_name],
            axis=-1,
        )
        maximum=float(np.max(error[valid]))
        print(
            f"polypic_check=reconstruction,field={field_name},"
            f"valid={int(np.count_nonzero(valid))}/{len(valid)},"
            f"max_error={maximum:.8e}"
        )
        reconstruction_results[field_name]={
            "valid_offsets":int(np.count_nonzero(valid)),
            "total_offsets":len(valid),
            "maximum_error":maximum,
        }
        if maximum>POLYNOMIAL_ERROR_TOLERANCE:
            raise RuntimeError(
                f"PolyPIC {field_name} reconstruction failed: {maximum}"
            )
    return {
        "moments":moment_results,
        "reconstruction":reconstruction_results,
    }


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
    return float(
        np.sum(mass*squared)/(np.sum(mass)+MASS_EPS)
    )


def create_metrics():
    return {
        resolution:{
            method:{"G2P_1":[],"P2G_2":[],"G2P_3":[]}
            for method in METHOD_NAMES
        }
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


def report_entry(dataset_name,resolution,method,entry,skipped):
    print(
        f"dataset={dataset_name},grid={resolution},method={method},"
        f"samples={len(entry['G2P_1'])},skipped={skipped},"
        f"E_G2P_1={mean(entry['G2P_1']):.8e},"
        f"E_P2G_2={mean(entry['P2G_2']):.8e},"
        f"E_G2P_3={mean(entry['G2P_3']):.8e}"
    )


def report_group(dataset_name,group_name,resolutions,metrics,skips):
    for method in METHOD_NAMES:
        resolution_entries=[
            metrics[resolution][method] for resolution in resolutions
        ]
        values={
            metric_name:[mean(entry[metric_name]) for entry in resolution_entries]
            for metric_name in ("G2P_1","P2G_2","G2P_3")
        }
        valid=sum(
            len(metrics[resolution][method]["G2P_1"])
            for resolution in resolutions
        )
        skipped=sum(skips[resolution][method] for resolution in resolutions)
        print(
            f"dataset={dataset_name},group={group_name},method={method},"
            f"valid_samples={valid},skipped={skipped},"
            f"E_G2P_1={mean(values['G2P_1']):.8e},"
            f"E_P2G_2={mean(values['P2G_2']):.8e},"
            f"E_G2P_3={mean(values['G2P_3']):.8e}"
        )


def report_metrics(dataset_name,metrics,skips,sample_count):
    print(f"\nresult={dataset_name},samples={sample_count},seed={TEST_SEED}")
    for resolution in TEST_GRID_RESOLUTIONS:
        for method in METHOD_NAMES:
            report_entry(
                dataset_name,resolution,method,
                metrics[resolution][method],skips[resolution][method],
            )
    report_group(
        dataset_name,"all",TEST_GRID_RESOLUTIONS,metrics,skips
    )
    report_group(
        dataset_name,"seen",SEEN_GRID_RESOLUTIONS,metrics,skips
    )
    report_group(
        dataset_name,"unseen",UNSEEN_GRID_RESOLUTIONS,metrics,skips
    )
    print()


def evaluate_dataset(
    dataset_name,high_wave_vectors,learned_pg,device,sample_count
):
    rng=np.random.default_rng(TEST_SEED)
    state_cache={}
    metrics=create_metrics()
    paired_metrics=create_metrics()
    skips={
        resolution:{method:0 for method in METHOD_NAMES}
        for resolution in TEST_GRID_RESOLUTIONS
    }
    apic_invalid=[0,0]
    polypic_skip_stages={"first_G2P":0,"second_G2P":0}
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
        state.set_sample(positions,grid_velocity,target_velocity)
        pic_output=state.run_pic()
        record_metrics(
            metrics[grid_len]["PIC"],pic_output,
            target_velocity,grid_velocity,
        )
        apic_output=state.run_apic()
        apic_invalid[0]+=apic_output[4]
        apic_invalid[1]+=apic_output[5]
        apic_values=apic_output[:4]
        record_metrics(
            metrics[grid_len]["APIC"],apic_values,
            target_velocity,grid_velocity,
        )
        polypic_output,stage,minimum,invalid_count=state.run_polypic()
        if polypic_output is None:
            skips[grid_len]["PolyPIC-2"]+=1
            polypic_skip_stages[stage]+=1
            print(
                f"dataset={dataset_name},sample={sample_index+1},"
                f"grid={grid_len},method=PolyPIC-2,status=skipped,"
                f"stage={stage},minimum_ratio={minimum:.8e},"
                f"invalid_particles={invalid_count}"
            )
        else:
            record_metrics(
                metrics[grid_len]["PolyPIC-2"],polypic_output,
                target_velocity,grid_velocity,
            )
        learned_output=learned_pg.run(
            grid_len,positions,grid_velocity,target_velocity
        )
        record_metrics(
            metrics[grid_len]["Phase4_Learned_PG"],learned_output,
            target_velocity,grid_velocity,
        )
        if polypic_output is not None:
            for method,output in (
                ("PIC",pic_output),("APIC",apic_values),
                ("PolyPIC-2",polypic_output),
                ("Phase4_Learned_PG",learned_output),
            ):
                record_metrics(
                    paired_metrics[grid_len][method],output,
                    target_velocity,grid_velocity,
                )
        completed=sample_index+1
        if completed%LOG_INTERVAL==0 or completed==sample_count:
            print(
                f"dataset={dataset_name},sample={completed}/{sample_count},"
                f"grid={grid_len}x{grid_len}"
            )
    print(
        f"dataset={dataset_name},method=APIC,"
        f"invalid_first={apic_invalid[0]},invalid_second={apic_invalid[1]}"
    )
    print(
        f"dataset={dataset_name},method=PolyPIC-2,"
        f"skipped_first={polypic_skip_stages['first_G2P']},"
        f"skipped_second={polypic_skip_stages['second_G2P']}"
    )
    report_metrics(dataset_name,metrics,skips,sample_count)
    return {
        "metrics":metrics,
        "polypic_valid_subset_metrics":paired_metrics,
        "skips":skips,
        "apic_invalid":{
            "first_G2P":apic_invalid[0],"second_G2P":apic_invalid[1]
        },
        "polypic_skips":polypic_skip_stages,
    }


def main(sample_count=TEST_SAMPLE_COUNT):
    if sample_count<=0:
        raise ValueError("sample_count must be positive")
    reconstruction=polypic_reconstruction_check(DEVICE)
    learned_pg=FrozenPhase4LearnedPG(DEVICE)
    iid=evaluate_dataset(
        "IID",phase2_train.HIGH_WAVE_VECTORS,
        learned_pg,DEVICE,sample_count,
    )
    ood=evaluate_dataset(
        "Fourier_OOD",OOD_HIGH_WAVE_VECTORS,
        learned_pg,DEVICE,sample_count,
    )
    result={
        "settings":{
            "device":DEVICE,
            "seed":TEST_SEED,
            "sample_count":sample_count,
            "grid_resolutions":TEST_GRID_RESOLUTIONS,
            "polypic_condition_ratio_min":POLYPIC_CONDITION_RATIO_MIN,
            "phase4_checkpoint":PHASE4_CHECKPOINT,
            "phase4_model":PHASE4_MODEL_NAME,
            "phase4_expected_update":PHASE4_EXPECTED_UPDATE,
            "phase2_checkpoint":PHASE2_CHECKPOINT,
        },
        "polypic_reconstruction":reconstruction,
        "datasets":{"IID":iid,"Fourier_OOD":ood},
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(result,file,indent=2,sort_keys=True)
    print(f"saved={RESULT_PATH}")


if __name__=="__main__":
    main()
