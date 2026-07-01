"""Phase 6 Model 3:frozen learned P2G/G2P transfer."""

import os
import sys

import numpy as np
import warp as wp


PHASE6_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE6_DIR))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


from diff import layers
from diff.phase1 import model1 as phase1_model1
from diff.phase1 import train as phase1_train
from diff.phase2 import model1 as phase2_model1
from diff.phase2 import train as phase2_train
from diff.phase6 import kernels


PHASE1_EXPECTED_UPDATE=19400
PHASE2_EXPECTED_UPDATE=8000
PHASE1_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase1_new","checkpoints","model1_19400.npz"
)
PHASE2_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase2","checkpoints","model1_8000.npz"
)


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


class LearnedPGModel:
    name="learnedPG"

    def __init__(self,device,grid_len,num_particles):
        self.device=wp.get_device(device)
        self.grid_len=grid_len
        self.num_particles=num_particles
        self.particle_velocity=wp.empty(
            num_particles,dtype=wp.vec2,device=self.device
        )
        self.p2g_encoder=phase1_train.FeatureEncoder(
            self.device,phase1_train.TRAIN_SEED+10
        )
        self.p2g_model=phase1_model1.Model1(
            phase1_train.MLP,self.device,phase1_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE1_CHECKPOINT,self.p2g_encoder,self.p2g_model,
            PHASE1_EXPECTED_UPDATE
        )
        self.g2p_encoder=phase2_train.FeatureEncoder(
            self.device,phase2_train.TRAIN_SEED+10
        )
        self.g2p_model=phase2_model1.Model1(
            layers.MLP,self.device,phase2_train.TRAIN_SEED+1000
        )
        load_checkpoint(
            PHASE2_CHECKPOINT,self.g2p_encoder,self.g2p_model,
            PHASE2_EXPECTED_UPDATE
        )
        self.p2g_state=phase1_train.StudentState(self.device,1,grid_len)
        self.g2p_state=phase2_train.StudentState(self.device,1,grid_len)
        self.zero_particle_target=np.zeros((num_particles,2),dtype=np.float32)
        self.zero_grid_target=np.zeros((grid_len*grid_len,2),dtype=np.float32)

    def initialize(self,state):
        self.g2p(state)

    def p2g(self,state):
        positions=state.particle_pos.numpy()
        particle_velocity=self.particle_velocity.numpy()
        self.p2g_state.build_reference(
            positions,particle_velocity,self.zero_grid_target
        )
        particle_latent,edge_context=self.p2g_encoder(self.p2g_state)
        context=phase1_train.ModelContext(
            self.p2g_state,particle_latent,edge_context
        )
        output=self.p2g_model.forward(context)
        wp.launch(
            kernels.copy_grid_velocity,
            dim=state.num_grids,
            inputs=[output["velocity"],state.grid_velocity,state.num_grids],
            device=self.device,
        )
        wp.launch(
            kernels.copy_grid_mass_density,
            dim=state.num_grids,
            inputs=[
                self.p2g_state.grid_mass,state.grid_mass,state.grid_density,
                state.grid_size,state.num_grids,
            ],
            device=self.device,
        )

    def g2p(self,state):
        positions=state.particle_pos.numpy()
        grid_velocity=state.grid_velocity.numpy()
        self.g2p_state.build_reference(
            positions,grid_velocity,self.zero_particle_target
        )
        grid_latent,neighbour_context=self.g2p_encoder(self.g2p_state)
        context=phase2_train.ModelContext(
            self.g2p_state,grid_latent,neighbour_context
        )
        output=self.g2p_model.forward(context)
        wp.copy(self.particle_velocity,output["velocity"])

    def velocity(self):
        return self.particle_velocity
