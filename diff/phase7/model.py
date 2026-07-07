import os
import sys

import numpy as np
import warp as wp


PHASE7_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT_DIR=os.path.dirname(os.path.dirname(PHASE7_DIR))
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


PHASE1_START_UPDATE=19400
PHASE2_START_UPDATE=8000
PHASE1_START_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase1_new","checkpoints","model1_19400.npz"
)
PHASE2_START_CHECKPOINT=os.path.join(
    ROOT_DIR,"outputs","phase2","checkpoints","model1_8000.npz"
)


def load_checkpoint(path,encoder,model,expected_update=None):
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
    if expected_update is not None and update!=expected_update:
        raise ValueError(
            f"Expected update {expected_update},got {update}: {path}"
        )
    return update


def save_phase_checkpoint(path,update,encoder,model,losses,metadata):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    parameters=encoder.parameters()+model.parameters()
    data={
        f"parameter_{index}":parameter.numpy()
        for index,parameter in enumerate(parameters)
    }
    data["update"]=np.asarray([update],dtype=np.int64)
    data["losses"]=np.asarray(losses,dtype=np.float32)
    for key,value in metadata.items():
        if isinstance(value,str):
            data[key]=np.asarray([value])
        else:
            data[key]=np.asarray(value)
    np.savez(path,**data)
    return path


def clear_parameter_gradients(parameters):
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.zero_()


class Phase7Model:
    def __init__(
        self,
        device,
        phase1_checkpoint=PHASE1_START_CHECKPOINT,
        phase2_checkpoint=PHASE2_START_CHECKPOINT,
    ):
        self.device=wp.get_device(device)
        self.p2g_encoder=phase1_train.FeatureEncoder(
            self.device,phase1_train.TRAIN_SEED+10
        )
        self.p2g_model=phase1_model1.Model1(
            phase1_train.MLP,self.device,phase1_train.TRAIN_SEED+1000
        )
        self.phase1_loaded_update=load_checkpoint(
            phase1_checkpoint,self.p2g_encoder,self.p2g_model,
            PHASE1_START_UPDATE if phase1_checkpoint==PHASE1_START_CHECKPOINT else None
        )
        self.g2p_encoder=phase2_train.FeatureEncoder(
            self.device,phase2_train.TRAIN_SEED+10
        )
        self.g2p_model=phase2_model1.Model1(
            layers.MLP,self.device,phase2_train.TRAIN_SEED+1000
        )
        self.phase2_loaded_update=load_checkpoint(
            phase2_checkpoint,self.g2p_encoder,self.g2p_model,
            PHASE2_START_UPDATE if phase2_checkpoint==PHASE2_START_CHECKPOINT else None
        )
        self.p2g_state_cache={}
        self.g2p_state_cache={}
        self.latest_p2g_tape=None
        self.latest_p2g_output=None
        self.latest_p2g_loss=None
        self.latest_g2p_tape=None
        self.latest_g2p_loss=None

    def p2g_parameters(self):
        return self.p2g_encoder.parameters()+self.p2g_model.parameters()

    def g2p_parameters(self):
        return self.g2p_encoder.parameters()+self.g2p_model.parameters()

    def parameters(self):
        return self.p2g_parameters()+self.g2p_parameters()

    def states(self,grid_len):
        if grid_len not in self.p2g_state_cache:
            self.p2g_state_cache[grid_len]=phase1_train.StudentState(
                self.device,1,grid_len
            )
            self.g2p_state_cache[grid_len]=phase2_train.StudentState(
                self.device,1,grid_len
            )
        return self.p2g_state_cache[grid_len],self.g2p_state_cache[grid_len]

    def learned_p2g(self,grid_len,positions,particle_velocity):
        p2g_state,_=self.states(grid_len)
        target=np.zeros((p2g_state.num_grids,2),dtype=np.float32)
        p2g_state.build_reference(positions,particle_velocity,target)
        self.latest_p2g_loss=wp.zeros(
            1,dtype=float,device=self.device,requires_grad=True
        )
        self.latest_p2g_tape=wp.Tape()
        with self.latest_p2g_tape:
            particle_latent,edge_context=self.p2g_encoder(p2g_state)
            context=phase1_train.ModelContext(
                p2g_state,particle_latent,edge_context
            )
            self.latest_p2g_output=self.p2g_model.forward(context)
        return (
            self.latest_p2g_output["velocity"],
            self.latest_p2g_output["momentum"],
            p2g_state.grid_mass,
        )

    def backward_p2g(self,grid_velocity_grad):
        if self.latest_p2g_tape is None or self.latest_p2g_output is None:
            raise RuntimeError("learned_p2g must run before backward_p2g")
        self.latest_p2g_tape.backward(
            grads={self.latest_p2g_output["velocity"]:grid_velocity_grad}
        )

    def learned_g2p(
        self,
        grid_len,
        positions,
        grid_velocity,
        target_particle_velocity,
        loss_weight,
    ):
        _,g2p_state=self.states(grid_len)
        g2p_state.build_reference(
            positions,grid_velocity,target_particle_velocity
        )
        self.latest_g2p_loss=wp.zeros(
            1,dtype=float,device=self.device,requires_grad=True
        )
        self.latest_g2p_tape=wp.Tape()
        with self.latest_g2p_tape:
            grid_latent,neighbour_context=self.g2p_encoder(g2p_state)
            context=phase2_train.ModelContext(
                g2p_state,grid_latent,neighbour_context
            )
            output=self.g2p_model.forward(context)
            wp.launch(
                phase2_train.phase2_loss,
                dim=g2p_state.num_particles,
                inputs=[
                    output["velocity"],
                    g2p_state.target_velocity,
                    self.latest_g2p_loss,
                    g2p_state.mass,
                    g2p_state.total_mass,
                    phase2_train.U_REF,
                    loss_weight,
                    g2p_state.num_particles,
                ],
                device=self.device,
            )
        return output["velocity"],self.latest_g2p_loss

    def backward_g2p(self):
        if self.latest_g2p_tape is None or self.latest_g2p_loss is None:
            raise RuntimeError("learned_g2p must run before backward_g2p")
        self.latest_g2p_tape.backward(self.latest_g2p_loss)
