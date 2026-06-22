import json
import os
import sys


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIFF_DIR=os.path.join(ROOT_DIR,"diff")
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs")
WARP_CACHE_PATH=os.path.join(OUTPUT_DIR,"warp_cache")
RESULT_PATH=os.path.join(OUTPUT_DIR,"grad_check_results.json")
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
if ROOT_DIR not in sys.path:
    sys.path.insert(0,ROOT_DIR)
if DIFF_DIR not in sys.path:
    sys.path.insert(0,DIFF_DIR)


import numpy as np

from diff import layers
from diff.phase1 import model1 as phase1_model1
from diff.phase1 import model2 as phase1_model2
from diff.phase1 import train as phase1_train
from diff.phase2 import model1 as phase2_model1
from diff.phase2 import model2 as phase2_model2
from diff.phase2 import train as phase2_train


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=128
TEST_GRID_RESOLUTIONS=(44,52,60,72)
OOD_HIGH_WAVE_VECTORS=phase2_train.build_wave_vector_set(17.0,20.0)
MODEL_CONFIGS=(
    {
        "name":"Phase1_Model1@19400",
        "phase":1,
        "model_name":"model1",
        "update":19400,
        "checkpoint":os.path.join(
            ROOT_DIR,"outputs","phase1_new","checkpoints",
            "model1_19400.npz",
        ),
        "categories":{"velocity":(0,2)},
    },
    {
        "name":"Phase1_Model2@19800",
        "phase":1,
        "model_name":"model2",
        "update":19800,
        "checkpoint":os.path.join(
            ROOT_DIR,"outputs","phase1_new","checkpoints",
            "model2_19800.npz",
        ),
        "categories":{"velocity":(0,2),"affine":(2,6)},
    },
    {
        "name":"Phase2_Model1@8000",
        "phase":2,
        "model_name":"model1",
        "update":8000,
        "checkpoint":os.path.join(
            ROOT_DIR,"outputs","phase2","checkpoints",
            "model1_8000.npz",
        ),
        "categories":{"velocity":(0,2)},
    },
    {
        "name":"Phase2_Model2@9100",
        "phase":2,
        "model_name":"model2",
        "update":9100,
        "checkpoint":os.path.join(
            ROOT_DIR,"outputs","phase2","checkpoints",
            "model2_9100.npz",
        ),
        "categories":{"affine":(0,4)},
    },
)


def load_checkpoint(config,encoder,model):
    path=config["checkpoint"]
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
    if update!=config["update"]:
        raise ValueError(
            f"Expected update {config['update']},got {update}: {path}"
        )
    print(f"loaded={config['name']},checkpoint={path}")


def create_networks(config):
    if config["phase"]==1:
        encoder=phase1_train.FeatureEncoder(
            DEVICE,phase1_train.TRAIN_SEED+10
        )
        if config["model_name"]=="model1":
            model=phase1_model1.Model1(
                phase1_train.MLP,DEVICE,phase1_train.TRAIN_SEED+1000
            )
        else:
            model=phase1_model2.Model2(
                phase1_train.MLP,DEVICE,phase1_train.TRAIN_SEED+1000
            )
    else:
        encoder=phase2_train.FeatureEncoder(
            DEVICE,phase2_train.TRAIN_SEED+10
        )
        if config["model_name"]=="model1":
            model=phase2_model1.Model1(
                layers.MLP,DEVICE,phase2_train.TRAIN_SEED+1000
            )
        else:
            model=phase2_model2.Model2(
                layers.MLP,DEVICE,phase2_train.TRAIN_SEED+1000
            )
    load_checkpoint(config,encoder,model)
    return encoder,model


def generate_groups(high_wave_vectors):
    rng=np.random.default_rng(TEST_SEED)
    groups={
        resolution:{"positions":[],"particle":[],"grid":[]}
        for resolution in TEST_GRID_RESOLUTIONS
    }
    for sample_index in range(TEST_SAMPLE_COUNT):
        resolution=TEST_GRID_RESOLUTIONS[
            sample_index%len(TEST_GRID_RESOLUTIONS)
        ]
        _,positions=phase2_train.sample_initial_positions(rng,resolution)
        field=phase2_train.sample_fourier_field(rng,high_wave_vectors)
        groups[resolution]["positions"].append(positions)
        groups[resolution]["particle"].append(
            phase2_train.evaluate_fourier_field(positions,field)
        )
        groups[resolution]["grid"].append(
            phase2_train.evaluate_fourier_field(
                phase2_train.GRID_POSITIONS[resolution],field
            )
        )
    return groups


def create_state(config,resolution,group):
    batch_size=len(group["positions"])
    positions=np.concatenate(group["positions"],axis=0)
    particle_velocity=np.concatenate(group["particle"],axis=0)
    grid_velocity=np.concatenate(group["grid"],axis=0)
    if config["phase"]==1:
        state=phase1_train.StudentState(DEVICE,batch_size,resolution)
        state.build_reference(positions,particle_velocity,grid_velocity)
    else:
        state=phase2_train.StudentState(DEVICE,batch_size,resolution)
        state.build_reference(positions,grid_velocity,particle_velocity)
    return state


def raw_output(config,state,encoder,model):
    if config["phase"]==1:
        particle_latent,edge_context=encoder(state)
        context=phase1_train.ModelContext(
            state,particle_latent,edge_context
        )
        if config["model_name"]=="model1":
            decoder_input=context.model1_grid_features()
        else:
            decoder_input=context.concatenate(
                particle_latent,edge_context
            )
    else:
        grid_latent,neighbour_context=encoder(state)
        context=phase2_train.ModelContext(
            state,grid_latent,neighbour_context
        )
        if config["model_name"]=="model1":
            decoder_input=context.particle_decoder_input()
        else:
            decoder_input=context.concatenate(
                grid_latent,neighbour_context
            )
    return model.decoder(decoder_input).numpy().astype(np.float64)


def summarize(values):
    values=np.asarray(values,dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Non-finite raw decoder output")
    absolute=np.abs(values)
    derivative=1.0-np.tanh(values)**2
    utilization=np.abs(np.tanh(values))
    return {
        "count":int(values.size),
        "raw_abs_mean":float(np.mean(absolute)),
        "raw_abs_p95":float(np.quantile(absolute,0.95)),
        "raw_abs_p99":float(np.quantile(absolute,0.99)),
        "raw_abs_max":float(np.max(absolute)),
        "raw_abs_gt_2":float(np.mean(absolute>2.0)),
        "raw_abs_gt_3":float(np.mean(absolute>3.0)),
        "raw_abs_gt_5":float(np.mean(absolute>5.0)),
        "derivative_mean":float(np.mean(derivative)),
        "derivative_p05":float(np.quantile(derivative,0.05)),
        "derivative_p01":float(np.quantile(derivative,0.01)),
        "derivative_min":float(np.min(derivative)),
        "derivative_lt_0_1":float(np.mean(derivative<0.1)),
        "derivative_lt_0_01":float(np.mean(derivative<0.01)),
        "derivative_lt_0_001":float(np.mean(derivative<0.001)),
        "tanh_abs_mean":float(np.mean(utilization)),
        "tanh_abs_p99":float(np.quantile(utilization,0.99)),
    }


def evaluate_model(config,datasets):
    encoder,model=create_networks(config)
    result={}
    for dataset_name,groups in datasets.items():
        category_values={
            category:[] for category in config["categories"]
        }
        resolution_results={}
        for resolution in TEST_GRID_RESOLUTIONS:
            state=create_state(config,resolution,groups[resolution])
            raw=raw_output(config,state,encoder,model)
            resolution_results[str(resolution)]={}
            for category,(start,stop) in config["categories"].items():
                values=raw[:,start:stop].reshape(-1)
                category_values[category].append(values)
                resolution_results[str(resolution)][category]=summarize(values)
            print(
                f"model={config['name']},dataset={dataset_name},"
                f"grid={resolution},raw_shape={raw.shape}"
            )
        result[dataset_name]={
            "summary":{
                category:summarize(np.concatenate(values))
                for category,values in category_values.items()
            },
            "resolutions":resolution_results,
        }
    return result


def main():
    datasets={
        "IID":generate_groups(phase2_train.HIGH_WAVE_VECTORS),
        "Fourier_OOD":generate_groups(OOD_HIGH_WAVE_VECTORS),
    }
    models={
        config["name"]:evaluate_model(config,datasets)
        for config in MODEL_CONFIGS
    }
    result={
        "settings":{
            "device":DEVICE,
            "seed":TEST_SEED,
            "sample_count":TEST_SAMPLE_COUNT,
            "grid_resolutions":TEST_GRID_RESOLUTIONS,
            "derivative":"1-tanh(raw)^2",
        },
        "models":models,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(result,file,indent=2,sort_keys=True)
    print(f"saved={RESULT_PATH}")


if __name__=="__main__":
    main()
