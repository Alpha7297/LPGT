import os
import re


import numpy as np

import train


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=128
TEST_GRID_RESOLUTIONS=(44,52,60,72)
LOG_INTERVAL=8
MODEL_NAMES=("model1","model2")
CHECKPOINT_DIR=train.CHECKPOINT_DIR
OOD_HIGH_WAVE_VECTORS=train.build_wave_vector_set(17.0,20.0)


def latest_checkpoint(model_name):
    pattern=re.compile(rf"^{re.escape(model_name)}_(\d+)\.npz$")
    candidates=[]
    if not os.path.isdir(CHECKPOINT_DIR):
        raise FileNotFoundError(f"Missing checkpoint directory {CHECKPOINT_DIR}")
    for filename in os.listdir(CHECKPOINT_DIR):
        match=pattern.match(filename)
        if match is not None:
            candidates.append((int(match.group(1)),filename))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found for {model_name} in {CHECKPOINT_DIR}"
        )
    _,filename=max(candidates)
    return os.path.join(CHECKPOINT_DIR,filename)


def load_checkpoint(path,encoder,model):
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
    return update


def create_networks(device):
    networks={}
    for model_name in MODEL_NAMES:
        encoder=train.FeatureEncoder(device,train.TRAIN_SEED+10)
        model=train.create_model(model_name,device,train.TRAIN_SEED+1000)
        checkpoint_path=latest_checkpoint(model_name)
        update=load_checkpoint(checkpoint_path,encoder,model)
        networks[model_name]=(encoder,model)
        print(
            f"loaded={model_name},update={update},checkpoint={checkpoint_path}"
        )
    return networks


def particle_velocity_error(velocity,target_velocity):
    difference=(velocity-target_velocity)/train.U_REF
    return float(
        np.mean(np.sum(difference*difference,axis=-1,dtype=np.float64))
    )


def weighted_grid_error(velocity,target_velocity,grid_mass):
    difference=(velocity-target_velocity)/train.U_REF
    squared=np.sum(difference*difference,axis=-1,dtype=np.float64)
    return float(
        np.sum(grid_mass*squared,dtype=np.float64)
        /(np.sum(grid_mass,dtype=np.float64)+train.MASS_EPS)
    )


def speed_errors(velocity,target_velocity):
    speed=np.linalg.norm(velocity.astype(np.float64),axis=-1)
    target_speed=np.linalg.norm(target_velocity.astype(np.float64),axis=-1)
    rms=np.sqrt(np.mean(speed*speed))
    target_rms=np.sqrt(np.mean(target_speed*target_speed))
    maximum=np.max(speed)
    target_maximum=np.max(target_speed)
    return (
        float(abs(rms-target_rms)/(target_rms+train.MASS_EPS)),
        float(abs(maximum-target_maximum)/(target_maximum+train.MASS_EPS)),
    )


def create_metric_entry():
    return {
        "velocity":[],
        "improvement":[],
        "momentum":[],
        "rms":[],
        "maximum":[],
        "reconstruction":[],
    }


def create_metrics():
    return {
        resolution:{
            "mass":[],
            "roundtrip":[],
            "PIC":create_metric_entry(),
            "model1":create_metric_entry(),
            "model2":create_metric_entry(),
        }
        for resolution in TEST_GRID_RESOLUTIONS
    }


def record_output(entry,particle_velocity,state,pic_error):
    velocity=particle_velocity.numpy()
    target_velocity=state.target_velocity.numpy()
    grid_mass=state.grid_mass.numpy()
    grid_velocity=state.grid_velocity.numpy()
    velocity_error=particle_velocity_error(velocity,target_velocity)
    rms_error,maximum_error=speed_errors(velocity,target_velocity)
    reconstructed_velocity,_=train.reconstruct_grid_velocity(
        state,particle_velocity
    )
    reconstruction_error=weighted_grid_error(
        reconstructed_velocity.numpy(),grid_velocity,grid_mass
    )
    particle_momentum=state.mass*np.sum(
        velocity,axis=0,dtype=np.float64
    )
    source_momentum=np.sum(
        grid_mass[:,None]*grid_velocity,axis=0,dtype=np.float64
    )
    entry["velocity"].append(velocity_error)
    entry["improvement"].append(
        float((pic_error-velocity_error)/(pic_error+train.MASS_EPS))
    )
    entry["momentum"].append(
        float(np.linalg.norm(particle_momentum-source_momentum))
    )
    entry["rms"].append(rms_error)
    entry["maximum"].append(maximum_error)
    entry["reconstruction"].append(reconstruction_error)


def evaluate_dataset(
    dataset_name,high_wave_vectors,networks,device,sample_count
):
    rng=np.random.default_rng(TEST_SEED)
    state_cache={}
    metrics=create_metrics()
    for sample_index in range(sample_count):
        grid_len=TEST_GRID_RESOLUTIONS[
            sample_index%len(TEST_GRID_RESOLUTIONS)
        ]
        if grid_len not in state_cache:
            state_cache[grid_len]=train.StudentState(device,1,grid_len)
        state=state_cache[grid_len]
        train.prepare_batch(rng,state,high_wave_vectors)
        resolution_metrics=metrics[grid_len]
        grid_mass=state.grid_mass.numpy()
        roundtrip_error=state.roundtrip_error.numpy()
        pic_velocity=state.pic_particle_velocity.numpy()
        target_velocity=state.target_velocity.numpy()
        pic_error=particle_velocity_error(pic_velocity,target_velocity)
        resolution_metrics["mass"].append(grid_mass)
        resolution_metrics["roundtrip"].append(
            weighted_grid_error(
                state.roundtrip_velocity.numpy(),
                state.grid_velocity.numpy(),
                grid_mass,
            )
        )
        record_output(
            resolution_metrics["PIC"],
            state.pic_particle_velocity,
            state,
            pic_error,
        )
        for model_name,(encoder,model) in networks.items():
            grid_latent,neighbour_context=encoder(state)
            context=train.ModelContext(state,grid_latent,neighbour_context)
            output=model.forward(context)
            record_output(
                resolution_metrics[model_name],
                output["velocity"],
                state,
                pic_error,
            )
            del output,context,grid_latent,neighbour_context
        sample_id=sample_index+1
        if sample_id%LOG_INTERVAL==0 or sample_id==sample_count:
            print(
                f"dataset={dataset_name},sample={sample_id}/{sample_count},"
                f"grid={grid_len}x{grid_len},"
                f"roundtrip_rms={float(np.sqrt(np.mean(roundtrip_error**2))):.6e}"
            )
    report_metrics(dataset_name,metrics,sample_count)


def mean(values):
    if not values:
        return float("nan")
    return float(np.mean(values,dtype=np.float64))


def report_entry(dataset_name,grid_len,model_name,entry):
    print(
        f"dataset={dataset_name},grid={grid_len},model={model_name},"
        f"E_velocity={mean(entry['velocity']):.8e},"
        f"improvement={mean(entry['improvement']):.8e},"
        f"momentum={mean(entry['momentum']):.8e},"
        f"E_rms={mean(entry['rms']):.8e},"
        f"E_max={mean(entry['maximum']):.8e},"
        f"E_reconstruction={mean(entry['reconstruction']):.8e}"
    )


def report_metrics(dataset_name,metrics,sample_count):
    print(f"\nresult={dataset_name},samples={sample_count},seed={TEST_SEED}")
    for grid_len in TEST_GRID_RESOLUTIONS:
        resolution_metrics=metrics[grid_len]
        mass=np.concatenate(resolution_metrics["mass"])
        print(
            f"dataset={dataset_name},grid={grid_len},"
            f"samples={len(resolution_metrics['mass'])},"
            f"particles={train.PARTICLES_PER_CELL*grid_len*grid_len},"
            f"mass_min={np.min(mass):.8e},"
            f"roundtrip={mean(resolution_metrics['roundtrip']):.8e}"
        )
        for model_name in ("PIC",)+MODEL_NAMES:
            report_entry(
                dataset_name,grid_len,model_name,
                resolution_metrics[model_name],
            )
    print()


def main(sample_count=TEST_SAMPLE_COUNT):
    if sample_count<=0:
        raise ValueError("sample_count must be positive")
    networks=create_networks(DEVICE)
    evaluate_dataset(
        "IID",train.HIGH_WAVE_VECTORS,networks,DEVICE,sample_count
    )
    evaluate_dataset(
        "Fourier_OOD",OOD_HIGH_WAVE_VECTORS,networks,DEVICE,sample_count
    )


if __name__=="__main__":
    main()
