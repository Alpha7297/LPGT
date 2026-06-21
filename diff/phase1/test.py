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


def weighted_mean(values,grid_mass):
    return float(
        np.sum(grid_mass*values,dtype=np.float64)
        /(np.sum(grid_mass,dtype=np.float64)+train.MASS_EPS)
    )


def velocity_errors(velocity,target_velocity,grid_mass):
    difference=(velocity-target_velocity)/train.U_REF
    squared=np.sum(difference*difference,axis=-1,dtype=np.float64)
    return weighted_mean(squared,grid_mass),float(np.mean(squared))


def derivatives(velocity,grid_len):
    field=velocity.reshape(grid_len,grid_len,2).astype(np.float64)
    scale=0.5*grid_len
    du_dx=(np.roll(field,-1,axis=1)-np.roll(field,1,axis=1))*scale
    du_dy=(np.roll(field,-1,axis=0)-np.roll(field,1,axis=0))*scale
    divergence=du_dx[...,0]+du_dy[...,1]
    vorticity=du_dx[...,1]-du_dy[...,0]
    return divergence.reshape(-1),vorticity.reshape(-1)


def structure_errors(velocity,target_velocity,grid_mass,grid_len):
    divergence,vorticity=derivatives(velocity,grid_len)
    target_divergence,target_vorticity=derivatives(target_velocity,grid_len)
    divergence_error=weighted_mean(
        ((divergence-target_divergence)*grid_len**-1)**2,grid_mass
    )
    vorticity_error=weighted_mean(
        ((vorticity-target_vorticity)*grid_len**-1)**2,grid_mass
    )
    energy=0.5*np.sum(
        grid_mass*np.sum(velocity.astype(np.float64)**2,axis=-1),
        dtype=np.float64,
    )
    target_energy=0.5*np.sum(
        grid_mass*np.sum(target_velocity.astype(np.float64)**2,axis=-1),
        dtype=np.float64,
    )
    relative_energy_error=abs(energy-target_energy)/(target_energy+train.MASS_EPS)
    return divergence_error,vorticity_error,float(relative_energy_error)


def create_metric_entry():
    return {
        "weighted":[],
        "unweighted":[],
        "divergence":[],
        "vorticity":[],
        "energy":[],
        "momentum":[],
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


def record_output(entry,velocity,momentum,state):
    target_velocity=state.target_velocity.numpy()
    grid_mass=state.grid_mass.numpy()
    weighted,unweighted=velocity_errors(
        velocity,target_velocity,grid_mass
    )
    divergence,vorticity,energy=structure_errors(
        velocity,target_velocity,grid_mass,state.grid_len
    )
    particle_momentum=state.mass*np.sum(
        state.particle_vel.numpy(),axis=0,dtype=np.float64
    )
    grid_momentum=np.sum(momentum,axis=0,dtype=np.float64)
    entry["weighted"].append(weighted)
    entry["unweighted"].append(unweighted)
    entry["divergence"].append(divergence)
    entry["vorticity"].append(vorticity)
    entry["energy"].append(energy)
    entry["momentum"].append(
        float(np.linalg.norm(grid_momentum-particle_momentum))
    )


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
        pic_velocity=state.pic_velocity.numpy()
        resolution_metrics["mass"].append(grid_mass)
        roundtrip=state.roundtrip_error.numpy()
        resolution_metrics["roundtrip"].append(
            float(np.mean(np.sum(roundtrip*roundtrip,axis=-1)))
        )
        record_output(
            resolution_metrics["PIC"],
            pic_velocity,
            state.pic_momentum.numpy(),
            state,
        )
        for model_name,(encoder,model) in networks.items():
            particle_latent,edge_context=encoder(state)
            context=train.ModelContext(state,particle_latent,edge_context)
            output=model.forward(context)
            record_output(
                resolution_metrics[model_name],
                output["velocity"].numpy(),
                output["momentum"].numpy(),
                state,
            )
            del output,context,particle_latent,edge_context
        sample_id=sample_index+1
        if sample_id%LOG_INTERVAL==0 or sample_id==sample_count:
            print(
                f"dataset={dataset_name},sample={sample_id}/{sample_count},"
                f"grid={grid_len}x{grid_len}"
            )
    report_metrics(dataset_name,metrics,sample_count)


def mean(values):
    if not values:
        return float("nan")
    return float(np.mean(values,dtype=np.float64))


def report_entry(dataset_name,grid_len,model_name,entry):
    print(
        f"dataset={dataset_name},grid={grid_len},model={model_name},"
        f"E_weighted={mean(entry['weighted']):.8e},"
        f"E_unweighted={mean(entry['unweighted']):.8e},"
        f"E_divergence={mean(entry['divergence']):.8e},"
        f"E_vorticity={mean(entry['vorticity']):.8e},"
        f"E_energy={mean(entry['energy']):.8e},"
        f"momentum={mean(entry['momentum']):.8e}"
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
