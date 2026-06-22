import json
import os


import numpy as np

import test
import train


DEVICE="cuda:0"
EVAL_SEED=2
COARSE_INTERVAL=500
FINE_INTERVAL=100
FINE_RADIUS=1000
STANDARD_SAMPLE_COUNT=512
SPLIT_SAMPLE_COUNT=480
FORMAL_SAMPLE_COUNT=128
TEST_GRID_RESOLUTIONS=(44,52,60,72)
SEEN_GRID_RESOLUTIONS=train.TRAIN_GRID_RESOLUTIONS
UNSEEN_GRID_RESOLUTIONS=(44,52,60)
MODEL_NAMES=("model1","model2")
OOD_HIGH_WAVE_VECTORS=train.build_wave_vector_set(17.0,20.0)
RESULT_PATH=os.path.join(train.OUTPUT_DIR,"eval_results.json")


def checkpoint_path(model_name,update):
    path=os.path.join(
        train.CHECKPOINT_DIR,f"{model_name}_{update}.npz"
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing checkpoint {path}")
    return path


def reference_groups(resolutions,sample_count,high_wave_vectors):
    if sample_count%len(resolutions)!=0:
        raise ValueError(
            "sample_count must be divisible by the resolution count"
        )
    rng=np.random.default_rng(EVAL_SEED)
    groups={
        resolution:{"positions":[],"particle":[],"target":[]}
        for resolution in resolutions
    }
    for sample_index in range(sample_count):
        resolution=resolutions[sample_index%len(resolutions)]
        _,positions=train.sample_initial_positions(rng,resolution)
        field=train.sample_fourier_field(rng,high_wave_vectors)
        groups[resolution]["positions"].append(positions)
        groups[resolution]["particle"].append(
            train.evaluate_fourier_field(positions,field)
        )
        groups[resolution]["target"].append(
            train.evaluate_fourier_field(
                train.GRID_POSITIONS[resolution],field
            )
        )
    return groups


def create_states(specifications):
    states={}
    for dataset_name,resolutions,sample_count,high_wave_vectors in specifications:
        groups=reference_groups(
            resolutions,sample_count,high_wave_vectors
        )
        for resolution in resolutions:
            group=groups[resolution]
            batch_size=len(group["positions"])
            state=train.StudentState(DEVICE,batch_size,resolution)
            state.build_reference(
                np.concatenate(group["positions"],axis=0),
                np.concatenate(group["particle"],axis=0),
                np.concatenate(group["target"],axis=0),
            )
            states[(dataset_name,resolution)]=state
            print(
                f"prepared={dataset_name},grid={resolution},"
                f"samples={batch_size}"
            )
    return states


def sample_weighted_errors(velocity,state):
    velocity=velocity.reshape(
        state.batch_size,state.grids_per_sample,2
    ).astype(np.float64)
    target=state.target_velocity.numpy().reshape(
        state.batch_size,state.grids_per_sample,2
    ).astype(np.float64)
    mass=state.grid_mass.numpy().reshape(
        state.batch_size,state.grids_per_sample
    ).astype(np.float64)
    squared=np.sum(((velocity-target)/train.U_REF)**2,axis=-1)
    return np.sum(mass*squared,axis=1)/(
        np.sum(mass,axis=1)+train.MASS_EPS
    )


def evaluate_model_curve(model_name,updates,states):
    encoder=train.FeatureEncoder(DEVICE,train.TRAIN_SEED+10)
    model=train.create_model(
        model_name,DEVICE,train.TRAIN_SEED+1000
    )
    curve={}
    for update in updates:
        test.load_checkpoint(
            checkpoint_path(model_name,update),encoder,model
        )
        dataset_errors={}
        for (dataset_name,_),state in states.items():
            particle_latent,edge_context=encoder(state)
            context=train.ModelContext(
                state,particle_latent,edge_context
            )
            output=model.forward(context)
            errors=sample_weighted_errors(
                output["velocity"].numpy(),state
            )
            dataset_errors.setdefault(dataset_name,[]).append(errors)
            del output,context,particle_latent,edge_context
        curve[str(update)]={
            dataset_name:float(np.mean(np.concatenate(errors)))
            for dataset_name,errors in dataset_errors.items()
        }
        values=",".join(
            f"{name}={value:.8e}"
            for name,value in curve[str(update)].items()
        )
        print(f"model={model_name},update={update},{values}")
    return curve


def best_update(curve,dataset_name):
    return min(
        (int(update) for update in curve),
        key=lambda update:curve[str(update)][dataset_name],
    )


def speed_and_structure_metrics(velocity,target,mass,resolution):
    squared=np.sum(((velocity-target)/train.U_REF)**2,axis=-1)
    weighted=np.sum(mass*squared,axis=1)/(
        np.sum(mass,axis=1)+train.MASS_EPS
    )
    unweighted=np.mean(squared,axis=1)
    velocity_field=velocity.reshape(-1,resolution,resolution,2)
    target_field=target.reshape(-1,resolution,resolution,2)
    scale=0.5*resolution
    du_dx=(
        np.roll(velocity_field,-1,axis=2)
        -np.roll(velocity_field,1,axis=2)
    )*scale
    du_dy=(
        np.roll(velocity_field,-1,axis=1)
        -np.roll(velocity_field,1,axis=1)
    )*scale
    target_du_dx=(
        np.roll(target_field,-1,axis=2)
        -np.roll(target_field,1,axis=2)
    )*scale
    target_du_dy=(
        np.roll(target_field,-1,axis=1)
        -np.roll(target_field,1,axis=1)
    )*scale
    divergence=du_dx[...,0]+du_dy[...,1]
    vorticity=du_dx[...,1]-du_dy[...,0]
    target_divergence=target_du_dx[...,0]+target_du_dy[...,1]
    target_vorticity=target_du_dx[...,1]-target_du_dy[...,0]
    flat_mass=mass
    divergence_squared=(
        (divergence-target_divergence).reshape(flat_mass.shape)
        /resolution
    )**2
    vorticity_squared=(
        (vorticity-target_vorticity).reshape(flat_mass.shape)
        /resolution
    )**2
    mass_sum=np.sum(flat_mass,axis=1)+train.MASS_EPS
    divergence_error=np.sum(
        flat_mass*divergence_squared,axis=1
    )/mass_sum
    vorticity_error=np.sum(
        flat_mass*vorticity_squared,axis=1
    )/mass_sum
    energy=0.5*np.sum(
        flat_mass*np.sum(velocity*velocity,axis=-1),axis=1
    )
    target_energy=0.5*np.sum(
        flat_mass*np.sum(target*target,axis=-1),axis=1
    )
    energy_error=np.abs(energy-target_energy)/(
        target_energy+train.MASS_EPS
    )
    return {
        "weighted":weighted,
        "unweighted":unweighted,
        "divergence":divergence_error,
        "vorticity":vorticity_error,
        "energy":energy_error,
    }


def output_metrics(velocity,momentum,state):
    resolution=state.grid_len
    batch_size=state.batch_size
    grids_per_sample=state.grids_per_sample
    velocity=velocity.reshape(
        batch_size,grids_per_sample,2
    ).astype(np.float64)
    target=state.target_velocity.numpy().reshape(
        batch_size,grids_per_sample,2
    ).astype(np.float64)
    mass=state.grid_mass.numpy().reshape(
        batch_size,grids_per_sample
    ).astype(np.float64)
    metrics=speed_and_structure_metrics(
        velocity,target,mass,resolution
    )
    particle_velocity=state.particle_vel.numpy().reshape(
        batch_size,state.particles_per_sample,2
    ).astype(np.float64)
    particle_momentum=state.mass*np.sum(
        particle_velocity,axis=1
    )
    grid_momentum=momentum.reshape(
        batch_size,grids_per_sample,2
    ).astype(np.float64)
    metrics["momentum"]=np.linalg.norm(
        np.sum(grid_momentum,axis=1)-particle_momentum,axis=1
    )
    return {
        name:float(np.mean(values)) for name,values in metrics.items()
    }


def formal_evaluation(best_updates):
    specifications=(
        (
            "IID",TEST_GRID_RESOLUTIONS,FORMAL_SAMPLE_COUNT,
            train.HIGH_WAVE_VECTORS,
        ),
        (
            "Fourier_OOD",TEST_GRID_RESOLUTIONS,FORMAL_SAMPLE_COUNT,
            OOD_HIGH_WAVE_VECTORS,
        ),
    )
    states=create_states(specifications)
    results={dataset_name:{} for dataset_name,_,_,_ in specifications}
    for (dataset_name,resolution),state in states.items():
        pic_metrics=output_metrics(
                state.pic_velocity.numpy(),
                state.pic_momentum.numpy(),state,
        )
        pic_metrics["improvement"]=0.0
        results[dataset_name][str(resolution)]={
            "PIC":pic_metrics
        }
    for model_name,update in best_updates.items():
        encoder=train.FeatureEncoder(DEVICE,train.TRAIN_SEED+10)
        model=train.create_model(
            model_name,DEVICE,train.TRAIN_SEED+1000
        )
        test.load_checkpoint(
            checkpoint_path(model_name,update),encoder,model
        )
        for (dataset_name,resolution),state in states.items():
            particle_latent,edge_context=encoder(state)
            context=train.ModelContext(
                state,particle_latent,edge_context
            )
            output=model.forward(context)
            velocity=output["velocity"].numpy()
            metrics=output_metrics(
                velocity,output["momentum"].numpy(),state,
            )
            pic_errors=sample_weighted_errors(
                state.pic_velocity.numpy(),state
            )
            model_errors=sample_weighted_errors(velocity,state)
            metrics["improvement"]=float(np.mean(
                (pic_errors-model_errors)/(pic_errors+train.MASS_EPS)
            ))
            results[dataset_name][str(resolution)][model_name]=metrics
            del output,context,particle_latent,edge_context
    return results


def main():
    standard_specifications=(
        (
            "IID",TEST_GRID_RESOLUTIONS,STANDARD_SAMPLE_COUNT,
            train.HIGH_WAVE_VECTORS,
        ),
        (
            "Fourier_OOD",TEST_GRID_RESOLUTIONS,STANDARD_SAMPLE_COUNT,
            OOD_HIGH_WAVE_VECTORS,
        ),
    )
    standard_states=create_states(standard_specifications)
    coarse_updates=list(range(COARSE_INTERVAL,train.MAX_UPDATES+1,COARSE_INTERVAL))
    coarse={
        model_name:evaluate_model_curve(
            model_name,coarse_updates,standard_states
        )
        for model_name in MODEL_NAMES
    }
    coarse_best={
        model_name:best_update(curve,"IID")
        for model_name,curve in coarse.items()
    }
    split_states=create_states(
        (
            (
                "seen",SEEN_GRID_RESOLUTIONS,SPLIT_SAMPLE_COUNT,
                train.HIGH_WAVE_VECTORS,
            ),
            (
                "unseen",UNSEEN_GRID_RESOLUTIONS,SPLIT_SAMPLE_COUNT,
                train.HIGH_WAVE_VECTORS,
            ),
        )
    )
    fine={}
    best_updates={}
    fine_states={**standard_states,**split_states}
    for model_name in MODEL_NAMES:
        start=max(FINE_INTERVAL,coarse_best[model_name]-FINE_RADIUS)
        stop=min(train.MAX_UPDATES,coarse_best[model_name]+FINE_RADIUS)
        fine_updates=list(range(start,stop+1,FINE_INTERVAL))
        fine[model_name]=evaluate_model_curve(
            model_name,fine_updates,fine_states
        )
        best_updates[model_name]=best_update(
            fine[model_name],"IID"
        )
    del fine_states,split_states,standard_states
    formal=formal_evaluation(best_updates)
    result={
        "settings":{
            "seed":EVAL_SEED,
            "coarse_interval":COARSE_INTERVAL,
            "fine_interval":FINE_INTERVAL,
            "fine_radius":FINE_RADIUS,
            "standard_sample_count":STANDARD_SAMPLE_COUNT,
            "split_sample_count":SPLIT_SAMPLE_COUNT,
            "formal_sample_count":FORMAL_SAMPLE_COUNT,
        },
        "coarse":coarse,
        "coarse_best":coarse_best,
        "fine":fine,
        "best_updates":best_updates,
        "formal":formal,
    }
    with open(RESULT_PATH,"w",encoding="utf-8") as file:
        json.dump(result,file,indent=2,sort_keys=True)
    print(f"saved={RESULT_PATH}")


if __name__=="__main__":
    main()
