import os
import re


import numpy as np

import train
from random_points.generate import load_point_sets


DEVICE="cuda:0"
TEST_SEED=2
TEST_SAMPLE_COUNT=128
LOG_INTERVAL=8
MODEL_NAMES=("model1","model2","model3")
CHECKPOINT_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),"checkpoints")
OOD_HIGH_WAVE_VECTORS=train.build_wave_vector_set(17.0,20.0)


class ElementStatistics:
    def __init__(self):
        self.count=0
        self.total=0.0
        self.square_total=0.0
        self.maximum_absolute=0.0
        self.saturated=0

    def add(self,values,saturation_threshold=None):
        values=np.asarray(values,dtype=np.float64)
        self.count+=values.size
        self.total+=float(np.sum(values,dtype=np.float64))
        self.square_total+=float(np.sum(values*values,dtype=np.float64))
        self.maximum_absolute=max(
            self.maximum_absolute,float(np.max(np.abs(values)))
        )
        if saturation_threshold is not None:
            self.saturated+=int(np.count_nonzero(np.abs(values)>saturation_threshold))

    def mean(self):
        return self.total/float(self.count)

    def standard_deviation(self):
        mean=self.mean()
        variance=max(self.square_total/float(self.count)-mean*mean,0.0)
        return float(np.sqrt(variance))

    def saturation_ratio(self):
        return self.saturated/float(self.count)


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
        raise FileNotFoundError(f"No checkpoint found for {model_name} in {CHECKPOINT_DIR}")
    _,filename=max(candidates)
    return os.path.join(CHECKPOINT_DIR,filename)


def load_checkpoint(path,encoder,model):
    parameters=encoder.parameters()+model.parameters()
    with np.load(path,allow_pickle=False) as checkpoint:
        expected_keys={f"parameter_{index}" for index in range(len(parameters))}
        available_keys={key for key in checkpoint.files if key.startswith("parameter_")}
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
        encoder=train.MLP(
            [train.FEATURE_DIM,32,32,train.LATENT_DIM],
            device,
            train.TRAIN_SEED+10,
        )
        model=train.create_model(model_name,device,train.TRAIN_SEED+1000)
        checkpoint_path=latest_checkpoint(model_name)
        update=load_checkpoint(checkpoint_path,encoder,model)
        networks[model_name]=(encoder,model)
        print(
            f"loaded={model_name},update={update},"
            f"checkpoint={checkpoint_path}"
        )
    return networks


def sample_fourier_field(rng,high_wave_vectors):
    low_ids=rng.choice(len(train.LOW_WAVE_VECTORS),size=4,replace=False)
    high_ids=rng.choice(len(high_wave_vectors),size=4,replace=False)
    wave_vectors=np.concatenate(
        (
            train.LOW_WAVE_VECTORS[low_ids],
            high_wave_vectors[high_ids],
        ),
        axis=0,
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
    raw_velocity,_=train.evaluate_fourier_field(
        train.TEACHER_GRID_POSITIONS,field
    )
    raw_rms=np.sqrt(
        np.mean(np.sum(raw_velocity.astype(np.float64)**2,axis=-1))
    )
    field["gamma"]=train.U_REF/(raw_rms+1.0e-8)
    return field


def prepare_sample(rng,student,point_sets,high_wave_vectors):
    set_id=int(rng.integers(0,min(train.BLUE_NOISE_SET_COUNT,point_sets.shape[0])))
    translation=rng.random(2).astype(np.float32)
    positions=np.mod(point_sets[set_id]+translation,1.0).astype(np.float32)
    field=sample_fourier_field(rng,high_wave_vectors)
    velocity,gradient=train.evaluate_fourier_field(positions,field)
    student.build_reference(positions,velocity,gradient)
    return set_id,velocity


def grid_errors(velocity,target_velocity,grid_mass):
    difference=(velocity-target_velocity)/train.U_REF
    squared=np.sum(difference*difference,axis=-1,dtype=np.float64)
    weighted=float(
        np.sum(grid_mass*squared,dtype=np.float64)
        /(np.sum(grid_mass,dtype=np.float64)+train.MASS_EPS)
    )
    unweighted=float(np.mean(squared,dtype=np.float64))
    return weighted,unweighted


def create_metrics():
    metrics={
        "mass":[],
        "pic_weighted":[],
        "pic_unweighted":[],
        "models":{},
    }
    for model_name in MODEL_NAMES:
        metrics["models"][model_name]={
            "weighted":[],
            "unweighted":[],
            "momentum":[],
            "set_weighted":{},
            "set_pic_weighted":{},
            "output":ElementStatistics(),
            "raw_total_correction":[],
            "projected_total_correction":[],
        }
    return metrics


def record_model_metrics(
    metrics,model_name,output,student,particle_velocity,set_id,pic_weighted
):
    model_metrics=metrics["models"][model_name]
    velocity=output["velocity"].numpy()
    momentum=output["momentum"].numpy()
    grid_mass=student.grid_mass.numpy()
    target_velocity=student.target_velocity.numpy()
    weighted,unweighted=grid_errors(velocity,target_velocity,grid_mass)
    particle_momentum=train.MASS*np.sum(
        particle_velocity,axis=0,dtype=np.float64
    )
    grid_momentum=np.sum(momentum,axis=0,dtype=np.float64)
    model_metrics["weighted"].append(weighted)
    model_metrics["unweighted"].append(unweighted)
    model_metrics["momentum"].append(
        float(np.linalg.norm(grid_momentum-particle_momentum))
    )
    model_metrics["set_weighted"].setdefault(set_id,[]).append(weighted)
    model_metrics["set_pic_weighted"].setdefault(set_id,[]).append(pic_weighted)
    if model_name in ("model1","model3"):
        normalized_affine=(
            train.STUDENT_GRID_SIZE/train.U_REF*output["affine"].numpy()
        )
        model_metrics["output"].add(normalized_affine,saturation_threshold=1.9)
    else:
        correction=output["correction"].numpy()
        raw_total=output["raw_total_correction"].numpy()[0]
        projected_total=np.sum(correction,axis=0,dtype=np.float64)
        model_metrics["output"].add(correction)
        model_metrics["raw_total_correction"].append(
            float(np.linalg.norm(raw_total))
        )
        model_metrics["projected_total_correction"].append(
            float(np.linalg.norm(projected_total))
        )


def evaluate_dataset(
    dataset_name,high_wave_vectors,networks,device,sample_count
):
    rng=np.random.default_rng(TEST_SEED)
    point_sets=load_point_sets(train.TEACHER_GRID_LEN)
    student=train.StudentState(device,1)
    metrics=create_metrics()
    for sample_id in range(1,sample_count+1):
        set_id,particle_velocity=prepare_sample(
            rng,student,point_sets,high_wave_vectors
        )
        grid_mass=student.grid_mass.numpy()
        pic_velocity=student.pic_velocity.numpy()
        target_velocity=student.target_velocity.numpy()
        pic_weighted,pic_unweighted=grid_errors(
            pic_velocity,target_velocity,grid_mass
        )
        metrics["mass"].append(grid_mass)
        metrics["pic_weighted"].append(pic_weighted)
        metrics["pic_unweighted"].append(pic_unweighted)
        for model_name,(encoder,model) in networks.items():
            particle_latent=encoder(student.particle_features)
            context=train.ModelContext(student,particle_latent)
            output=model.forward(context)
            record_model_metrics(
                metrics,
                model_name,
                output,
                student,
                particle_velocity,
                set_id,
                pic_weighted,
            )
            del output,context,particle_latent
        if sample_id%LOG_INTERVAL==0 or sample_id==sample_count:
            print(
                f"dataset={dataset_name},sample={sample_id}/{sample_count}"
            )
    report_metrics(dataset_name,metrics,sample_count)


def blue_noise_improvement_range(model_metrics):
    improvements=[]
    for set_id,weighted in model_metrics["set_weighted"].items():
        pic_weighted=model_metrics["set_pic_weighted"][set_id]
        improvements.append(
            1.0-np.mean(weighted)/(np.mean(pic_weighted)+train.MASS_EPS)
        )
    return min(improvements),max(improvements),len(improvements)


def report_metrics(dataset_name,metrics,sample_count):
    mass=np.concatenate(metrics["mass"])
    pic_weighted=float(np.mean(metrics["pic_weighted"]))
    pic_unweighted=float(np.mean(metrics["pic_unweighted"]))
    print(f"\nresult={dataset_name},samples={sample_count},seed={TEST_SEED}")
    print(
        f"coverage,m_min={np.min(mass):.8e},"
        f"m_1pct={np.percentile(mass,1.0):.8e}"
    )
    print(
        f"model=PIC,E_weighted={pic_weighted:.8e},"
        f"E_unweighted={pic_unweighted:.8e}"
    )
    for model_name in MODEL_NAMES:
        model_metrics=metrics["models"][model_name]
        weighted=float(np.mean(model_metrics["weighted"]))
        unweighted=float(np.mean(model_metrics["unweighted"]))
        improvement=1.0-weighted/(pic_weighted+train.MASS_EPS)
        momentum_mean=float(np.mean(model_metrics["momentum"]))
        momentum_max=float(np.max(model_metrics["momentum"]))
        set_min,set_max,set_count=blue_noise_improvement_range(model_metrics)
        print(
            f"model={model_name},E_weighted={weighted:.8e},"
            f"E_unweighted={unweighted:.8e},improvement={improvement:.6f},"
            f"momentum_mean={momentum_mean:.8e},momentum_max={momentum_max:.8e},"
            f"blue_noise_sets={set_count},set_improvement_min={set_min:.6f},"
            f"set_improvement_max={set_max:.6f}"
        )
        output_statistics=model_metrics["output"]
        if model_name in ("model1","model3"):
            print(
                f"model={model_name},normalized_affine_mean="
                f"{output_statistics.mean():.8e},normalized_affine_std="
                f"{output_statistics.standard_deviation():.8e},"
                f"normalized_affine_max_abs="
                f"{output_statistics.maximum_absolute:.8e},"
                f"tanh_saturation_ratio="
                f"{output_statistics.saturation_ratio():.8e}"
            )
        else:
            raw_total=model_metrics["raw_total_correction"]
            projected_total=model_metrics["projected_total_correction"]
            print(
                f"model={model_name},correction_mean="
                f"{output_statistics.mean():.8e},correction_std="
                f"{output_statistics.standard_deviation():.8e},"
                f"correction_max_abs={output_statistics.maximum_absolute:.8e},"
                f"raw_total_correction_mean={np.mean(raw_total):.8e},"
                f"projected_total_correction_mean="
                f"{np.mean(projected_total):.8e},"
                f"projected_total_correction_max="
                f"{np.max(projected_total):.8e}"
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
