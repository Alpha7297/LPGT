import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone

import numpy as np
import warp as wp

from model import train


OUTPUT_DIR=train.GROUND_TRUTH_DIR
MANIFEST_PATH=train.GROUND_TRUTH_MANIFEST_PATH
RESOLUTIONS=train.TRAIN_RESOLUTIONS
SAMPLES_PER_RESOLUTION=1000
SEED=train.SEED+100000
SCHEMA_VERSION=1
SKIP_EXISTING=True
RESOLUTION_WORKERS=int(os.environ.get("GROUND_TRUTH_WORKERS",len(RESOLUTIONS)))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sample_seed(grid_len,sample_id):
    sequence=np.random.SeedSequence([int(SEED),int(grid_len),int(sample_id)])
    return int(sequence.generate_state(1,dtype=np.uint64)[0])


def resolution_dir(grid_len):
    return os.path.join(OUTPUT_DIR,f"N{int(grid_len):03d}")


def file_pattern(grid_len):
    return os.path.join(f"N{int(grid_len):03d}","sample_{sample_id:06d}.npz")


def sample_path(grid_len,sample_id):
    return os.path.join(
        resolution_dir(grid_len),f"sample_{int(sample_id):06d}.npz"
    )


def stack_wp_arrays(arrays):
    return np.stack(
        [array.numpy().astype(np.float32,copy=False) for array in arrays],
        axis=0,
    )


def save_npz(
    path,
    sample,
    teacher_face_u_steps,
    teacher_face_v_steps,
    teacher_grid_targets,
    sample_id,
    seed,
    elapsed,
):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    temporary_path=path+".tmp.npz"
    if os.path.exists(temporary_path):
        os.remove(temporary_path)
    arrays={
        "schema_version":np.asarray([SCHEMA_VERSION],dtype=np.int32),
        "sample_id":np.asarray([int(sample_id)],dtype=np.int32),
        "sample_seed":np.asarray([int(seed)],dtype=np.uint64),
        "generated_elapsed_seconds":np.asarray([float(elapsed)],dtype=np.float32),
        "rollout_steps":np.asarray([train.ROLLOUT_STEPS],dtype=np.int32),
        "dt":np.asarray([train.DT],dtype=np.float32),
        "teacher_scale":np.asarray([train.TEACHER_SCALE],dtype=np.int32),
        "grid_len":np.asarray([sample["grid_len"]],dtype=np.int32),
        "grid_count":np.asarray([sample["grid_count"]],dtype=np.int32),
        "particle_count":np.asarray([sample["particle_count"]],dtype=np.int32),
        "teacher_grid_len":np.asarray(
            [sample["teacher_grid_len"]],dtype=np.int32
        ),
        "teacher_grid_count":np.asarray(
            [sample["teacher_grid_count"]],dtype=np.int32
        ),
        "teacher_particle_count":np.asarray(
            [sample["teacher_particle_count"]],dtype=np.int32
        ),
        "set_id":np.asarray([sample["set_id"]],dtype=np.int32),
        "teacher_set_id":np.asarray([sample["teacher_set_id"]],dtype=np.int32),
        "translation":sample["translation"].astype(np.float32),
        "teacher_translation":sample["teacher_translation"].astype(np.float32),
        "kernel_name":np.asarray(sample["kernel_name"]),
        "kernel_radius":np.asarray([sample["kernel_radius"]],dtype=np.float32),
        "teacher_kernel_radius":np.asarray(
            [sample["teacher_kernel_radius"]],dtype=np.float32
        ),
        "kernel_kind":np.asarray([sample["kernel_kind"]],dtype=np.int32),
        "points":sample["points"].astype(np.float32),
        "teacher_points":sample["teacher_points"].astype(np.float32),
        "masses":sample["masses"].astype(np.float32),
        "mass_feature":sample["mass_feature"].astype(np.float32),
        "teacher_masses":sample["teacher_masses"].astype(np.float32),
        "teacher_mass_feature":sample["teacher_mass_feature"].astype(np.float32),
        "face_u0":sample["face_u"].astype(np.float32),
        "face_v0":sample["face_v"].astype(np.float32),
        "teacher_face_u0":sample["teacher_face_u"].astype(np.float32),
        "teacher_face_v0":sample["teacher_face_v"].astype(np.float32),
        "density0":sample["density"].astype(np.float32),
        "teacher_density0":sample["teacher_density"].astype(np.float32),
        "field_modes":sample["field_modes"].astype(np.float32),
        "field_amplitude":sample["field_amplitude"].astype(np.float32),
        "field_phase":sample["field_phase"].astype(np.float32),
        "field_uniform":sample["field_uniform"].astype(np.float32),
        "field_scale":sample["field_scale"].astype(np.float32),
        "teacher_face_u_steps":stack_wp_arrays(teacher_face_u_steps),
        "teacher_face_v_steps":stack_wp_arrays(teacher_face_v_steps),
        "teacher_grid_targets":stack_wp_arrays(teacher_grid_targets),
    }
    try:
        np.savez_compressed(temporary_path,**arrays)
        os.replace(temporary_path,path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def make_manifest(start_time,elapsed):
    return {
        "schema_version":SCHEMA_VERSION,
        "created_at":start_time,
        "updated_at":utc_now(),
        "elapsed_seconds":elapsed,
        "output_dir":OUTPUT_DIR,
        "samples_per_resolution":SAMPLES_PER_RESOLUTION,
        "resolution_workers":RESOLUTION_WORKERS,
        "seed":SEED,
        "train_resolutions":[int(item) for item in RESOLUTIONS],
        "resolutions":[
            {
                "grid_len":int(grid_len),
                "teacher_grid_len":int(grid_len)*train.TEACHER_SCALE,
                "sample_count":int(SAMPLES_PER_RESOLUTION),
                "file_pattern":file_pattern(grid_len),
            }
            for grid_len in RESOLUTIONS
        ],
        "teacher":{
            "method":"APIC+staggered grid+CG pressure projection",
            "teacher_scale":train.TEACHER_SCALE,
            "rollout_steps":train.ROLLOUT_STEPS,
            "dt":train.DT,
            "rho0":train.RHO0,
            "apic_fit_lambda":1.0e-6,
            "pressure_cg_tol":train.PRESSURE_CG_TOL,
            "pressure_cg_atol":train.PRESSURE_CG_ATOL,
            "pressure_cg_maxiter":train.PRESSURE_CG_MAXITER,
        },
        "student_initial_state":{
            "particles_per_cell":4,
            "total_mass":1.0,
            "mass_distribution":{
                "type":"truncated_normal",
                "mean":train.MASS_MEAN,
                "std":train.MASS_STD,
                "min":train.MASS_MIN,
                "max":train.MASS_MAX,
            },
        },
        "velocity_field":{
            "low_fourier_modes":train.FOURIER_MODE_COUNT_LOW,
            "high_fourier_modes":train.FOURIER_MODE_COUNT_HIGH,
            "uniform_velocity_amplitude":train.UNIFORM_VELOCITY_AMPLITUDE,
            "normalization_grid":train.FOURIER_NORMALIZATION_GRID,
        },
        "kernels":[
            {
                "name":name,
                "student_radius_h":radius,
                "teacher_radius_h":radius*train.TEACHER_SCALE,
            }
            for name,radius in train.DENSITY_KERNELS
        ],
        "npz_fields":[
            "student initial points/masses/velocity-grid/density",
            "teacher initial points/masses/velocity-grid/density",
            "Fourier velocity field parameters",
            "teacher_face_u_steps and teacher_face_v_steps for t=0..5",
            "teacher_grid_targets restricted to student grid for t=0..5",
        ],
    }


def generate_sample(grid_len,sample_id,device):
    seed=sample_seed(grid_len,sample_id)
    rng=np.random.default_rng(seed)
    sample=train.create_rollout_sample(rng,int(grid_len))
    start=time.perf_counter()
    warp_sample=train.to_warp_rollout_sample(sample,device)
    teacher_face_u_steps,teacher_face_v_steps,teacher_grid_targets=(
        train.compute_teacher_states(warp_sample,device,train.ROLLOUT_STEPS)
    )
    elapsed=time.perf_counter()-start
    path=sample_path(grid_len,sample_id)
    save_npz(
        path,sample,teacher_face_u_steps,teacher_face_v_steps,
        teacher_grid_targets,sample_id,seed,elapsed
    )
    return {
        "path":path,
        "elapsed":elapsed,
        "grid_len":sample["grid_len"],
        "teacher_grid_len":sample["teacher_grid_len"],
        "sample_id":int(sample_id),
        "kernel_name":sample["kernel_name"],
        "kernel_radius":sample["kernel_radius"],
    }


def generate_resolution(grid_len,device=train.DEVICE):
    wp.init()
    grid_len=int(grid_len)
    os.makedirs(resolution_dir(grid_len),exist_ok=True)
    generated=0
    skipped=0
    start=time.perf_counter()
    for sample_id in range(int(SAMPLES_PER_RESOLUTION)):
        path=sample_path(grid_len,sample_id)
        if SKIP_EXISTING and os.path.exists(path):
            skipped+=1
            continue
        info=generate_sample(grid_len,sample_id,device)
        generated+=1
        print(
            f"generated={info['path']},N={info['grid_len']},"
            f"Nt={info['teacher_grid_len']},sample={info['sample_id']},"
            f"kernel={info['kernel_name']}_R{info['kernel_radius']:.1f},"
            f"elapsed={info['elapsed']:.1f}s",
            flush=True,
        )
    return {
        "grid_len":grid_len,
        "generated":generated,
        "skipped":skipped,
        "elapsed":time.perf_counter()-start,
    }


def generate_parallel(device=train.DEVICE):
    worker_count=max(1,min(int(RESOLUTION_WORKERS),len(RESOLUTIONS)))
    print(f"resolution_workers={worker_count},device={device}",flush=True)
    if worker_count==1:
        return [generate_resolution(grid_len,device) for grid_len in RESOLUTIONS]
    context=mp.get_context("spawn")
    summaries=[]
    with ProcessPoolExecutor(max_workers=worker_count,mp_context=context) as executor:
        futures=[
            executor.submit(generate_resolution,int(grid_len),device)
            for grid_len in RESOLUTIONS
        ]
        for future in as_completed(futures):
            summary=future.result()
            summaries.append(summary)
            print(
                f"finished N={summary['grid_len']},"
                f"generated={summary['generated']},"
                f"skipped={summary['skipped']},"
                f"elapsed={summary['elapsed']:.1f}s",
                flush=True,
            )
    summaries.sort(key=lambda item:item["grid_len"])
    return summaries


def generate(device=train.DEVICE):
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    start_time=utc_now()
    start=time.perf_counter()
    summaries=generate_parallel(device)
    manifest=make_manifest(start_time,time.perf_counter()-start)
    manifest["resolution_summaries"]=summaries
    with open(MANIFEST_PATH,"w",encoding="utf-8") as file:
        json.dump(manifest,file,ensure_ascii=False,indent=2)
        file.write("\n")
    print(f"manifest={MANIFEST_PATH}")
    return manifest


if __name__=="__main__":
    generate()
