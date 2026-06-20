"""快速生成适用于周期 P2G 初始化的随机分层粒子点集。"""

import hashlib
import json
import os
import time

import numpy as np


OUTPUT_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),"outputs")
SET_COUNT=16
SEED=0
DTYPE=np.float32
MIN_DISTANCE_RATIO=0.7
JITTER_FRACTION=0.149
CONFIGURATIONS=(
    (256,"periodic_256x256x4.npy"),
    (64,"periodic_64x64x4.npy"),
)
ALGORITHM="bounded_periodic_jittered_lattice_v1"

_POINT_SET_CACHE={}


def create_base_lattice(subgrid_resolution):
    coordinate=(np.arange(subgrid_resolution,dtype=DTYPE)+0.5)
    x=np.tile(coordinate,subgrid_resolution)
    y=np.repeat(coordinate,subgrid_resolution)
    return np.stack((x,y),axis=-1)


def periodic_min_distance(points,subgrid_resolution):
    point_grid=points.reshape(subgrid_resolution,subgrid_resolution,2)
    minimum=np.inf
    for offset_y,offset_x in ((0,1),(1,0),(1,1),(1,-1)):
        neighbor=np.roll(point_grid,shift=(-offset_y,-offset_x),axis=(0,1))
        difference=neighbor-point_grid
        difference-=np.rint(difference)
        distance=np.sqrt(np.sum(difference.astype(np.float64)**2,axis=-1))
        minimum=min(minimum,float(np.min(distance)))
    return minimum


def validate_point_set(points,grid_resolution):
    subgrid_resolution=2*grid_resolution
    expected_count=subgrid_resolution*subgrid_resolution
    if points.shape!=(expected_count,2):
        raise ValueError(
            f"Expected shape ({expected_count},2),got {points.shape}"
        )
    if points.dtype!=DTYPE:
        raise ValueError(f"Expected dtype {DTYPE},got {points.dtype}")
    if not np.isfinite(points).all():
        raise ValueError("Point set contains non-finite values")
    if np.any(points<0.0) or np.any(points>=1.0):
        raise ValueError("Point set must lie in [0,1)^2")
    cell_x=np.floor(points[:,0]*grid_resolution).astype(np.int32)
    cell_y=np.floor(points[:,1]*grid_resolution).astype(np.int32)
    cell_id=cell_y*grid_resolution+cell_x
    occupancy=np.bincount(cell_id,minlength=grid_resolution*grid_resolution)
    if np.any(occupancy!=4):
        raise ValueError(
            f"Every {grid_resolution}x{grid_resolution} cell must contain 4 points"
        )
    minimum=periodic_min_distance(points,subgrid_resolution)
    required=MIN_DISTANCE_RATIO/subgrid_resolution
    tolerance=1.0e-7/subgrid_resolution
    if minimum+tolerance<required:
        raise ValueError(
            f"Periodic minimum distance {minimum} is smaller than {required}"
        )
    return minimum


def generate_point_sets(grid_resolution,set_count,seed,path):
    subgrid_resolution=2*grid_resolution
    point_count=subgrid_resolution*subgrid_resolution
    spacing=1.0/subgrid_resolution
    base=create_base_lattice(subgrid_resolution)
    rng=np.random.default_rng(seed)
    temporary_path=path+".tmp"
    if os.path.exists(temporary_path):
        os.remove(temporary_path)
    point_sets=np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=DTYPE,
        shape=(set_count,point_count,2),
    )
    minimum_distances=[]
    try:
        for set_id in range(set_count):
            jitter=rng.uniform(
                -JITTER_FRACTION,JITTER_FRACTION,size=(point_count,2)
            ).astype(DTYPE)
            points=(base+jitter)*spacing
            points=np.asarray(points,dtype=DTYPE)
            minimum=validate_point_set(points,grid_resolution)
            point_sets[set_id]=points
            minimum_distances.append(minimum)
        point_sets.flush()
        del point_sets
        point_sets=None
        os.replace(temporary_path,path)
    except BaseException:
        if point_sets is not None:
            del point_sets
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise
    return {
        "grid_resolution":grid_resolution,
        "subgrid_resolution":subgrid_resolution,
        "particles_per_cell":4,
        "point_count":point_count,
        "set_count":set_count,
        "seed":seed,
        "shape":[set_count,point_count,2],
        "dtype":"float32",
        "spacing":spacing,
        "required_periodic_min_distance":MIN_DISTANCE_RATIO/subgrid_resolution,
        "guaranteed_periodic_min_distance":(
            1.0-2.0*JITTER_FRACTION
        )/subgrid_resolution,
        "measured_periodic_min_distance":min(minimum_distances),
        "filename":os.path.basename(path),
    }


def file_sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as file:
        while True:
            block=file.read(1024*1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def generate_all():
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    start=time.perf_counter()
    seed_sequence=np.random.SeedSequence(SEED)
    child_sequences=seed_sequence.spawn(len(CONFIGURATIONS))
    metadata={
        "algorithm":ALGORITHM,
        "domain":"[0,1)^2 periodic",
        "set_count":SET_COUNT,
        "root_seed":SEED,
        "min_distance_ratio":MIN_DISTANCE_RATIO,
        "jitter_fraction":JITTER_FRACTION,
        "configurations":[],
    }
    for (grid_resolution,filename),child_sequence in zip(
        CONFIGURATIONS,child_sequences
    ):
        path=os.path.join(OUTPUT_DIR,filename)
        child_seed=int(child_sequence.generate_state(1,dtype=np.uint64)[0])
        information=generate_point_sets(
            grid_resolution,SET_COUNT,child_seed,path
        )
        information["sha256"]=file_sha256(path)
        metadata["configurations"].append(information)
        print(
            f"generated={filename},shape={tuple(information['shape'])},"
            f"min_distance={information['measured_periodic_min_distance']:.10e}"
        )
    metadata["elapsed_seconds"]=time.perf_counter()-start
    metadata_path=os.path.join(OUTPUT_DIR,"metadata.json")
    with open(metadata_path,"w",encoding="utf-8") as file:
        json.dump(metadata,file,ensure_ascii=False,indent=2)
        file.write("\n")
    print(f"metadata={metadata_path},elapsed={metadata['elapsed_seconds']:.3f}s")
    return metadata


def load_point_sets(grid_resolution,mmap_mode="r"):
    filename=dict(CONFIGURATIONS).get(grid_resolution)
    if filename is None:
        raise ValueError(f"Unsupported grid resolution {grid_resolution}")
    path=os.path.join(OUTPUT_DIR,filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path};run random_points/generate.py first"
        )
    cache_key=(grid_resolution,mmap_mode)
    if cache_key not in _POINT_SET_CACHE:
        _POINT_SET_CACHE[cache_key]=np.load(path,mmap_mode=mmap_mode)
    return _POINT_SET_CACHE[cache_key]


def phase1_sampler(rng,num_particles,min_distance,set_count,output_dir):
    del output_dir
    if num_particles==256*256*4:
        grid_resolution=256
    elif num_particles==64*64*4:
        grid_resolution=64
    else:
        raise ValueError(f"Unsupported particle count {num_particles}")
    point_sets=load_point_sets(grid_resolution)
    available=min(int(set_count),point_sets.shape[0])
    if available<=0:
        raise ValueError("set_count must be positive")
    guaranteed=(1.0-2.0*JITTER_FRACTION)/(2*grid_resolution)
    if min_distance>guaranteed+1.0e-12:
        raise ValueError(
            f"Requested min_distance {min_distance} exceeds generated guarantee {guaranteed}"
        )
    set_id=int(rng.integers(0,available))
    return point_sets[set_id]


if __name__=="__main__":
    generate_all()
