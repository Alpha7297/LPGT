import importlib.util
import os
import zipfile

import numpy as np
import warp as wp


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR=os.path.join(ROOT_DIR,"outputs","3D")
WARP_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","warp_cache")
OUTPUT_PATH=os.path.join(OUTPUT_DIR,"falling_block_particles.npz")
DEVICE="cuda:0"

GRID_LEN=100
GRID_HEI=100
GRID_DEP=100
GRID_SIZE=1.0
NUM_GRIDS=GRID_LEN*GRID_HEI*GRID_DEP

AIR=0
LIQUID=1
SOLID=2

FRAME_COUNT=1000
DT=0.1
SUBSTEP=10
SUBSTEP_DT=DT/SUBSTEP
MU=0.01
BETA=0.00
RHO0=1.0
MASS_EPS=1.0e-8
WEIGHT_EPS=1.0e-8
APIC_LAMBDA=1.0e-8
CG_TOL=1.0e-5
CG_ATOL=1.0e-8
CG_MAXITER=200
CG_CHECK_EVERY=20
GRAVITY=(0.0,-9.8,0.0)

PARTICLES_PER_AXIS=2
PARTICLE_JITTER=0.5
PARTICLE_MASS=RHO0*GRID_SIZE*GRID_SIZE*GRID_SIZE/(
    PARTICLES_PER_AXIS*PARTICLES_PER_AXIS*PARTICLES_PER_AXIS
)

FLUID_X_MIN=10
FLUID_X_MAX=70
FLUID_Y_MIN=30
FLUID_Y_MAX=80
FLUID_Z_MIN=10
FLUID_Z_MAX=70

BORDER_THICKNESS=3
MIN_X=float(BORDER_THICKNESS)*GRID_SIZE
MAX_X=float(GRID_LEN-BORDER_THICKNESS)*GRID_SIZE
MIN_Y=float(BORDER_THICKNESS)*GRID_SIZE
MAX_Y=float(GRID_HEI-BORDER_THICKNESS)*GRID_SIZE
MIN_Z=float(BORDER_THICKNESS)*GRID_SIZE
MAX_Z=float(GRID_DEP-BORDER_THICKNESS)*GRID_SIZE


os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)
os.makedirs(OUTPUT_DIR,exist_ok=True)


def load_kernels():
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)),"kernel.py")
    spec=importlib.util.spec_from_file_location("kernel3d",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernels=load_kernels()


def create_grid_positions():
    grid_x=np.tile(np.arange(GRID_LEN,dtype=np.float32),GRID_HEI*GRID_DEP)
    grid_y=np.tile(
        np.repeat(np.arange(GRID_HEI,dtype=np.float32),GRID_LEN),
        GRID_DEP,
    )
    grid_z=np.repeat(np.arange(GRID_DEP,dtype=np.float32),GRID_LEN*GRID_HEI)
    return np.stack(
        (
            (grid_x+0.5)*GRID_SIZE,
            (grid_y+0.5)*GRID_SIZE,
            (grid_z+0.5)*GRID_SIZE,
        ),
        axis=-1,
    ).astype(np.float32)


def create_grid_type():
    grid_type=np.full(NUM_GRIDS,AIR,dtype=np.int32)
    for z in range(GRID_DEP):
        for y in range(GRID_HEI):
            for x in range(GRID_LEN):
                if (
                    x<BORDER_THICKNESS
                    or x>=GRID_LEN-BORDER_THICKNESS
                    or y<BORDER_THICKNESS
                    or y>=GRID_HEI-BORDER_THICKNESS
                    or z<BORDER_THICKNESS
                    or z>=GRID_DEP-BORDER_THICKNESS
                ):
                    grid_type[(z*GRID_HEI+y)*GRID_LEN+x]=SOLID
    return grid_type


def create_particles():
    positions=[]
    step=GRID_SIZE/float(PARTICLES_PER_AXIS)
    for z in range(FLUID_Z_MIN,FLUID_Z_MAX):
        for y in range(FLUID_Y_MIN,FLUID_Y_MAX):
            for x in range(FLUID_X_MIN,FLUID_X_MAX):
                for pz in range(PARTICLES_PER_AXIS):
                    for py in range(PARTICLES_PER_AXIS):
                        for px in range(PARTICLES_PER_AXIS):
                            positions.append(
                                (
                                    (x+0.5+(px+0.5)*step/GRID_SIZE-PARTICLE_JITTER)*GRID_SIZE,
                                    (y+0.5+(py+0.5)*step/GRID_SIZE-PARTICLE_JITTER)*GRID_SIZE,
                                    (z+0.5+(pz+0.5)*step/GRID_SIZE-PARTICLE_JITTER)*GRID_SIZE,
                                )
                            )
    return np.asarray(positions,dtype=np.float32)


class Simulation:
    def __init__(self,device):
        self.device=wp.get_device(device)
        self.grid_pos=wp.array(create_grid_positions(),dtype=wp.vec3,device=self.device)
        self.base_grid_type=wp.array(create_grid_type(),dtype=int,device=self.device)
        self.grid_type=wp.array(create_grid_type(),dtype=int,device=self.device)
        positions=create_particles()
        self.num_particles=positions.shape[0]
        self.particle_pos=wp.array(positions,dtype=wp.vec3,device=self.device)
        self.particle_velocity=wp.zeros(
            self.num_particles,dtype=wp.vec3,device=self.device
        )
        self.particle_affine=wp.zeros(
            self.num_particles,dtype=wp.mat33,device=self.device
        )
        self.grid_idx=wp.empty(self.num_particles,dtype=int,device=self.device)
        self.particle_count=wp.zeros(NUM_GRIDS,dtype=int,device=self.device)
        self.grid_mass=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.grid_momentum=wp.zeros((NUM_GRIDS,3),dtype=float,device=self.device)
        self.grid_velocity=wp.zeros((NUM_GRIDS,3),dtype=float,device=self.device)
        self.old_grid_velocity=wp.zeros((NUM_GRIDS,3),dtype=float,device=self.device)
        self.grid_density=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.divergence=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.grid_pressure=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.pressure_rhs=wp.zeros(NUM_GRIDS,dtype=float,device=self.device)
        self.pressure_solver=kernels.create_pressure_cg(
            self.grid_pressure,self.pressure_rhs,self.grid_type,
            GRID_LEN,GRID_HEI,GRID_DEP,AIR,LIQUID,SOLID,NUM_GRIDS,
            CG_TOL,CG_ATOL,CG_MAXITER,CG_CHECK_EVERY,False,
        )
        self.gravity=wp.vec3(GRAVITY[0],GRAVITY[1],GRAVITY[2])
        self.update_grid_indices()

    def update_grid_indices(self):
        wp.launch(
            kernels.compute_grid_indices,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,GRID_SIZE,
                GRID_LEN,GRID_HEI,GRID_DEP,self.num_particles,
            ],
            device=self.device,
        )

    def classify(self):
        wp.copy(self.grid_type,self.base_grid_type)
        wp.launch(
            kernels.clear_particle_count,
            dim=NUM_GRIDS,
            inputs=[self.particle_count,NUM_GRIDS],
            device=self.device,
        )
        wp.launch(
            kernels.mark_particle_cells,
            dim=self.num_particles,
            inputs=[
                self.grid_idx,self.particle_count,
                self.num_particles,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.classify_grid,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.particle_count,AIR,LIQUID,SOLID,
                GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )

    def substep(self):
        self.classify()
        wp.launch(
            kernels.clear_transfer_grid,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_mass,self.grid_momentum,self.grid_velocity,
                self.grid_density,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.APIC_P2G,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.particle_velocity,self.particle_affine,
                self.grid_idx,self.grid_pos,self.grid_type,self.grid_mass,
                self.grid_momentum,PARTICLE_MASS,GRID_SIZE,
                GRID_LEN,GRID_HEI,GRID_DEP,SOLID,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.normalize_grid_velocity,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_mass,self.grid_momentum,
                self.grid_velocity,self.grid_density,GRID_SIZE,MASS_EPS,
                LIQUID,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.apply_gravity,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,self.gravity,SUBSTEP_DT,
                LIQUID,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.copy_grid_velocity,
            dim=NUM_GRIDS,
            inputs=[self.grid_velocity,self.old_grid_velocity,NUM_GRIDS],
            device=self.device,
        )
        wp.launch(
            kernels.apply_viscosity,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,self.old_grid_velocity,
                SUBSTEP_DT,MU,GRID_SIZE,LIQUID,
                GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.enforce_solid_boundary,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,AIR,LIQUID,SOLID,
                GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.compute_divergence,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,self.divergence,
                GRID_SIZE,LIQUID,GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.build_pressure_rhs,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_density,self.divergence,
                self.pressure_rhs,RHO0,SUBSTEP_DT,BETA,GRID_SIZE,
                LIQUID,NUM_GRIDS,
            ],
            device=self.device,
        )
        self.grid_pressure.zero_()
        self.pressure_solver()
        wp.launch(
            kernels.update_grid_velocity_pressure,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,self.grid_pressure,
                RHO0,SUBSTEP_DT,GRID_SIZE,AIR,LIQUID,
                GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.enforce_solid_boundary,
            dim=NUM_GRIDS,
            inputs=[
                self.grid_type,self.grid_velocity,AIR,LIQUID,SOLID,
                GRID_LEN,GRID_HEI,GRID_DEP,NUM_GRIDS,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.APIC_G2P,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.grid_idx,self.grid_pos,self.grid_type,
                self.grid_velocity,self.particle_velocity,self.particle_affine,
                GRID_SIZE,GRID_LEN,GRID_HEI,GRID_DEP,WEIGHT_EPS,
                APIC_LAMBDA,SOLID,self.num_particles,
            ],
            device=self.device,
        )
        wp.launch(
            kernels.update_particle_position,
            dim=self.num_particles,
            inputs=[
                self.particle_pos,self.particle_velocity,self.grid_idx,
                SUBSTEP_DT,GRID_SIZE,MIN_X,MAX_X,MIN_Y,MAX_Y,MIN_Z,MAX_Z,
                GRID_LEN,GRID_HEI,GRID_DEP,self.num_particles,
            ],
            device=self.device,
        )

    def frame(self):
        for _ in range(SUBSTEP):
            self.substep()
        return self.particle_pos.numpy()


def save_npz_stream(path,sim):
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_STORED) as archive:
        metadata={
            "frame_count":np.asarray([FRAME_COUNT],dtype=np.int32),
            "dt":np.asarray([DT],dtype=np.float32),
            "substep":np.asarray([SUBSTEP],dtype=np.int32),
            "substep_dt":np.asarray([SUBSTEP_DT],dtype=np.float32),
            "grid_shape":np.asarray([GRID_LEN,GRID_HEI,GRID_DEP],dtype=np.int32),
            "num_particles":np.asarray([sim.num_particles],dtype=np.int32),
        }
        for name,array in metadata.items():
            tmp=os.path.join(OUTPUT_DIR,f"_{name}.npy")
            np.save(tmp,array)
            archive.write(tmp,f"{name}.npy")
            os.remove(tmp)
        for frame in range(FRAME_COUNT):
            if frame==0:
                positions=sim.particle_pos.numpy()
            else:
                positions=sim.frame()
            tmp=os.path.join(OUTPUT_DIR,f"_particle_pos_{frame:04d}.npy")
            np.save(tmp,positions.astype(np.float32))
            archive.write(tmp,f"particle_pos_{frame:04d}.npy")
            os.remove(tmp)
            if frame%10==0 or frame+1==FRAME_COUNT:
                print(
                    f"frame={frame+1}/{FRAME_COUNT},particles={sim.num_particles}"
                )


def main():
    sim=Simulation(DEVICE)
    save_npz_stream(OUTPUT_PATH,sim)
    print(f"saved={OUTPUT_PATH}")


if __name__=="__main__":
    main()
