import os


WARP_CACHE_PATH="outputs/warp_cache"
os.environ["WARP_CACHE_PATH"]=WARP_CACHE_PATH
os.makedirs(WARP_CACHE_PATH,exist_ok=True)


import numpy as np
import warp as wp
import kernels


NUM_PARTICLES=40000
GRID_LEN=100
GRID_HEI=100
GRID_SIZE=1.0/GRID_LEN
NUM_GRIDS=GRID_LEN*GRID_HEI
PARTICLES_PER_CELL=NUM_PARTICLES//NUM_GRIDS
RHO0=1.0
MASS=RHO0*GRID_SIZE*GRID_SIZE/PARTICLES_PER_CELL
BETA=0.05
U0=1.0
DT=0.01
MU=0.001
SUBSTEP=1
PI=3.141592653589793
RHO_EPS=1.0e-6
PRESSURE_ANCHOR=NUM_GRIDS-1
CG_TOL=1.0e-6
CG_ATOL=1.0e-8
CG_MAXITER=1000
CG_CHECK_EVERY=10
FRAMES=1000
OUTPUT_PATH="outputs/APIC.npz"
DEVICE="cuda:0"


particle_vel=None
particle_C=None
particle_pos=None
particle_vel_old=None
grid_idx=None
grid_rho=None
grid_velx=None
grid_vely=None
grid_velx_old=None
grid_vely_old=None
grid_weightx=None
grid_weighty=None
grid_pos=None
grid_pressure=None
grid_div_v=None
pressure_rhs=None
pressure_rhs_mean=None
rho_avg=None
pressure_solver=None


def velocity_exact(p):
    x=2.0*PI*p[...,0]
    y=2.0*PI*p[...,1]
    return U0*np.stack((np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),axis=-1)


def velocity_grad_exact(p):
    x=2.0*PI*p[...,0]
    y=2.0*PI*p[...,1]
    grad=np.empty(p.shape[:-1]+(2,2),dtype=np.float32)
    grad[...,0,0]=np.cos(x)*np.cos(y)
    grad[...,0,1]=-np.sin(x)*np.sin(y)
    grad[...,1,0]=np.sin(x)*np.sin(y)
    grad[...,1,1]=-np.cos(x)*np.cos(y)
    return U0*2.0*PI*grad


def pressure_exact(p):
    x=2.0*PI*p[...,0]
    y=2.0*PI*p[...,1]
    return -RHO0*U0*U0*0.25*(np.cos(2.0*x)+np.cos(2.0*y))


def init():
    global particle_vel,particle_C,particle_pos,particle_vel_old,grid_idx
    global grid_rho,grid_velx,grid_vely,grid_velx_old,grid_vely_old
    global grid_weightx,grid_weighty,grid_pos,grid_pressure,grid_div_v
    global pressure_rhs,pressure_rhs_mean,rho_avg,pressure_solver

    grid_x=np.tile(np.arange(GRID_LEN,dtype=np.float32),GRID_HEI)
    grid_y=np.repeat(np.arange(GRID_HEI,dtype=np.float32),GRID_LEN)
    grid_pos_np=np.stack(((grid_x+0.5)*GRID_SIZE,(grid_y+0.5)*GRID_SIZE),axis=-1).astype(np.float32)
    face_x=grid_pos_np+np.array([0.5*GRID_SIZE,0.0],dtype=np.float32)
    face_y=grid_pos_np+np.array([0.0,0.5*GRID_SIZE],dtype=np.float32)
    grid_velx_np=velocity_exact(face_x)[...,0].astype(np.float32)
    grid_vely_np=velocity_exact(face_y)[...,1].astype(np.float32)
    grid_pressure_np=pressure_exact(grid_pos_np).astype(np.float32)

    particle_id=np.arange(NUM_PARTICLES,dtype=np.int32)
    cell=particle_id//PARTICLES_PER_CELL
    sub=particle_id%PARTICLES_PER_CELL
    cx=cell%GRID_LEN
    cy=cell//GRID_LEN
    sx=sub%2
    sy=sub//2
    particle_pos_np=np.stack(
        (
            (cx+(sx+0.5)*0.5)*GRID_SIZE,
            (cy+(sy+0.5)*0.5)*GRID_SIZE,
        ),
        axis=-1,
    ).astype(np.float32)
    particle_vel_np=velocity_exact(particle_pos_np).astype(np.float32)
    particle_C_np=velocity_grad_exact(particle_pos_np).astype(np.float32)

    particle_vel=wp.array(particle_vel_np,dtype=wp.vec2,device=DEVICE)
    particle_C=wp.array(particle_C_np,dtype=wp.mat22,device=DEVICE)
    particle_pos=wp.array(particle_pos_np,dtype=wp.vec2,device=DEVICE)
    particle_vel_old=wp.array(particle_vel_np,dtype=wp.vec2,device=DEVICE)
    grid_idx=wp.array(cell.astype(np.int32),dtype=int,device=DEVICE)
    grid_rho=wp.full(NUM_GRIDS,value=RHO0,dtype=float,device=DEVICE)
    grid_velx=wp.array(grid_velx_np,dtype=float,device=DEVICE)
    grid_vely=wp.array(grid_vely_np,dtype=float,device=DEVICE)
    grid_velx_old=wp.array(grid_velx_np,dtype=float,device=DEVICE)
    grid_vely_old=wp.array(grid_vely_np,dtype=float,device=DEVICE)
    grid_weightx=wp.zeros(NUM_GRIDS,dtype=float,device=DEVICE)
    grid_weighty=wp.zeros(NUM_GRIDS,dtype=float,device=DEVICE)
    grid_pos=wp.array(grid_pos_np,dtype=wp.vec2,device=DEVICE)
    grid_pressure=wp.array(grid_pressure_np,dtype=float,device=DEVICE)
    grid_div_v=wp.zeros(NUM_GRIDS,dtype=float,device=DEVICE)
    pressure_rhs=wp.zeros(NUM_GRIDS,dtype=float,device=DEVICE)
    pressure_rhs_mean=wp.zeros(1,dtype=float,device=DEVICE)
    rho_avg=wp.full(1,value=RHO0,dtype=float,device=DEVICE)
    pressure_solver=kernels.create_pressure_cg(
        grid_pressure,
        pressure_rhs,
        GRID_LEN,
        GRID_HEI,
        NUM_GRIDS,
        PRESSURE_ANCHOR,
        CG_TOL,
        CG_ATOL,
        CG_MAXITER,
        CG_CHECK_EVERY,
        False,
    )


def simulation_substep(dt):
    wp.launch(
        kernels.clear_grid,
        dim=NUM_GRIDS,
        inputs=[grid_rho,grid_velx,grid_vely,grid_weightx,grid_weighty,NUM_GRIDS],
        device=DEVICE,
    )
    wp.launch(kernels.clear_scalar,dim=1,inputs=[rho_avg],device=DEVICE)
    wp.launch(
        kernels.P2G,
        dim=NUM_PARTICLES,
        inputs=[
            particle_pos,
            particle_vel,
            particle_C,
            grid_idx,
            grid_pos,
            grid_rho,
            grid_velx,
            grid_vely,
            grid_weightx,
            grid_weighty,
            MASS,
            GRID_SIZE,
            GRID_LEN,
            GRID_HEI,
            NUM_PARTICLES,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )
    wp.launch(
        kernels.normalize_grid,
        dim=NUM_GRIDS,
        inputs=[
            grid_rho,
            grid_velx,
            grid_vely,
            grid_velx_old,
            grid_vely_old,
            grid_weightx,
            grid_weighty,
            rho_avg,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )
    wp.launch(
        kernels.apply_viscosity,
        dim=NUM_GRIDS,
        inputs=[
            grid_velx,
            grid_vely,
            grid_velx_old,
            grid_vely_old,
            rho_avg,
            dt,
            MU,
            GRID_SIZE,
            RHO_EPS,
            GRID_LEN,
            GRID_HEI,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )
    wp.launch(
        kernels.compute_divergence,
        dim=NUM_GRIDS,
        inputs=[grid_velx,grid_vely,grid_div_v,GRID_SIZE,GRID_LEN,GRID_HEI,NUM_GRIDS],
        device=DEVICE,
    )
    wp.launch(kernels.clear_scalar,dim=1,inputs=[pressure_rhs_mean],device=DEVICE)
    wp.launch(
        kernels.build_pressure_rhs,
        dim=NUM_GRIDS,
        inputs=[
            grid_rho,
            grid_div_v,
            rho_avg,
            pressure_rhs,
            pressure_rhs_mean,
            dt,
            BETA,
            GRID_SIZE,
            RHO_EPS,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )
    wp.launch(
        kernels.center_pressure_rhs,
        dim=NUM_GRIDS,
        inputs=[pressure_rhs,pressure_rhs_mean,PRESSURE_ANCHOR,NUM_GRIDS],
        device=DEVICE,
    )
    pressure_solver()
    wp.launch(
        kernels.update_grid_velocity,
        dim=NUM_GRIDS,
        inputs=[
            grid_velx,
            grid_vely,
            grid_pressure,
            rho_avg,
            dt,
            GRID_SIZE,
            RHO_EPS,
            GRID_LEN,
            GRID_HEI,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )
    wp.launch(
        kernels.G2P,
        dim=NUM_PARTICLES,
        inputs=[
            particle_pos,
            particle_vel,
            particle_vel_old,
            particle_C,
            grid_idx,
            grid_pos,
            grid_velx,
            grid_vely,
            GRID_SIZE,
            GRID_LEN,
            GRID_HEI,
            NUM_PARTICLES,
            NUM_GRIDS,
        ],
        device=DEVICE,
    )


def update_particle_position(dt):
    wp.launch(
        kernels.update_pos,
        dim=NUM_PARTICLES,
        inputs=[particle_pos,particle_vel,grid_idx,dt,GRID_SIZE,GRID_LEN,GRID_HEI,NUM_PARTICLES],
        device=DEVICE,
    )


def save_particle_demo(path=OUTPUT_PATH,steps=FRAMES,substeps=SUBSTEP):
    os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
    init()
    particle_frames=np.empty((steps,NUM_PARTICLES,2),dtype=np.float32)
    for step in range(steps):
        dt=DT/SUBSTEP
        for _ in range(substeps):
            simulation_substep(dt)
            update_particle_position(dt)
        particle_frames[step]=particle_pos.numpy()
        if (step+1)%60==0 or step+1==steps:
            print(f"save frame {step+1}/{steps}")
    np.savez(path,particle_pos=particle_frames)
    return path


if __name__=="__main__":
    save_particle_demo()
