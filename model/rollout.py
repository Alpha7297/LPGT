import csv
import json
import math
import os
import sys
import time

import numpy as np


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
WARP_CACHE_DIR=os.path.join(ROOT,"outputs","warp_cache")
os.environ.setdefault("WARP_CACHE_PATH",WARP_CACHE_DIR)

import warp as wp
from warp.optim.linear import CG,LinearOperator


if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
try:
    wp.config.kernel_cache_dir=WARP_CACHE_DIR
except AttributeError:
    pass

from random_points.generate import load_point_sets
from model import eval as eval_model
from model import model2,model3,model4,train
from model.kernel import GpuNeighborTables


DEVICE="cuda:0"
OUTPUT_DIR=os.path.join(ROOT,"outputs","model","rollout")
RESULT_PATH=os.path.join(OUTPUT_DIR,"results.json")
REPORT_PATH=os.path.join(OUTPUT_DIR,"report.md")
CSV_PATH=os.path.join(OUTPUT_DIR,"metrics.csv")
GRID_LEN=64
K_VALUES=tuple(range(1,11))
STEPS=100
DT=0.01
U0=1.0
RHO0=1.0
VISCOSITY=1.0e-3
POINT_SET_ID=0
MAX_CELL_PARTICLES=64
SEED=20260708
EPS=1.0e-12
MODEL_NAMES=(
    "model1_attention",
    "model2_pic",
    "model3_apic",
    "model4_polypic_hessian",
)


@wp.func
def periodic_wrap(value:float):
    return value-wp.floor(value)


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.func
def density_kernel_1d(value:float,radius:float):
    absolute=wp.abs(value)
    if absolute>=radius:
        return 0.0
    normalized=value/radius
    base=1.0-normalized*normalized
    return (15.0/16.0)*base*base/radius


@wp.kernel
def advect_particles_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array2d(dtype=float),
    dt:float,
    particle_count:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        point[0]=periodic_wrap(point[0]+dt*particle_velocity[particle,0])
        point[1]=periodic_wrap(point[1]+dt*particle_velocity[particle,1])
        particle_pos[particle]=point


@wp.kernel
def unpack_grid_output_kernel(
    grid_output:wp.array2d(dtype=float),
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    face_u_matrix:wp.array2d(dtype=float),
    face_v_matrix:wp.array2d(dtype=float),
    density:wp.array(dtype=float),
    grid_len:int,
    write_density:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    u_face=grid_id(x+1,y,grid_len)
    v_face=grid_id(x,y+1,grid_len)
    face_u[u_face]=grid_output[grid,0]
    face_v[v_face]=grid_output[grid,1]
    face_u_matrix[u_face,0]=grid_output[grid,0]
    face_v_matrix[v_face,0]=grid_output[grid,1]
    if write_density!=0:
        density[grid]=grid_output[grid,2]


@wp.kernel
def copy_face_to_matrix_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    face_u_matrix:wp.array2d(dtype=float),
    face_v_matrix:wp.array2d(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        face_u_matrix[grid,0]=face_u[grid]
        face_v_matrix[grid,0]=face_v[grid]


@wp.kernel
def build_grid_output_from_faces_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_output:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_output[grid,0]=face_u[grid_id(x+1,y,grid_len)]
    grid_output[grid,1]=face_v[grid_id(x,y+1,grid_len)]
    grid_output[grid,2]=density[grid]


@wp.kernel
def clear_scalar_kernel(value:wp.array(dtype=float)):
    value[0]=0.0


@wp.kernel
def compute_staggered_divergence_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    density:wp.array(dtype=float),
    rhs:wp.array(dtype=float),
    rhs_mean:wp.array(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    h=1.0/float(grid_len)
    divergence=(
        face_u[grid_id(x+1,y,grid_len)]-face_u[grid_id(x,y,grid_len)]+
        face_v[grid_id(x,y+1,grid_len)]-face_v[grid_id(x,y,grid_len)]
    )/h
    value=-rho0*divergence/dt
    rhs[grid]=value
    wp.atomic_add(rhs_mean,0,value/float(grid_len*grid_len))


@wp.kernel
def center_pressure_rhs_kernel(
    rhs:wp.array(dtype=float),
    rhs_mean:wp.array(dtype=float),
    anchor:int,
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        if grid==anchor:
            rhs[grid]=0.0
        else:
            rhs[grid]-=rhs_mean[0]


@wp.kernel
def pressure_matvec_kernel(
    x_in:wp.array(dtype=float),
    y_in:wp.array(dtype=float),
    z_out:wp.array(dtype=float),
    alpha:float,
    beta:float,
    grid_len:int,
    anchor:int,
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        if grid==anchor:
            value=x_in[grid]
        else:
            x=grid%grid_len
            y=grid//grid_len
            h=1.0/float(grid_len)
            inv_h2=1.0/(h*h)
            value=4.0*x_in[grid]
            left=grid_id(x-1,y,grid_len)
            right=grid_id(x+1,y,grid_len)
            down=grid_id(x,y-1,grid_len)
            up=grid_id(x,y+1,grid_len)
            if left!=anchor:
                value-=x_in[left]
            if right!=anchor:
                value-=x_in[right]
            if down!=anchor:
                value-=x_in[down]
            if up!=anchor:
                value-=x_in[up]
            value=value*inv_h2
        z_out[grid]=alpha*value+beta*y_in[grid]


@wp.kernel
def project_staggered_faces_kernel(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    pressure:wp.array(dtype=float),
    grid_len:int,
    rho0:float,
    dt:float,
):
    face=wp.tid()
    x=face%grid_len
    y=face//grid_len
    h=1.0/float(grid_len)
    left=grid_id(x-1,y,grid_len)
    right=grid_id(x,y,grid_len)
    down=grid_id(x,y-1,grid_len)
    up=grid_id(x,y,grid_len)
    face_u[face]=face_u[face]-dt*(pressure[right]-pressure[left])/(rho0*h)
    face_v[face]=face_v[face]-dt*(pressure[up]-pressure[down])/(rho0*h)


@wp.kernel
def density_weight_sum_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    weight_sum:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    radius:float,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        scaled_x=point[0]*float(grid_len)-0.5
        scaled_y=point[1]*float(grid_len)-0.5
        base_x=int(wp.floor(scaled_x))
        base_y=int(wp.floor(scaled_y))
        frac_x=scaled_x-float(base_x)
        frac_y=scaled_y-float(base_y)
        search=int(wp.ceil(radius))+1
        total=float(0.0)
        for oy in range(-search,search+1):
            wy=density_kernel_1d(frac_y-float(oy),radius)
            for ox in range(-search,search+1):
                wx=density_kernel_1d(frac_x-float(ox),radius)
                total+=wx*wy
        weight_sum[particle]=total


@wp.kernel
def density_scatter_kernel(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_mass:wp.array(dtype=float),
    weight_sum:wp.array(dtype=float),
    grid_mass:wp.array(dtype=float),
    particle_count:int,
    grid_len:int,
    radius:float,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        scaled_x=point[0]*float(grid_len)-0.5
        scaled_y=point[1]*float(grid_len)-0.5
        base_x=int(wp.floor(scaled_x))
        base_y=int(wp.floor(scaled_y))
        frac_x=scaled_x-float(base_x)
        frac_y=scaled_y-float(base_y)
        search=int(wp.ceil(radius))+1
        inverse_weight=1.0/wp.max(weight_sum[particle],1.0e-20)
        for oy in range(-search,search+1):
            wy=density_kernel_1d(frac_y-float(oy),radius)
            gy=base_y+oy
            for ox in range(-search,search+1):
                wx=density_kernel_1d(frac_x-float(ox),radius)
                weight=wx*wy
                if weight>0.0:
                    gx=base_x+ox
                    grid=grid_id(gx,gy,grid_len)
                    wp.atomic_add(
                        grid_mass,grid,
                        particle_mass[particle]*weight*inverse_weight
                    )


@wp.kernel
def density_normalize_kernel(
    grid_mass:wp.array(dtype=float),
    density:wp.array(dtype=float),
    grid_count:int,
):
    grid=wp.tid()
    if grid<grid_count:
        density[grid]=grid_mass[grid]*float(grid_count)


class DensityScatter:
    def __init__(self,device,particle_count,grid_count,grid_len,radius):
        self.device=wp.get_device(device)
        self.particle_count=int(particle_count)
        self.grid_count=int(grid_count)
        self.grid_len=int(grid_len)
        self.radius=float(radius)
        self.weight_sum=wp.empty(
            self.particle_count,dtype=float,device=self.device
        )
        self.grid_mass=wp.zeros(
            self.grid_count,dtype=float,device=self.device
        )

    def compute(self,particle_pos,particle_mass,density):
        self.grid_mass.zero_()
        wp.launch(
            density_weight_sum_kernel,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.weight_sum,self.particle_count,
                self.grid_len,self.radius,
            ],
            device=self.device,
        )
        wp.launch(
            density_scatter_kernel,
            dim=self.particle_count,
            inputs=[
                particle_pos,particle_mass,self.weight_sum,self.grid_mass,
                self.particle_count,self.grid_len,self.radius,
            ],
            device=self.device,
        )
        wp.launch(
            density_normalize_kernel,
            dim=self.grid_count,
            inputs=[self.grid_mass,density,self.grid_count],
            device=self.device,
        )


class PressureProjection:
    def __init__(self,device,grid_len):
        self.device=wp.get_device(device)
        self.grid_len=int(grid_len)
        self.grid_count=self.grid_len*self.grid_len
        self.anchor=self.grid_count-1
        self.pressure=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.rhs=wp.zeros(self.grid_count,dtype=float,device=self.device)
        self.rhs_mean=wp.zeros(1,dtype=float,device=self.device)
        self.operator=self.create_operator()
        self.solver=CG(
            self.operator,
            self.rhs,
            self.pressure,
            tol=1.0e-6,
            atol=1.0e-8,
            maxiter=1000,
            check_every=10,
            use_cuda_graph=False,
        )

    def create_operator(self):
        grid_len=self.grid_len
        grid_count=self.grid_count
        anchor=self.anchor
        device=self.device

        def matvec(x,y,z,alpha,beta):
            wp.launch(
                pressure_matvec_kernel,
                dim=grid_count,
                inputs=[x,y,z,alpha,beta,grid_len,anchor,grid_count],
                device=device,
            )

        return LinearOperator(
            shape=(grid_count,grid_count),
            dtype=wp.float32,
            device=self.device,
            matvec=matvec,
        )

    def project(self,face_u,face_v,density):
        wp.launch(
            clear_scalar_kernel,
            dim=1,
            inputs=[self.rhs_mean],
            device=self.device,
        )
        wp.launch(
            compute_staggered_divergence_kernel,
            dim=self.grid_count,
            inputs=[
                face_u,face_v,density,self.rhs,self.rhs_mean,self.grid_len,
                float(RHO0),float(DT),
            ],
            device=self.device,
        )
        wp.launch(
            center_pressure_rhs_kernel,
            dim=self.grid_count,
            inputs=[self.rhs,self.rhs_mean,self.anchor,self.grid_count],
            device=self.device,
        )
        self.pressure.zero_()
        self.solver()
        wp.launch(
            project_staggered_faces_kernel,
            dim=self.grid_count,
            inputs=[face_u,face_v,self.pressure,self.grid_len,float(RHO0),float(DT)],
            device=self.device,
        )


def exact_amplitude(k,time):
    return U0*math.exp(-8.0*math.pi*math.pi*VISCOSITY*float(k*k)*float(time))


def taylor_green_velocity(points,k,time):
    points=np.asarray(points,dtype=np.float64)
    factor=2.0*np.pi*float(k)
    amp=exact_amplitude(k,time)
    x=factor*points[...,0]
    y=factor*points[...,1]
    velocity=np.stack(
        (np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),
        axis=-1,
    )
    return (amp*velocity).astype(np.float32)


def taylor_green_faces(grid_len,k,time):
    coord=np.arange(grid_len,dtype=np.float64)/float(grid_len)
    center=(np.arange(grid_len,dtype=np.float64)+0.5)/float(grid_len)
    ux_x,ux_y=np.meshgrid(coord,center,indexing="xy")
    vy_x,vy_y=np.meshgrid(center,coord,indexing="xy")
    ux_points=np.stack((ux_x.reshape(-1),ux_y.reshape(-1)),axis=-1)
    vy_points=np.stack((vy_x.reshape(-1),vy_y.reshape(-1)),axis=-1)
    face_u=taylor_green_velocity(ux_points,k,time)[:,0]
    face_v=taylor_green_velocity(vy_points,k,time)[:,1]
    return face_u.astype(np.float32),face_v.astype(np.float32)


def taylor_green_grid_output(grid_len,k,time):
    face_u,face_v=taylor_green_faces(grid_len,k,time)
    density=np.full(grid_len*grid_len,RHO0,dtype=np.float32)
    return train.make_grid_target(face_u,face_v,density,grid_len)


def load_initial_points(grid_len):
    point_sets=load_point_sets(grid_len)
    set_id=min(int(POINT_SET_ID),point_sets.shape[0]-1)
    points=np.asarray(point_sets[set_id],dtype=np.float32).copy()
    return points,set_id


class RolloutState:
    def __init__(self,device,grid_len,k):
        self.device=wp.get_device(device)
        self.grid_len=int(grid_len)
        self.grid_count=self.grid_len*self.grid_len
        points,set_id=load_initial_points(self.grid_len)
        self.set_id=int(set_id)
        self.particle_count=int(points.shape[0])
        self.particle_pos=wp.array(points,dtype=wp.vec2,device=self.device)
        masses=np.full(
            self.particle_count,1.0/float(self.particle_count),dtype=np.float32
        )
        mass_feature=np.ones(self.particle_count,dtype=np.float32)
        self.particle_mass=wp.array(masses,dtype=float,device=self.device)
        self.particle_mass_feature=wp.array(
            mass_feature,dtype=float,device=self.device
        )
        self.particle_velocity=wp.zeros(
            (self.particle_count,2),dtype=float,device=self.device
        )
        self.affine=wp.zeros(
            (self.particle_count,2,2),dtype=float,device=self.device
        )
        self.hessian=wp.zeros(
            (self.particle_count,2,2,2),dtype=float,device=self.device
        )
        face_u,face_v=taylor_green_faces(self.grid_len,k,0.0)
        self.face_u=wp.array(face_u,dtype=float,device=self.device)
        self.face_v=wp.array(face_v,dtype=float,device=self.device)
        self.face_u_matrix=wp.array(
            face_u.reshape(-1,1),dtype=float,device=self.device
        )
        self.face_v_matrix=wp.array(
            face_v.reshape(-1,1),dtype=float,device=self.device
        )
        self.density=wp.empty(self.grid_count,dtype=float,device=self.device)
        self.density_scatter=DensityScatter(
            self.device,self.particle_count,self.grid_count,self.grid_len,
            model2.KERNEL_RADIUS,
        )
        self.pressure_projection=PressureProjection(self.device,self.grid_len)
        self.density_scatter.compute(
            self.particle_pos,self.particle_mass,self.density
        )
        self.neighbor_tables=GpuNeighborTables(
            self.device,self.particle_count,self.grid_count,self.grid_len,
            train.ATTENTION_RADIUS_H,train.P2G_MAX_CONTEXT,
            train.G2P_MAX_CONTEXT,MAX_CELL_PARTICLES,
        )

    def baseline_inputs(self):
        return {
            "device":self.device,
            "grid_len":self.grid_len,
            "grid_count":self.grid_count,
            "particle_count":self.particle_count,
            "particle_pos":self.particle_pos,
            "particle_mass":self.particle_mass,
            "face_u":self.face_u,
            "face_v":self.face_v,
            "density":self.density,
        }

    def set_particle_velocity(self,particle_velocity):
        self.particle_velocity=particle_velocity


def initialize_state_for_model(state,attention_model,module):
    inputs=state.baseline_inputs()
    if module is None:
        seed_velocity=model2.g2p_warp(inputs)
        state.set_particle_velocity(seed_velocity)
        _,g2p_neighbors=state.neighbor_tables.rebuild(state.particle_pos)
        particle_velocity=attention_model.g2p_with_neighbors_matrix_velocity(
            state.particle_pos,
            state.particle_velocity,
            state.particle_mass_feature,
            state.face_u_matrix,
            state.face_v_matrix,
            state.density,
            g2p_neighbors,
            state.particle_count,
            state.grid_count,
            state.grid_len,
            train.G2P_MAX_CONTEXT,
        )
        state.set_particle_velocity(particle_velocity)
    elif module is model2:
        particle_velocity=module.g2p_warp(inputs)
        state.set_particle_velocity(particle_velocity)
    elif module is model3:
        particle_velocity,affine=module.g2p_warp(inputs)
        state.set_particle_velocity(particle_velocity)
        state.affine=affine
    elif module is model4:
        particle_velocity,affine,hessian=module.g2p_warp(inputs)
        state.set_particle_velocity(particle_velocity)
        state.affine=affine
        state.hessian=hessian
    else:
        raise ValueError(f"Unknown baseline module {module}")


def unpack_grid_output(state,grid_output,write_density=True):
    wp.launch(
        unpack_grid_output_kernel,
        dim=state.grid_count,
        inputs=[
            grid_output,state.face_u,state.face_v,state.face_u_matrix,
            state.face_v_matrix,state.density,state.grid_len,
            int(1 if write_density else 0),
        ],
        device=state.device,
    )


def sync_face_matrices(state):
    wp.launch(
        copy_face_to_matrix_kernel,
        dim=state.grid_count,
        inputs=[
            state.face_u,state.face_v,state.face_u_matrix,state.face_v_matrix,
            state.grid_count,
        ],
        device=state.device,
    )


def make_projected_grid_output(state):
    grid_output=wp.empty((state.grid_count,3),dtype=float,device=state.device)
    wp.launch(
        build_grid_output_from_faces_kernel,
        dim=state.grid_count,
        inputs=[state.face_u,state.face_v,state.density,grid_output,state.grid_len],
        device=state.device,
    )
    return grid_output


def advect_particles(state,particle_velocity,dt):
    wp.launch(
        advect_particles_kernel,
        dim=state.particle_count,
        inputs=[
            state.particle_pos,particle_velocity,float(dt),state.particle_count,
        ],
        device=state.device,
    )


def attention_step(attention_model,state,dt):
    _,g2p_neighbors=state.neighbor_tables.rebuild(state.particle_pos)
    particle_velocity=attention_model.g2p_with_neighbors_matrix_velocity(
        state.particle_pos,
        state.particle_velocity,
        state.particle_mass_feature,
        state.face_u_matrix,
        state.face_v_matrix,
        state.density,
        g2p_neighbors,
        state.particle_count,
        state.grid_count,
        state.grid_len,
        train.G2P_MAX_CONTEXT,
    )
    advect_particles(state,particle_velocity,dt)
    state.particle_velocity=particle_velocity
    state.density_scatter.compute(
        state.particle_pos,state.particle_mass,state.density
    )
    p2g_neighbors,_=state.neighbor_tables.rebuild(state.particle_pos)
    grid_output=attention_model.p2g_with_neighbors_matrix_velocity(
        state.particle_pos,
        state.particle_velocity,
        state.particle_mass_feature,
        state.face_u_matrix,
        state.face_v_matrix,
        state.density,
        p2g_neighbors,
        state.particle_count,
        state.grid_count,
        state.grid_len,
        train.P2G_MAX_CONTEXT,
    )
    unpack_grid_output(state,grid_output,write_density=True)
    state.pressure_projection.project(state.face_u,state.face_v,state.density)
    sync_face_matrices(state)
    projected_grid=make_projected_grid_output(state)
    return projected_grid


def baseline_step(module,state,dt):
    inputs=state.baseline_inputs()
    if module is model2:
        particle_velocity=module.g2p_warp(inputs)
        advect_particles(state,particle_velocity,dt)
        state.particle_velocity=particle_velocity
        state.density_scatter.compute(
            state.particle_pos,state.particle_mass,state.density
        )
        face_u,face_v,grid_output=module.p2g_faces_warp(
            state.baseline_inputs(),state.particle_velocity
        )
        state.face_u=face_u
        state.face_v=face_v
        state.pressure_projection.project(state.face_u,state.face_v,state.density)
        sync_face_matrices(state)
        projected_grid=make_projected_grid_output(state)
    elif module is model3:
        particle_velocity,affine=module.g2p_warp(inputs)
        advect_particles(state,particle_velocity,dt)
        state.particle_velocity=particle_velocity
        state.affine=affine
        state.density_scatter.compute(
            state.particle_pos,state.particle_mass,state.density
        )
        face_u,face_v,grid_output=module.p2g_faces_warp(
            state.baseline_inputs(),state.particle_velocity,state.affine
        )
        state.face_u=face_u
        state.face_v=face_v
        state.pressure_projection.project(state.face_u,state.face_v,state.density)
        sync_face_matrices(state)
        projected_grid=make_projected_grid_output(state)
    elif module is model4:
        particle_velocity,affine,hessian=module.g2p_warp(inputs)
        advect_particles(state,particle_velocity,dt)
        state.particle_velocity=particle_velocity
        state.affine=affine
        state.hessian=hessian
        state.density_scatter.compute(
            state.particle_pos,state.particle_mass,state.density
        )
        face_u,face_v,grid_output=module.p2g_faces_warp(
            state.baseline_inputs(),state.particle_velocity,state.affine,state.hessian
        )
        state.face_u=face_u
        state.face_v=face_v
        state.pressure_projection.project(state.face_u,state.face_v,state.density)
        sync_face_matrices(state)
        projected_grid=make_projected_grid_output(state)
    else:
        raise ValueError(f"Unknown baseline module {module}")
    return projected_grid


def compute_metrics(model_name,k,step,time_value,grid_output,density,base_grid,exact_grid):
    velocity=np.asarray(grid_output.numpy(),dtype=np.float64)[:,:2]
    density_np=np.asarray(density.numpy(),dtype=np.float64)
    base=np.asarray(base_grid,dtype=np.float64)[:,:2]
    exact=np.asarray(exact_grid,dtype=np.float64)[:,:2]
    velocity_error=velocity-exact
    velocity_l2_abs=math.sqrt(float(np.mean(np.sum(velocity_error*velocity_error,axis=1))))
    exact_scale=math.sqrt(float(np.mean(np.sum(exact*exact,axis=1))))+EPS
    velocity_l2=velocity_l2_abs/exact_scale
    density_delta=density_np-float(RHO0)
    density_l2=math.sqrt(float(np.mean(density_delta*density_delta))/(RHO0*RHO0+EPS))
    numerator=float(np.sum(velocity*base,dtype=np.float64))
    denominator=float(np.sum(base*base,dtype=np.float64))+EPS
    amp=numerator/denominator
    exact_amp=exact_amplitude(k,time_value)
    residual_field=velocity-amp*base
    residual_denominator=float(np.sum((amp*base)*(amp*base),dtype=np.float64))+EPS
    residual=math.sqrt(float(np.sum(residual_field*residual_field,dtype=np.float64))/residual_denominator)
    amp_error=abs(amp-exact_amp)/(abs(exact_amp)+EPS)
    return {
        "model":model_name,
        "k":int(k),
        "step":int(step),
        "time":float(time_value),
        "velocity_l2":float(velocity_l2),
        "velocity_l2_abs":float(velocity_l2_abs),
        "density_l2":float(density_l2),
        "amp":float(amp),
        "exact_amp":float(exact_amp),
        "amp_error":float(amp_error),
        "residual":float(residual),
    }


def make_model_items(attention_model,model_names):
    available={
        "model1_attention":None,
        "model2_pic":model2,
        "model3_apic":model3,
        "model4_polypic_hessian":model4,
    }
    items=[]
    for name in model_names:
        if name not in available:
            raise ValueError(f"Unknown model {name}")
        items.append((name,available[name]))
    return items


def write_report(report,output_dir):
    lines=[
        "# Green Vortex Rollout",
        "",
        f"checkpoint: `{report['checkpoint_path']}`",
        f"checkpoint_epoch: `{report['checkpoint_epoch']}`",
        f"grid_len: `{report['grid_len']}`",
        f"steps: `{report['steps']}`",
        f"dt: `{report['dt']}`",
        f"u0: `{report['u0']}`",
        f"rho0: `{report['rho0']}`",
        f"nu: `{report['viscosity']}`",
        f"k_values: `{report['k_values']}`",
        f"density_kernel: `{model2.KERNEL_NAME}`,R/h={model2.KERNEL_RADIUS}",
        "",
        "| k | model | Lv | Lrho | amp | exact_amp | amp_error | residual |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["final_rows"]:
        lines.append(
            f"| {row['k']} | {row['model']} | {row['velocity_l2']:.6e} | "
            f"{row['density_l2']:.6e} | {row['amp']:.6e} | "
            f"{row['exact_amp']:.6e} | {row['amp_error']:.6e} | "
            f"{row['residual']:.6e} |"
        )
    path=os.path.join(output_dir,"report.md")
    with open(path,"w",encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def write_csv(rows,output_dir):
    path=os.path.join(output_dir,"metrics.csv")
    if not rows:
        return
    keys=list(rows[0].keys())
    with open(path,"w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(
    steps=STEPS,
    k_values=K_VALUES,
    grid_len=GRID_LEN,
    model_names=MODEL_NAMES,
    output_dir=OUTPUT_DIR,
    checkpoint_path=None,
    device=DEVICE,
):
    os.makedirs(output_dir,exist_ok=True)
    wp.init()
    if checkpoint_path is None:
        checkpoint_path=eval_model.find_attention_checkpoint()
    attention_model=train.create_model(device,np.random.default_rng(train.SEED+1))
    checkpoint_epoch=eval_model.load_attention_checkpoint(
        attention_model,checkpoint_path
    )
    model_items=make_model_items(attention_model,tuple(model_names))
    rows=[]
    final_rows=[]
    start=time.perf_counter()
    for k in tuple(k_values):
        base_grid=taylor_green_grid_output(int(grid_len),int(k),0.0)
        for model_name,module in model_items:
            state=RolloutState(device,int(grid_len),int(k))
            initialize_state_for_model(state,attention_model,module)
            initial_grid=taylor_green_grid_output(int(grid_len),int(k),0.0)
            grid_output=wp.array(initial_grid,dtype=float,device=state.device)
            rows.append(
                compute_metrics(
                    model_name,int(k),0,0.0,grid_output,state.density,
                    base_grid,initial_grid,
                )
            )
            for step in range(1,int(steps)+1):
                if module is None:
                    grid_output=attention_step(attention_model,state,DT)
                else:
                    grid_output=baseline_step(module,state,DT)
                time_value=float(step)*float(DT)
                exact_grid=taylor_green_grid_output(
                    int(grid_len),int(k),time_value
                )
                row=compute_metrics(
                    model_name,int(k),step,time_value,grid_output,state.density,
                    base_grid,exact_grid,
                )
                rows.append(row)
                if step==int(steps):
                    final_rows.append(row)
            print(f"rollout k={k},model={model_name},steps={steps}")
    report={
        "checkpoint_path":checkpoint_path,
        "checkpoint_epoch":checkpoint_epoch,
        "grid_len":int(grid_len),
        "steps":int(steps),
        "dt":float(DT),
        "u0":float(U0),
        "rho0":float(RHO0),
        "viscosity":float(VISCOSITY),
        "k_values":[int(item) for item in k_values],
        "models":list(model_names),
        "rows":rows,
        "final_rows":final_rows,
        "elapsed_seconds":time.perf_counter()-start,
    }
    with open(os.path.join(output_dir,"results.json"),"w",encoding="utf-8") as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
        file.write("\n")
    write_csv(rows,output_dir)
    write_report(report,output_dir)
    print(f"results={os.path.join(output_dir,'results.json')}")
    print(f"report={os.path.join(output_dir,'report.md')}")
    print(f"metrics={os.path.join(output_dir,'metrics.csv')}")
    return report


if __name__=="__main__":
    run()
