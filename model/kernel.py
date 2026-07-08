import os
import sys

import numpy as np
import warp as wp


CURRENT_DIR=os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0,CURRENT_DIR)

import NN


@wp.func
def periodic_delta(a:float,b:float):
    value=a-b
    return value-wp.floor(value+0.5)


@wp.func
def grid_id(x:int,y:int,grid_len:int):
    return (y%grid_len)*grid_len+(x%grid_len)


@wp.kernel
def clear_neighbor_indices(
    neighbor_indices:wp.array2d(dtype=int),
    max_context:int,
):
    tid=wp.tid()
    row=tid//max_context
    col=tid-row*max_context
    neighbor_indices[row,col]=-1


@wp.kernel
def build_particle_cell_table(
    particle_pos:wp.array(dtype=wp.vec2),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    cell_overflow:wp.array(dtype=int),
    particle_count:int,
    grid_len:int,
    max_cell_particles:int,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        x=int(wp.floor(point[0]*float(grid_len)))%grid_len
        y=int(wp.floor(point[1]*float(grid_len)))%grid_len
        cell=grid_id(x,y,grid_len)
        slot=wp.atomic_add(cell_counts,cell,1)
        if slot<max_cell_particles:
            cell_particles[cell,slot]=particle
        else:
            wp.atomic_add(cell_overflow,0,1)


@wp.kernel
def build_p2g_neighbor_indices_gpu(
    particle_pos:wp.array(dtype=wp.vec2),
    cell_counts:wp.array(dtype=int),
    cell_particles:wp.array2d(dtype=int),
    neighbor_indices:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    radius_h:float,
    max_cell_particles:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    h=1.0/float(grid_len)
    center_x=(float(x)+0.5)*h
    center_y=(float(y)+0.5)*h
    search=int(wp.ceil(radius_h))+1
    radius2=radius_h*radius_h
    count=int(0)
    for oy in range(-search,search+1):
        cy=(y+oy)%grid_len
        for ox in range(-search,search+1):
            cx=(x+ox)%grid_len
            cell=grid_id(cx,cy,grid_len)
            cell_count=cell_counts[cell]
            if cell_count>max_cell_particles:
                cell_count=max_cell_particles
            for slot in range(max_cell_particles):
                if slot<cell_count:
                    particle=cell_particles[cell,slot]
                    point=particle_pos[particle]
                    dx=periodic_delta(point[0],center_x)/h
                    dy=periodic_delta(point[1],center_y)/h
                    if dx*dx+dy*dy<radius2:
                        if count<max_context:
                            neighbor_indices[grid,count]=particle
                        count+=1


@wp.kernel
def build_g2p_neighbor_indices_gpu(
    particle_pos:wp.array(dtype=wp.vec2),
    neighbor_indices:wp.array2d(dtype=int),
    particle_count:int,
    grid_len:int,
    max_context:int,
    radius_h:float,
):
    particle=wp.tid()
    if particle<particle_count:
        point=particle_pos[particle]
        h=1.0/float(grid_len)
        base_x=int(wp.floor(point[0]*float(grid_len)))%grid_len
        base_y=int(wp.floor(point[1]*float(grid_len)))%grid_len
        search=int(wp.ceil(radius_h))+1
        radius2=radius_h*radius_h
        count=int(0)
        for oy in range(-search,search+1):
            gy=(base_y+oy)%grid_len
            center_y=(float(gy)+0.5)*h
            for ox in range(-search,search+1):
                gx=(base_x+ox)%grid_len
                center_x=(float(gx)+0.5)*h
                dx=periodic_delta(center_x,point[0])/h
                dy=periodic_delta(center_y,point[1])/h
                if dx*dx+dy*dy<radius2:
                    if count<max_context:
                        neighbor_indices[particle,count]=grid_id(gx,gy,grid_len)
                    count+=1


@wp.kernel
def build_particle_features(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array(dtype=wp.vec2),
    particle_mass_feature:wp.array(dtype=float),
    particle_features:wp.array2d(dtype=float),
    grid_len:int,
):
    particle=wp.tid()
    h=1.0/float(grid_len)
    x=particle_pos[particle][0]
    y=particle_pos[particle][1]
    cell_x=int(wp.floor(x*float(grid_len)))
    cell_y=int(wp.floor(y*float(grid_len)))
    center_x=(float(cell_x)+0.5)*h
    center_y=(float(cell_y)+0.5)*h
    particle_features[particle,0]=periodic_delta(x,center_x)/h
    particle_features[particle,1]=periodic_delta(y,center_y)/h
    particle_features[particle,2]=particle_velocity[particle][0]
    particle_features[particle,3]=particle_velocity[particle][1]
    particle_features[particle,4]=particle_mass_feature[particle]


@wp.kernel
def build_particle_features_matrix_velocity(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_velocity:wp.array2d(dtype=float),
    particle_mass_feature:wp.array(dtype=float),
    particle_features:wp.array2d(dtype=float),
    grid_len:int,
):
    particle=wp.tid()
    h=1.0/float(grid_len)
    x=particle_pos[particle][0]
    y=particle_pos[particle][1]
    cell_x=int(wp.floor(x*float(grid_len)))
    cell_y=int(wp.floor(y*float(grid_len)))
    center_x=(float(cell_x)+0.5)*h
    center_y=(float(cell_y)+0.5)*h
    particle_features[particle,0]=periodic_delta(x,center_x)/h
    particle_features[particle,1]=periodic_delta(y,center_y)/h
    particle_features[particle,2]=particle_velocity[particle,0]
    particle_features[particle,3]=particle_velocity[particle,1]
    particle_features[particle,4]=particle_mass_feature[particle]


@wp.kernel
def build_grid_features(
    face_u:wp.array2d(dtype=float),
    face_v:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_features[grid,0]=face_u[grid_id(x,y,grid_len),0]
    grid_features[grid,1]=face_u[grid_id(x+1,y,grid_len),0]
    grid_features[grid,2]=face_v[grid_id(x,y,grid_len),0]
    grid_features[grid,3]=face_v[grid_id(x,y+1,grid_len),0]
    grid_features[grid,4]=grid_density[grid]


@wp.kernel
def build_p2g_edges(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    particle_count:int,
    grid_len:int,
    max_context:int,
    radius_h:float,
    latent_dim:int,
):
    tid=wp.tid()
    grid=tid//max_context
    slot=tid-grid*max_context
    x=grid%grid_len
    y=grid//grid_len
    h=1.0/float(grid_len)
    center=wp.vec2((float(x)+0.5)*h,(float(y)+0.5)*h)
    found=int(0)
    chosen=int(-1)
    for particle in range(particle_count):
        dx=periodic_delta(particle_pos[particle][0],center[0])/h
        dy=periodic_delta(particle_pos[particle][1],center[1])/h
        distance=wp.sqrt(dx*dx+dy*dy)
        if distance<radius_h:
            if found==slot:
                chosen=particle
            found+=1
    edge=grid*max_context+slot
    if chosen>=0:
        mask[grid,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=particle_latent[chosen,k]
        edge_features[edge,latent_dim]=periodic_delta(particle_pos[chosen][0],center[0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(particle_pos[chosen][1],center[1])/h
    else:
        mask[grid,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def build_g2p_edges(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_latent:wp.array2d(dtype=float),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    particle_count:int,
    grid_len:int,
    max_context:int,
    radius_h:float,
    latent_dim:int,
):
    tid=wp.tid()
    particle=tid//max_context
    slot=tid-particle*max_context
    h=1.0/float(grid_len)
    found=int(0)
    chosen=int(-1)
    for grid in range(grid_len*grid_len):
        x=grid%grid_len
        y=grid//grid_len
        center_x=(float(x)+0.5)*h
        center_y=(float(y)+0.5)*h
        dx=periodic_delta(center_x,particle_pos[particle][0])/h
        dy=periodic_delta(center_y,particle_pos[particle][1])/h
        distance=wp.sqrt(dx*dx+dy*dy)
        if distance<radius_h:
            if found==slot:
                chosen=grid
            found+=1
    edge=particle*max_context+slot
    if chosen>=0:
        mask[particle,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=grid_latent[chosen,k]
        x=chosen%grid_len
        y=chosen//grid_len
        center_x=(float(x)+0.5)*h
        center_y=(float(y)+0.5)*h
        edge_features[edge,latent_dim]=periodic_delta(center_x,particle_pos[particle][0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(center_y,particle_pos[particle][1])/h
    else:
        mask[particle,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def build_p2g_edges_from_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    neighbor_indices:wp.array2d(dtype=int),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    latent_dim:int,
):
    tid=wp.tid()
    grid=tid//max_context
    slot=tid-grid*max_context
    particle=neighbor_indices[grid,slot]
    edge=grid*max_context+slot
    if particle>=0:
        x=grid%grid_len
        y=grid//grid_len
        h=1.0/float(grid_len)
        center=wp.vec2((float(x)+0.5)*h,(float(y)+0.5)*h)
        mask[grid,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=particle_latent[particle,k]
        edge_features[edge,latent_dim]=periodic_delta(particle_pos[particle][0],center[0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(particle_pos[particle][1],center[1])/h
    else:
        mask[grid,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def build_g2p_edges_from_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_latent:wp.array2d(dtype=float),
    neighbor_indices:wp.array2d(dtype=int),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    latent_dim:int,
):
    tid=wp.tid()
    particle=tid//max_context
    slot=tid-particle*max_context
    grid=neighbor_indices[particle,slot]
    edge=particle*max_context+slot
    if grid>=0:
        x=grid%grid_len
        y=grid//grid_len
        h=1.0/float(grid_len)
        center_x=(float(x)+0.5)*h
        center_y=(float(y)+0.5)*h
        mask[particle,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=grid_latent[grid,k]
        edge_features[edge,latent_dim]=periodic_delta(center_x,particle_pos[particle][0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(center_y,particle_pos[particle][1])/h
    else:
        mask[particle,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def build_grid_features_batched(
    face_u:wp.array2d(dtype=float),
    face_v:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    grid_len:int,
    grid_count_per_sample:int,
):
    grid=wp.tid()
    local_grid=grid%grid_count_per_sample
    sample_base=grid-local_grid
    x=local_grid%grid_len
    y=local_grid//grid_len
    grid_features[grid,0]=face_u[sample_base+grid_id(x,y,grid_len),0]
    grid_features[grid,1]=face_u[sample_base+grid_id(x+1,y,grid_len),0]
    grid_features[grid,2]=face_v[sample_base+grid_id(x,y,grid_len),0]
    grid_features[grid,3]=face_v[sample_base+grid_id(x,y+1,grid_len),0]
    grid_features[grid,4]=grid_density[grid]


@wp.kernel
def build_p2g_edges_from_indices_batched(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    neighbor_indices:wp.array2d(dtype=int),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    latent_dim:int,
    grid_count_per_sample:int,
):
    tid=wp.tid()
    grid=tid//max_context
    slot=tid-grid*max_context
    particle=neighbor_indices[grid,slot]
    edge=grid*max_context+slot
    if particle>=0:
        local_grid=grid%grid_count_per_sample
        x=local_grid%grid_len
        y=local_grid//grid_len
        h=1.0/float(grid_len)
        center=wp.vec2((float(x)+0.5)*h,(float(y)+0.5)*h)
        mask[grid,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=particle_latent[particle,k]
        edge_features[edge,latent_dim]=periodic_delta(particle_pos[particle][0],center[0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(particle_pos[particle][1],center[1])/h
    else:
        mask[grid,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def build_g2p_edges_from_indices_batched(
    particle_pos:wp.array(dtype=wp.vec2),
    grid_latent:wp.array2d(dtype=float),
    neighbor_indices:wp.array2d(dtype=int),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    latent_dim:int,
    grid_count_per_sample:int,
):
    tid=wp.tid()
    particle=tid//max_context
    slot=tid-particle*max_context
    grid=neighbor_indices[particle,slot]
    edge=particle*max_context+slot
    if grid>=0:
        local_grid=grid%grid_count_per_sample
        x=local_grid%grid_len
        y=local_grid//grid_len
        h=1.0/float(grid_len)
        center_x=(float(x)+0.5)*h
        center_y=(float(y)+0.5)*h
        mask[particle,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=grid_latent[grid,k]
        edge_features[edge,latent_dim]=periodic_delta(center_x,particle_pos[particle][0])/h
        edge_features[edge,latent_dim+1]=periodic_delta(center_y,particle_pos[particle][1])/h
    else:
        mask[particle,slot]=0
        for k in range(latent_dim+2):
            edge_features[edge,k]=0.0


@wp.kernel
def add_particle_residual_vec(
    residual:wp.array2d(dtype=float),
    base_velocity:wp.array(dtype=wp.vec2),
    output:wp.array2d(dtype=float),
    particle_count:int,
):
    particle=wp.tid()
    if particle<particle_count:
        output[particle,0]=residual[particle,0]+base_velocity[particle][0]
        output[particle,1]=residual[particle,1]+base_velocity[particle][1]


@wp.kernel
def add_particle_residual_matrix(
    residual:wp.array2d(dtype=float),
    base_velocity:wp.array2d(dtype=float),
    output:wp.array2d(dtype=float),
    particle_count:int,
):
    particle=wp.tid()
    if particle<particle_count:
        output[particle,0]=residual[particle,0]+base_velocity[particle,0]
        output[particle,1]=residual[particle,1]+base_velocity[particle,1]


@wp.kernel
def add_grid_residual(
    residual:wp.array2d(dtype=float),
    face_u:wp.array2d(dtype=float),
    face_v:wp.array2d(dtype=float),
    grid_density:wp.array(dtype=float),
    output:wp.array2d(dtype=float),
    grid_len:int,
    grid_count_per_sample:int,
):
    grid=wp.tid()
    local_grid=grid%grid_count_per_sample
    sample_base=grid-local_grid
    x=local_grid%grid_len
    y=local_grid//grid_len
    u_face=sample_base+grid_id(x+1,y,grid_len)
    v_face=sample_base+grid_id(x,y+1,grid_len)
    output[grid,0]=residual[grid,0]+face_u[u_face,0]
    output[grid,1]=residual[grid,1]+face_v[v_face,0]
    output[grid,2]=residual[grid,2]+grid_density[grid]


class GpuNeighborTables:
    def __init__(
        self,
        device,
        particle_count,
        grid_count,
        grid_len,
        radius_h,
        p2g_max_context,
        g2p_max_context,
        max_cell_particles,
    ):
        self.device=wp.get_device(device)
        self.particle_count=int(particle_count)
        self.grid_count=int(grid_count)
        self.grid_len=int(grid_len)
        self.radius_h=float(radius_h)
        self.p2g_max_context=int(p2g_max_context)
        self.g2p_max_context=int(g2p_max_context)
        self.max_cell_particles=int(max_cell_particles)
        self.p2g_neighbors=wp.empty(
            (self.grid_count,self.p2g_max_context),
            dtype=int,
            device=self.device,
        )
        self.g2p_neighbors=wp.empty(
            (self.particle_count,self.g2p_max_context),
            dtype=int,
            device=self.device,
        )
        self.cell_counts=wp.zeros(self.grid_count,dtype=int,device=self.device)
        self.cell_particles=wp.empty(
            (self.grid_count,self.max_cell_particles),
            dtype=int,
            device=self.device,
        )
        self.cell_overflow=wp.zeros(1,dtype=int,device=self.device)

    def rebuild(self,particle_pos):
        self.cell_counts.zero_()
        self.cell_overflow.zero_()
        wp.launch(
            clear_neighbor_indices,
            dim=self.grid_count*self.p2g_max_context,
            inputs=[self.p2g_neighbors,self.p2g_max_context],
            device=self.device,
        )
        wp.launch(
            clear_neighbor_indices,
            dim=self.particle_count*self.g2p_max_context,
            inputs=[self.g2p_neighbors,self.g2p_max_context],
            device=self.device,
        )
        wp.launch(
            build_particle_cell_table,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.cell_counts,self.cell_particles,
                self.cell_overflow,self.particle_count,self.grid_len,
                self.max_cell_particles,
            ],
            device=self.device,
        )
        wp.launch(
            build_p2g_neighbor_indices_gpu,
            dim=self.grid_count,
            inputs=[
                particle_pos,self.cell_counts,self.cell_particles,
                self.p2g_neighbors,self.grid_len,self.p2g_max_context,
                self.radius_h,self.max_cell_particles,
            ],
            device=self.device,
        )
        wp.launch(
            build_g2p_neighbor_indices_gpu,
            dim=self.particle_count,
            inputs=[
                particle_pos,self.g2p_neighbors,self.particle_count,
                self.grid_len,self.g2p_max_context,self.radius_h,
            ],
            device=self.device,
        )
        return self.p2g_neighbors,self.g2p_neighbors


class AttentionTransferModel:
    def __init__(
        self,
        device,
        particle_feature_dim,
        grid_feature_dim,
        latent_dim,
        hidden_dim,
        head_count,
        key_dim,
        value_dim,
        particle_output_dim,
        grid_output_dim,
        rng=None,
    ):
        self.device=wp.get_device(device)
        if rng is None:
            rng=np.random.default_rng()
        self.particle_feature_dim=int(particle_feature_dim)
        self.grid_feature_dim=int(grid_feature_dim)
        self.latent_dim=int(latent_dim)
        self.hidden_dim=int(hidden_dim)
        self.head_count=int(head_count)
        self.key_dim=int(key_dim)
        self.value_dim=int(value_dim)
        self.particle_output_dim=int(particle_output_dim)
        self.grid_output_dim=int(grid_output_dim)
        self.edge_dim=self.latent_dim+2
        self.particle_encoder=NN.MLP(
            (self.particle_feature_dim,self.hidden_dim,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=True,
        )
        self.grid_encoder=NN.MLP(
            (self.grid_feature_dim,self.hidden_dim,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=True,
        )
        self.p2g_attention=NN.CrossAttention(
            self.latent_dim,
            self.edge_dim,
            self.head_count,
            self.key_dim,
            self.value_dim,
            self.latent_dim,
            self.device,
            rng=rng,
        )
        self.g2p_attention=NN.CrossAttention(
            self.latent_dim,
            self.edge_dim,
            self.head_count,
            self.key_dim,
            self.value_dim,
            self.latent_dim,
            self.device,
            rng=rng,
        )
        self.grid_decoder=NN.MLP(
            (2*self.latent_dim,self.hidden_dim,self.hidden_dim,self.grid_output_dim),
            self.device,
            rng=rng,
        )
        self.particle_decoder=NN.MLP(
            (2*self.latent_dim,self.hidden_dim,self.hidden_dim,self.particle_output_dim),
            self.device,
            rng=rng,
        )

    def parameters(self):
        params=[]
        modules=(
            self.particle_encoder,self.grid_encoder,self.p2g_attention,
            self.g2p_attention,self.grid_decoder,self.particle_decoder
        )
        for module in modules:
            params.extend(module.parameters())
        return params

    def encode_particles(self,particle_pos,particle_velocity,particle_mass_feature,particle_count,grid_len):
        features=wp.empty(
            (int(particle_count),self.particle_feature_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_particle_features,
            dim=int(particle_count),
            inputs=[
                particle_pos,particle_velocity,particle_mass_feature,
                features,int(grid_len)
            ],
            device=self.device,
        )
        latent=self.particle_encoder.forward(features,particle_count)
        return features,latent

    def encode_particles_matrix_velocity(
        self,particle_pos,particle_velocity,particle_mass_feature,particle_count,grid_len
    ):
        features=wp.empty(
            (int(particle_count),self.particle_feature_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_particle_features_matrix_velocity,
            dim=int(particle_count),
            inputs=[
                particle_pos,particle_velocity,particle_mass_feature,
                features,int(grid_len)
            ],
            device=self.device,
        )
        latent=self.particle_encoder.forward(features,particle_count)
        return features,latent

    def encode_grids(self,face_u,face_v,grid_density,grid_count,grid_len):
        features=wp.empty(
            (int(grid_count),self.grid_feature_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_grid_features,
            dim=int(grid_count),
            inputs=[face_u,face_v,grid_density,features,int(grid_len)],
            device=self.device,
        )
        latent=self.grid_encoder.forward(features,grid_count)
        return features,latent

    def encode_grids_batched(
        self,face_u,face_v,grid_density,grid_count,grid_len,grid_count_per_sample
    ):
        features=wp.empty(
            (int(grid_count),self.grid_feature_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_grid_features_batched,
            dim=int(grid_count),
            inputs=[
                face_u,face_v,grid_density,features,int(grid_len),
                int(grid_count_per_sample)
            ],
            device=self.device,
        )
        latent=self.grid_encoder.forward(features,grid_count)
        return features,latent

    def add_grid_residual(
        self,residual,face_u,face_v,grid_density,grid_count,grid_len,grid_count_per_sample=None
    ):
        if grid_count_per_sample is None:
            grid_count_per_sample=int(grid_len)*int(grid_len)
        output=wp.empty(
            (int(grid_count),self.grid_output_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            add_grid_residual,
            dim=int(grid_count),
            inputs=[
                residual,face_u,face_v,grid_density,output,int(grid_len),
                int(grid_count_per_sample)
            ],
            device=self.device,
        )
        return output

    def add_particle_residual(self,residual,base_velocity,particle_count):
        output=wp.empty(
            (int(particle_count),self.particle_output_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        if len(base_velocity.shape)==1:
            wp.launch(
                add_particle_residual_vec,
                dim=int(particle_count),
                inputs=[residual,base_velocity,output,int(particle_count)],
                device=self.device,
            )
        else:
            wp.launch(
                add_particle_residual_matrix,
                dim=int(particle_count),
                inputs=[residual,base_velocity,output,int(particle_count)],
                device=self.device,
            )
        return output

    def p2g(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        particle_count,
        grid_count,
        grid_len,
        max_context,
        radius_h,
    ):
        _,particle_latent=self.encode_particles(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(grid_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(grid_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_p2g_edges,
            dim=int(grid_count)*int(max_context),
            inputs=[
                particle_pos,particle_latent,edge_features,mask,
                int(particle_count),int(grid_len),int(max_context),
                float(radius_h),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.p2g_attention.forward(
            grid_latent,edge_features,mask,grid_count,max_context
        )
        decoder_input=NN.concat2(
            grid_latent,attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.grid_decoder.forward(decoder_input,grid_count)
        return self.add_grid_residual(
            residual,face_u,face_v,grid_density,grid_count,grid_len
        )

    def p2g_with_neighbors(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        _,particle_latent=self.encode_particles(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(grid_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(grid_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_p2g_edges_from_indices,
            dim=int(grid_count)*int(max_context),
            inputs=[
                particle_pos,particle_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.p2g_attention.forward(
            grid_latent,edge_features,mask,grid_count,max_context
        )
        decoder_input=NN.concat2(
            grid_latent,attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.grid_decoder.forward(decoder_input,grid_count)
        return self.add_grid_residual(
            residual,face_u,face_v,grid_density,grid_count,grid_len
        )

    def p2g_with_neighbors_matrix_velocity(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        _,particle_latent=self.encode_particles_matrix_velocity(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(grid_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(grid_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_p2g_edges_from_indices,
            dim=int(grid_count)*int(max_context),
            inputs=[
                particle_pos,particle_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.p2g_attention.forward(
            grid_latent,edge_features,mask,grid_count,max_context
        )
        decoder_input=NN.concat2(
            grid_latent,attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.grid_decoder.forward(decoder_input,grid_count)
        return self.add_grid_residual(
            residual,face_u,face_v,grid_density,grid_count,grid_len
        )

    def p2g_with_neighbors_matrix_velocity_batched(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
        grid_count_per_sample,
    ):
        _,particle_latent=self.encode_particles_matrix_velocity(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids_batched(
            face_u,face_v,grid_density,grid_count,grid_len,grid_count_per_sample
        )
        edge_features=wp.empty(
            (int(grid_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(grid_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_p2g_edges_from_indices_batched,
            dim=int(grid_count)*int(max_context),
            inputs=[
                particle_pos,particle_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim,
                int(grid_count_per_sample)
            ],
            device=self.device,
        )
        attended=self.p2g_attention.forward(
            grid_latent,edge_features,mask,grid_count,max_context
        )
        decoder_input=NN.concat2(
            grid_latent,attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.grid_decoder.forward(decoder_input,grid_count)
        return self.add_grid_residual(
            residual,face_u,face_v,grid_density,grid_count,grid_len,
            grid_count_per_sample
        )

    def g2p(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        particle_count,
        grid_count,
        grid_len,
        max_context,
        radius_h,
    ):
        _,particle_latent=self.encode_particles(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(particle_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(particle_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_g2p_edges,
            dim=int(particle_count)*int(max_context),
            inputs=[
                particle_pos,grid_latent,edge_features,mask,
                int(particle_count),int(grid_len),int(max_context),
                float(radius_h),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.g2p_attention.forward(
            particle_latent,edge_features,mask,particle_count,max_context
        )
        decoder_input=NN.concat2(
            particle_latent,attended,
            particle_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.particle_decoder.forward(decoder_input,particle_count)
        return self.add_particle_residual(residual,particle_velocity,particle_count)

    def g2p_with_neighbors(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        _,particle_latent=self.encode_particles(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(particle_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(particle_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_g2p_edges_from_indices,
            dim=int(particle_count)*int(max_context),
            inputs=[
                particle_pos,grid_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.g2p_attention.forward(
            particle_latent,edge_features,mask,particle_count,max_context
        )
        decoder_input=NN.concat2(
            particle_latent,attended,
            particle_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.particle_decoder.forward(decoder_input,particle_count)
        return self.add_particle_residual(residual,particle_velocity,particle_count)

    def g2p_with_neighbors_matrix_velocity(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        _,particle_latent=self.encode_particles_matrix_velocity(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids(face_u,face_v,grid_density,grid_count,grid_len)
        edge_features=wp.empty(
            (int(particle_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(particle_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_g2p_edges_from_indices,
            dim=int(particle_count)*int(max_context),
            inputs=[
                particle_pos,grid_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim
            ],
            device=self.device,
        )
        attended=self.g2p_attention.forward(
            particle_latent,edge_features,mask,particle_count,max_context
        )
        decoder_input=NN.concat2(
            particle_latent,attended,
            particle_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.particle_decoder.forward(decoder_input,particle_count)
        return self.add_particle_residual(residual,particle_velocity,particle_count)

    def g2p_with_neighbors_matrix_velocity_batched(
        self,
        particle_pos,
        particle_velocity,
        particle_mass_feature,
        face_u,
        face_v,
        grid_density,
        neighbor_indices,
        particle_count,
        grid_count,
        grid_len,
        max_context,
        grid_count_per_sample,
    ):
        _,particle_latent=self.encode_particles_matrix_velocity(
            particle_pos,particle_velocity,particle_mass_feature,
            particle_count,grid_len
        )
        _,grid_latent=self.encode_grids_batched(
            face_u,face_v,grid_density,grid_count,grid_len,grid_count_per_sample
        )
        edge_features=wp.empty(
            (int(particle_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty(
            (int(particle_count),int(max_context)),
            dtype=int,
            device=self.device,
        )
        wp.launch(
            build_g2p_edges_from_indices_batched,
            dim=int(particle_count)*int(max_context),
            inputs=[
                particle_pos,grid_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim,
                int(grid_count_per_sample)
            ],
            device=self.device,
        )
        attended=self.g2p_attention.forward(
            particle_latent,edge_features,mask,particle_count,max_context
        )
        decoder_input=NN.concat2(
            particle_latent,attended,
            particle_count,self.latent_dim,self.latent_dim,self.device
        )
        residual=self.particle_decoder.forward(decoder_input,particle_count)
        return self.add_particle_residual(residual,particle_velocity,particle_count)
