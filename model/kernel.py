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
        return self.grid_decoder.forward(decoder_input,grid_count)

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
        return self.grid_decoder.forward(decoder_input,grid_count)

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
        return self.grid_decoder.forward(decoder_input,grid_count)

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
        return self.particle_decoder.forward(decoder_input,particle_count)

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
        return self.particle_decoder.forward(decoder_input,particle_count)
