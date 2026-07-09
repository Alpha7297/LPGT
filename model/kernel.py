import os
import sys

import numpy as np
import warp as wp


CURRENT_DIR=os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0,CURRENT_DIR)

import NN


PARTICLE_FEATURE_DIM=4
CELL_GRID_FEATURE_DIM=4
FACE_FEATURE_DIM=1
LATENT_DIM=16
HIDDEN_DIM=32
EDGE_DIM=LATENT_DIM+2
PARTICLE_OUTPUT_DIM=2
FACE_OUTPUT_DIM=1
GRID_OUTPUT_DIM=2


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
    particle_velocity:wp.array2d(dtype=float),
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


@wp.kernel
def build_cell_grid_features(
    face_u:wp.array(dtype=float),
    face_v:wp.array(dtype=float),
    grid_features:wp.array2d(dtype=float),
    grid_len:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    grid_features[grid,0]=face_u[grid_id(x,y,grid_len)]
    grid_features[grid,1]=face_u[grid_id(x+1,y,grid_len)]
    grid_features[grid,2]=face_v[grid_id(x,y,grid_len)]
    grid_features[grid,3]=face_v[grid_id(x,y+1,grid_len)]


@wp.kernel
def build_face_features(
    face_values:wp.array(dtype=float),
    face_features:wp.array2d(dtype=float),
    grid_len:int,
    component:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    face=grid_id(x+1,y,grid_len)
    if component==1:
        face=grid_id(x,y+1,grid_len)
    face_features[grid,0]=face_values[face]


@wp.kernel
def build_p2g_face_edges_from_indices(
    particle_pos:wp.array(dtype=wp.vec2),
    particle_latent:wp.array2d(dtype=float),
    neighbor_indices:wp.array2d(dtype=int),
    edge_features:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    grid_len:int,
    max_context:int,
    latent_dim:int,
    component:int,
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
        center_x=(float(x)+1.0)*h
        center_y=(float(y)+0.5)*h
        if component==1:
            center_x=(float(x)+0.5)*h
            center_y=(float(y)+1.0)*h
        mask[grid,slot]=1
        for k in range(latent_dim):
            edge_features[edge,k]=particle_latent[particle,k]
        edge_features[edge,latent_dim]=periodic_delta(particle_pos[particle][0],center_x)/h
        edge_features[edge,latent_dim+1]=periodic_delta(particle_pos[particle][1],center_y)/h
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
def add_particle_residual(
    residual:wp.array2d(dtype=float),
    base_velocity:wp.array2d(dtype=float),
    output:wp.array2d(dtype=float),
):
    particle=wp.tid()
    output[particle,0]=base_velocity[particle,0]+residual[particle,0]
    output[particle,1]=base_velocity[particle,1]+residual[particle,1]


@wp.kernel
def add_face_residual(
    residual:wp.array2d(dtype=float),
    face_values:wp.array(dtype=float),
    output:wp.array2d(dtype=float),
    grid_len:int,
    component:int,
):
    grid=wp.tid()
    x=grid%grid_len
    y=grid//grid_len
    face=grid_id(x+1,y,grid_len)
    if component==1:
        face=grid_id(x,y+1,grid_len)
    output[grid,0]=face_values[face]+residual[grid,0]


@wp.kernel
def pack_grid_output(
    x_face:wp.array2d(dtype=float),
    y_face:wp.array2d(dtype=float),
    output:wp.array2d(dtype=float),
):
    grid=wp.tid()
    output[grid,0]=x_face[grid,0]
    output[grid,1]=y_face[grid,0]


class AttentionTransferModel:
    def __init__(self,device,rng=None,latent_dim=LATENT_DIM,hidden_dim=HIDDEN_DIM):
        self.device=wp.get_device(device)
        if rng is None:
            rng=np.random.default_rng()
        self.latent_dim=int(latent_dim)
        self.hidden_dim=int(hidden_dim)
        self.edge_dim=self.latent_dim+2
        self.particle_encoder=NN.MLP(
            (PARTICLE_FEATURE_DIM,self.hidden_dim,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=True,
        )
        self.cell_grid_encoder=NN.MLP(
            (CELL_GRID_FEATURE_DIM,self.hidden_dim,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=True,
        )
        self.x_face_encoder=NN.MLP(
            (FACE_FEATURE_DIM,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=False,
        )
        self.y_face_encoder=NN.MLP(
            (FACE_FEATURE_DIM,self.hidden_dim,self.latent_dim),
            self.device,
            rng=rng,
            residual_hidden=False,
        )
        self.p2g_x_attention=NN.CrossAttention(
            self.latent_dim,self.edge_dim,1,16,16,self.latent_dim,
            self.device,rng=rng,
        )
        self.p2g_y_attention=NN.CrossAttention(
            self.latent_dim,self.edge_dim,1,16,16,self.latent_dim,
            self.device,rng=rng,
        )
        self.g2p_attention=NN.CrossAttention(
            self.latent_dim,self.edge_dim,2,8,8,self.latent_dim,
            self.device,rng=rng,
        )
        self.x_face_decoder=NN.MLP(
            (2*self.latent_dim,self.hidden_dim,self.hidden_dim,FACE_OUTPUT_DIM),
            self.device,
            rng=rng,
        )
        self.y_face_decoder=NN.MLP(
            (2*self.latent_dim,self.hidden_dim,self.hidden_dim,FACE_OUTPUT_DIM),
            self.device,
            rng=rng,
        )
        self.particle_decoder=NN.MLP(
            (2*self.latent_dim,self.hidden_dim,self.hidden_dim,PARTICLE_OUTPUT_DIM),
            self.device,
            rng=rng,
        )

    def parameters(self):
        params=[]
        modules=(
            self.particle_encoder,self.cell_grid_encoder,
            self.x_face_encoder,self.y_face_encoder,
            self.p2g_x_attention,self.p2g_y_attention,self.g2p_attention,
            self.x_face_decoder,self.y_face_decoder,self.particle_decoder,
        )
        for module in modules:
            params.extend(module.parameters())
        return params

    def encode_particles(self,particle_pos,particle_velocity,particle_count,grid_len):
        features=wp.empty(
            (int(particle_count),PARTICLE_FEATURE_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_particle_features,
            dim=int(particle_count),
            inputs=[particle_pos,particle_velocity,features,int(grid_len)],
            device=self.device,
        )
        return self.particle_encoder.forward(features,particle_count)

    def encode_cell_grid(self,face_u,face_v,grid_count,grid_len):
        features=wp.empty(
            (int(grid_count),CELL_GRID_FEATURE_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_cell_grid_features,
            dim=int(grid_count),
            inputs=[face_u,face_v,features,int(grid_len)],
            device=self.device,
        )
        return self.cell_grid_encoder.forward(features,grid_count)

    def encode_faces(self,face_values,grid_count,grid_len,component):
        features=wp.empty(
            (int(grid_count),FACE_FEATURE_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            build_face_features,
            dim=int(grid_count),
            inputs=[face_values,features,int(grid_len),int(component)],
            device=self.device,
        )
        if int(component)==0:
            return self.x_face_encoder.forward(features,grid_count)
        return self.y_face_encoder.forward(features,grid_count)

    def build_p2g_edges(self,particle_pos,particle_latent,neighbor_indices,grid_count,grid_len,max_context,component):
        edge_features=wp.empty(
            (int(grid_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty((int(grid_count),int(max_context)),dtype=int,device=self.device)
        wp.launch(
            build_p2g_face_edges_from_indices,
            dim=int(grid_count)*int(max_context),
            inputs=[
                particle_pos,particle_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim,int(component),
            ],
            device=self.device,
        )
        return edge_features,mask

    def build_g2p_edges(self,particle_pos,grid_latent,neighbor_indices,particle_count,grid_len,max_context):
        edge_features=wp.empty(
            (int(particle_count)*int(max_context),self.edge_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        mask=wp.empty((int(particle_count),int(max_context)),dtype=int,device=self.device)
        wp.launch(
            build_g2p_edges_from_indices,
            dim=int(particle_count)*int(max_context),
            inputs=[
                particle_pos,grid_latent,neighbor_indices,edge_features,mask,
                int(grid_len),int(max_context),self.latent_dim,
            ],
            device=self.device,
        )
        return edge_features,mask

    def add_particle_residual(self,residual,base_velocity,particle_count):
        output=wp.empty(
            (int(particle_count),PARTICLE_OUTPUT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            add_particle_residual,
            dim=int(particle_count),
            inputs=[residual,base_velocity,output],
            device=self.device,
        )
        return output

    def add_face_residual(self,residual,face_values,grid_count,grid_len,component):
        output=wp.empty(
            (int(grid_count),FACE_OUTPUT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            add_face_residual,
            dim=int(grid_count),
            inputs=[residual,face_values,output,int(grid_len),int(component)],
            device=self.device,
        )
        return output

    def pack_grid_output(self,x_face,y_face,grid_count):
        output=wp.empty(
            (int(grid_count),GRID_OUTPUT_DIM),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            pack_grid_output,
            dim=int(grid_count),
            inputs=[x_face,y_face,output],
            device=self.device,
        )
        return output

    def g2p_with_neighbors(
        self,
        particle_pos,
        particle_velocity_baseline,
        face_u,
        face_v,
        g2p_neighbors,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        particle_latent=self.encode_particles(
            particle_pos,particle_velocity_baseline,particle_count,grid_len
        )
        grid_latent=self.encode_cell_grid(face_u,face_v,grid_count,grid_len)
        edge_features,mask=self.build_g2p_edges(
            particle_pos,grid_latent,g2p_neighbors,particle_count,grid_len,max_context
        )
        attended=self.g2p_attention.forward(
            particle_latent,edge_features,mask,particle_count,max_context
        )
        decoder_input=NN.concat2(
            particle_latent,attended,particle_count,
            self.latent_dim,self.latent_dim,self.device,
        )
        residual=self.particle_decoder.forward(decoder_input,particle_count)
        return self.add_particle_residual(residual,particle_velocity_baseline,particle_count)

    def p2g_with_neighbors(
        self,
        particle_pos,
        particle_velocity,
        face_u_baseline,
        face_v_baseline,
        p2g_x_neighbors,
        p2g_y_neighbors,
        particle_count,
        grid_count,
        grid_len,
        max_context,
    ):
        particle_latent=self.encode_particles(
            particle_pos,particle_velocity,particle_count,grid_len
        )
        x_latent=self.encode_faces(face_u_baseline,grid_count,grid_len,0)
        y_latent=self.encode_faces(face_v_baseline,grid_count,grid_len,1)

        x_edges,x_mask=self.build_p2g_edges(
            particle_pos,particle_latent,p2g_x_neighbors,
            grid_count,grid_len,max_context,0,
        )
        x_attended=self.p2g_x_attention.forward(
            x_latent,x_edges,x_mask,grid_count,max_context
        )
        x_decoder_input=NN.concat2(
            x_latent,x_attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        x_residual=self.x_face_decoder.forward(x_decoder_input,grid_count)
        x_face=self.add_face_residual(
            x_residual,face_u_baseline,grid_count,grid_len,0
        )

        y_edges,y_mask=self.build_p2g_edges(
            particle_pos,particle_latent,p2g_y_neighbors,
            grid_count,grid_len,max_context,1,
        )
        y_attended=self.p2g_y_attention.forward(
            y_latent,y_edges,y_mask,grid_count,max_context
        )
        y_decoder_input=NN.concat2(
            y_latent,y_attended,grid_count,self.latent_dim,self.latent_dim,self.device
        )
        y_residual=self.y_face_decoder.forward(y_decoder_input,grid_count)
        y_face=self.add_face_residual(
            y_residual,face_v_baseline,grid_count,grid_len,1
        )
        return self.pack_grid_output(x_face,y_face,grid_count)
