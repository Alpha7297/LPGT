import math

import warp as wp

import kernels


def _check_2d(inputs,feature_dim):
    if inputs.ndim!=2:
        raise ValueError("MLP input must have shape [batch_size,feature_dim]")
    if inputs.shape[1]!=feature_dim:
        raise ValueError(f"Expected feature_dim={feature_dim},got {inputs.shape[1]}")


def _check_4d(inputs,channels):
    if inputs.ndim!=4:
        raise ValueError("CNN input must have shape [batch_size,height,width,channels]")
    if inputs.shape[3]!=channels:
        raise ValueError(f"Expected channels={channels},got {inputs.shape[3]}")


def silu_2d(inputs):
    batch_size=inputs.shape[0]
    feature_dim=inputs.shape[1]
    outputs=wp.empty(inputs.shape,dtype=float,device=inputs.device,requires_grad=True)
    wp.launch(
        kernels.silu_2d_forward,
        dim=batch_size*feature_dim,
        inputs=[inputs,outputs,batch_size,feature_dim],
        device=inputs.device,
    )
    return outputs


def silu_4d(inputs):
    batch_size,height,width,channels=inputs.shape
    outputs=wp.empty(inputs.shape,dtype=float,device=inputs.device,requires_grad=True)
    wp.launch(
        kernels.silu_4d_forward,
        dim=batch_size*height*width*channels,
        inputs=[inputs,outputs,batch_size,height,width,channels],
        device=inputs.device,
    )
    return outputs


def concatenate_2d(left,right):
    if left.ndim!=2 or right.ndim!=2:
        raise ValueError("Concatenation inputs must be two-dimensional")
    if left.shape[0]!=right.shape[0]:
        raise ValueError("Concatenation inputs must have the same batch_size")
    batch_size=left.shape[0]
    left_dim=left.shape[1]
    right_dim=right.shape[1]
    outputs=wp.empty((batch_size,left_dim+right_dim),dtype=float,device=left.device,requires_grad=True)
    wp.launch(
        kernels.concatenate_2d_forward,
        dim=batch_size*(left_dim+right_dim),
        inputs=[left,right,outputs,batch_size,left_dim,right_dim],
        device=left.device,
    )
    return outputs


class Linear:
    def __init__(self,in_dim,out_dim,device,seed):
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.device=wp.get_device(device)
        self.weight=wp.empty(
            (in_dim,out_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        self.bias=wp.zeros(out_dim,dtype=float,device=self.device,requires_grad=True)
        bound=math.sqrt(6.0/float(in_dim+out_dim))
        wp.launch(
            kernels.init_linear_weight,
            dim=in_dim*out_dim,
            inputs=[self.weight,in_dim,out_dim,bound,seed],
            device=self.device,
        )

    def __call__(self,inputs):
        _check_2d(inputs,self.in_dim)
        if inputs.device!=self.device:
            raise ValueError("Linear input and parameters must be on the same device")
        batch_size=inputs.shape[0]
        outputs=wp.empty(
            (batch_size,self.out_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            kernels.linear_forward,
            dim=batch_size*self.out_dim,
            inputs=[inputs,self.weight,self.bias,outputs,batch_size,self.in_dim,self.out_dim],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return [self.weight,self.bias]


class MLP:
    def __init__(self,dimensions,device,seed):
        self.dimensions=dimensions
        self.layers=[]
        for layer_id in range(len(dimensions)-1):
            self.layers.append(
                Linear(
                    dimensions[layer_id],
                    dimensions[layer_id+1],
                    device,
                    seed+layer_id,
                )
            )

    def __call__(self,inputs):
        outputs=inputs
        for layer_id,layer in enumerate(self.layers):
            outputs=layer(outputs)
            if layer_id<len(self.layers)-1:
                outputs=silu_2d(outputs)
        return outputs

    def parameters(self):
        parameters=[]
        for layer in self.layers:
            parameters.extend(layer.parameters())
        return parameters


class ParticleEncoder:
    def __init__(self,device="cuda:0",seed=0):
        self.network=MLP([9,32,32,16],device,seed)

    def __call__(self,particle_features):
        return self.network(particle_features)

    def parameters(self):
        return self.network.parameters()


class P2GParticleDecoder:
    def __init__(self,u0,grid_size,alpha_a=0.05,device="cuda:0",seed=100):
        self.scale=u0/grid_size*alpha_a
        self.device=wp.get_device(device)
        self.network=MLP([32,32,32,4],self.device,seed)

    def __call__(self,particle_latent,particle_context):
        _check_2d(particle_latent,16)
        _check_2d(particle_context,16)
        decoder_inputs=concatenate_2d(particle_latent,particle_context)
        raw_affine=self.network(decoder_inputs)
        batch_size=raw_affine.shape[0]
        affine=wp.empty(batch_size,dtype=wp.mat22,device=self.device,requires_grad=True)
        wp.launch(
            kernels.tanh_scale_mat22_forward,
            dim=batch_size,
            inputs=[raw_affine,affine,batch_size,self.scale],
            device=self.device,
        )
        return affine

    def parameters(self):
        return self.network.parameters()


class GridEncoder:
    def __init__(self,device="cuda:0",seed=200):
        self.network=MLP([21,32,16],device,seed)

    def __call__(self,grid_features):
        return self.network(grid_features)

    def parameters(self):
        return self.network.parameters()


class GridDecoder:
    def __init__(self,u0,grid_size,alpha_u=0.05,alpha_b=0.05,device="cuda:0",seed=300):
        self.velocity_scale=u0*alpha_u
        self.affine_scale=u0/grid_size*alpha_b
        self.device=wp.get_device(device)
        self.network=MLP([16,32,32,6],self.device,seed)

    def __call__(self,grid_context):
        _check_2d(grid_context,16)
        raw_output=self.network(grid_context)
        batch_size=raw_output.shape[0]
        delta_velocity=wp.empty((batch_size,2),dtype=float,device=self.device,requires_grad=True)
        affine=wp.empty(batch_size,dtype=wp.mat22,device=self.device,requires_grad=True)
        wp.launch(
            kernels.tanh_scale_grid_decoder_forward,
            dim=batch_size,
            inputs=[
                raw_output,
                delta_velocity,
                affine,
                batch_size,
                self.velocity_scale,
                self.affine_scale,
            ],
            device=self.device,
        )
        return delta_velocity,affine

    def parameters(self):
        return self.network.parameters()


class G2PParticleDecoder:
    def __init__(self,u0,alpha_v=0.05,device="cuda:0",seed=400):
        self.scale=u0*alpha_v
        self.device=wp.get_device(device)
        self.network=MLP([18,32,32,2],self.device,seed)

    def __call__(self,grid_scattered_velocity,particle_latent):
        _check_2d(grid_scattered_velocity,2)
        _check_2d(particle_latent,16)
        decoder_inputs=concatenate_2d(grid_scattered_velocity,particle_latent)
        raw_delta_velocity=self.network(decoder_inputs)
        batch_size=raw_delta_velocity.shape[0]
        delta_velocity=wp.empty((batch_size,2),dtype=float,device=self.device,requires_grad=True)
        wp.launch(
            kernels.tanh_scale_2d_forward,
            dim=batch_size*2,
            inputs=[raw_delta_velocity,delta_velocity,batch_size,2,self.scale],
            device=self.device,
        )
        return delta_velocity

    def parameters(self):
        return self.network.parameters()


class CircularConv2D:
    def __init__(self,in_channels,out_channels,device,seed,kernel_size=3):
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.kernel_size=kernel_size
        self.device=wp.get_device(device)
        self.weight=wp.empty(
            (out_channels,kernel_size,kernel_size,in_channels),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        self.bias=wp.zeros(out_channels,dtype=float,device=self.device,requires_grad=True)
        fan_in=in_channels*kernel_size*kernel_size
        fan_out=out_channels*kernel_size*kernel_size
        bound=math.sqrt(6.0/float(fan_in+fan_out))
        wp.launch(
            kernels.init_conv2d_weight,
            dim=out_channels*kernel_size*kernel_size*in_channels,
            inputs=[
                self.weight,
                in_channels,
                out_channels,
                kernel_size,
                bound,
                seed,
            ],
            device=self.device,
        )

    def __call__(self,inputs):
        _check_4d(inputs,self.in_channels)
        if inputs.device!=self.device:
            raise ValueError("CNN input and parameters must be on the same device")
        batch_size,height,width,_=inputs.shape
        outputs=wp.empty(
            (batch_size,height,width,self.out_channels),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            kernels.circular_conv2d_forward,
            dim=batch_size*height*width*self.out_channels,
            inputs=[
                inputs,
                self.weight,
                self.bias,
                outputs,
                batch_size,
                height,
                width,
                self.in_channels,
                self.out_channels,
                self.kernel_size,
            ],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return [self.weight,self.bias]


class ResidualBlock:
    def __init__(self,channels,device,seed):
        self.channels=channels
        self.device=wp.get_device(device)
        self.conv1=CircularConv2D(channels,channels,self.device,seed)
        self.conv2=CircularConv2D(channels,channels,self.device,seed+1)

    def __call__(self,inputs):
        _check_4d(inputs,self.channels)
        hidden=silu_4d(self.conv1(inputs))
        residual=self.conv2(hidden)
        batch_size,height,width,channels=inputs.shape
        outputs=wp.empty(inputs.shape,dtype=float,device=self.device,requires_grad=True)
        wp.launch(
            kernels.add_4d_forward,
            dim=batch_size*height*width*channels,
            inputs=[inputs,residual,outputs,batch_size,height,width,channels],
            device=self.device,
        )
        return outputs

    def parameters(self):
        return self.conv1.parameters()+self.conv2.parameters()


class PeriodicCNN:
    def __init__(self,device,seed):
        self.input_conv=CircularConv2D(16,32,device,seed)
        self.blocks=[]
        for block_id in range(4):
            self.blocks.append(ResidualBlock(32,device,seed+1+2*block_id))
        self.output_conv=CircularConv2D(32,16,device,seed+9)

    def __call__(self,inputs):
        outputs=silu_4d(self.input_conv(inputs))
        for block in self.blocks:
            outputs=block(outputs)
        return self.output_conv(outputs)

    def parameters(self):
        parameters=self.input_conv.parameters()
        for block in self.blocks:
            parameters.extend(block.parameters())
        parameters.extend(self.output_conv.parameters())
        return parameters


class ParticleCNN(PeriodicCNN):
    def __init__(self,device="cuda:0",seed=1000):
        super().__init__(device,seed)


class GridCNN(PeriodicCNN):
    def __init__(self,device="cuda:0",seed=2000):
        super().__init__(device,seed)
