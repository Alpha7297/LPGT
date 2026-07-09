import math

import numpy as np
import warp as wp


@wp.kernel
def linear_forward(
    x:wp.array2d(dtype=float),
    weight:wp.array2d(dtype=float),
    bias:wp.array(dtype=float),
    y:wp.array2d(dtype=float),
    in_dim:int,
    out_dim:int,
):
    tid=wp.tid()
    row=tid//out_dim
    col=tid-row*out_dim
    value=float(0.0)
    for k in range(in_dim):
        value+=x[row,k]*weight[k,col]
    y[row,col]=value+bias[col]


@wp.kernel
def gelu2d_forward(
    x:wp.array2d(dtype=float),
    y:wp.array2d(dtype=float),
    dim:int,
):
    tid=wp.tid()
    row=tid//dim
    col=tid-row*dim
    value=x[row,col]
    y[row,col]=0.5*value*(1.0+wp.tanh(0.7978845608028654*(value+0.044715*value*value*value)))


@wp.kernel
def add_forward(
    a:wp.array2d(dtype=float),
    b:wp.array2d(dtype=float),
    y:wp.array2d(dtype=float),
    dim:int,
):
    tid=wp.tid()
    row=tid//dim
    col=tid-row*dim
    y[row,col]=a[row,col]+b[row,col]


@wp.kernel
def concat2_forward(
    a:wp.array2d(dtype=float),
    b:wp.array2d(dtype=float),
    y:wp.array2d(dtype=float),
    a_dim:int,
    b_dim:int,
):
    tid=wp.tid()
    out_dim=a_dim+b_dim
    row=tid//out_dim
    col=tid-row*out_dim
    if col<a_dim:
        y[row,col]=a[row,col]
    else:
        y[row,col]=b[row,col-a_dim]


@wp.kernel
def masked_attention_forward(
    query:wp.array2d(dtype=float),
    key:wp.array2d(dtype=float),
    value:wp.array2d(dtype=float),
    mask:wp.array2d(dtype=int),
    output:wp.array2d(dtype=float),
    max_context:int,
    head_count:int,
    key_dim:int,
    value_dim:int,
):
    tid=wp.tid()
    value_width=head_count*value_dim
    target=tid//value_width
    local=tid-target*value_width
    head=local//value_dim
    value_col=local-head*value_dim
    q_base=head*key_dim
    v_base=head*value_dim
    score_max=float(-3.4028234663852886e38)
    valid_count=int(0)
    for context_slot in range(max_context):
        if mask[target,context_slot]!=0:
            edge=target*max_context+context_slot
            score=float(0.0)
            for k in range(key_dim):
                score+=query[target,q_base+k]*key[edge,q_base+k]
            score=score/wp.sqrt(float(key_dim))
            score_max=wp.max(score_max,score)
            valid_count+=1
    if valid_count==0:
        output[target,local]=0.0
        return
    denominator=float(0.0)
    numerator=float(0.0)
    for context_slot in range(max_context):
        if mask[target,context_slot]!=0:
            edge=target*max_context+context_slot
            score=float(0.0)
            for k in range(key_dim):
                score+=query[target,q_base+k]*key[edge,q_base+k]
            score=score/wp.sqrt(float(key_dim))
            weight=float(wp.exp(score-score_max))
            denominator+=weight
            numerator+=weight*value[edge,v_base+value_col]
    output[target,local]=numerator/wp.max(denominator,1.0e-20)


class Linear:
    def __init__(self,in_dim,out_dim,device,rng=None,zero=False):
        self.in_dim=int(in_dim)
        self.out_dim=int(out_dim)
        self.device=wp.get_device(device)
        if rng is None:
            rng=np.random.default_rng()
        if zero:
            weight=np.zeros((self.in_dim,self.out_dim),dtype=np.float32)
        else:
            scale=math.sqrt(2.0/float(self.in_dim+self.out_dim))
            weight=rng.normal(0.0,scale,size=(self.in_dim,self.out_dim)).astype(np.float32)
        bias=np.zeros(self.out_dim,dtype=np.float32)
        self.weight=wp.array(weight,dtype=float,device=self.device,requires_grad=True)
        self.bias=wp.array(bias,dtype=float,device=self.device,requires_grad=True)

    def parameters(self):
        return [self.weight,self.bias]

    def forward(self,x,batch_size):
        y=wp.empty(
            (int(batch_size),self.out_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            linear_forward,
            dim=int(batch_size)*self.out_dim,
            inputs=[x,self.weight,self.bias,y,self.in_dim,self.out_dim],
            device=self.device,
        )
        return y


class MLP:
    def __init__(self,dims,device,rng=None,residual_hidden=False,zero_last=False):
        if len(dims)<2:
            raise ValueError("MLP dims must contain at least input and output dims")
        self.dims=tuple(int(dim) for dim in dims)
        self.device=wp.get_device(device)
        self.residual_hidden=bool(residual_hidden)
        self.layers=[]
        for index in range(len(self.dims)-1):
            zero=bool(zero_last and index==len(self.dims)-2)
            self.layers.append(
                Linear(self.dims[index],self.dims[index+1],self.device,rng=rng,zero=zero)
            )

    def parameters(self):
        params=[]
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def _gelu(self,x,batch_size,dim):
        y=wp.empty(
            (int(batch_size),int(dim)),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            gelu2d_forward,
            dim=int(batch_size)*int(dim),
            inputs=[x,y,int(dim)],
            device=self.device,
        )
        return y

    def _add(self,a,b,batch_size,dim):
        y=wp.empty(
            (int(batch_size),int(dim)),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            add_forward,
            dim=int(batch_size)*int(dim),
            inputs=[a,b,y,int(dim)],
            device=self.device,
        )
        return y

    def forward(self,x,batch_size):
        current=x
        current_dim=self.dims[0]
        for index,layer in enumerate(self.layers):
            y=layer.forward(current,batch_size)
            next_dim=layer.out_dim
            if index<len(self.layers)-1:
                y=self._gelu(y,batch_size,next_dim)
                if self.residual_hidden and current_dim==next_dim:
                    y=self._add(current,y,batch_size,next_dim)
            current=y
            current_dim=next_dim
        return current


def concat2(a,b,batch_size,a_dim,b_dim,device):
    out_dim=int(a_dim)+int(b_dim)
    y=wp.empty(
        (int(batch_size),out_dim),
        dtype=float,
        device=wp.get_device(device),
        requires_grad=True,
    )
    wp.launch(
        concat2_forward,
        dim=int(batch_size)*out_dim,
        inputs=[a,b,y,int(a_dim),int(b_dim)],
        device=wp.get_device(device),
    )
    return y


class CrossAttention:
    def __init__(
        self,
        target_dim,
        edge_dim,
        head_count,
        key_dim,
        value_dim,
        output_dim,
        device,
        rng=None,
        use_output_projection=True,
    ):
        self.target_dim=int(target_dim)
        self.edge_dim=int(edge_dim)
        self.head_count=int(head_count)
        self.key_dim=int(key_dim)
        self.value_dim=int(value_dim)
        self.output_dim=int(output_dim)
        self.device=wp.get_device(device)
        self.query=Linear(self.target_dim,self.head_count*self.key_dim,self.device,rng=rng)
        self.key=Linear(self.edge_dim,self.head_count*self.key_dim,self.device,rng=rng)
        self.value=Linear(self.edge_dim,self.head_count*self.value_dim,self.device,rng=rng)
        self.use_output_projection=bool(use_output_projection)
        if self.use_output_projection:
            self.output=Linear(
                self.head_count*self.value_dim,
                self.output_dim,
                self.device,
                rng=rng,
            )
        else:
            if self.head_count*self.value_dim!=self.output_dim:
                raise ValueError("output_dim must equal head_count*value_dim without output projection")
            self.output=None

    def parameters(self):
        params=[]
        params.extend(self.query.parameters())
        params.extend(self.key.parameters())
        params.extend(self.value.parameters())
        if self.output is not None:
            params.extend(self.output.parameters())
        return params

    def forward(self,target_latent,edge_features,mask,target_count,max_context):
        q=self.query.forward(target_latent,target_count)
        k=self.key.forward(edge_features,int(target_count)*int(max_context))
        v=self.value.forward(edge_features,int(target_count)*int(max_context))
        raw=wp.empty(
            (int(target_count),self.head_count*self.value_dim),
            dtype=float,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            masked_attention_forward,
            dim=int(target_count)*self.head_count*self.value_dim,
            inputs=[
                q,k,v,mask,raw,int(max_context),self.head_count,
                self.key_dim,self.value_dim
            ],
            device=self.device,
        )
        if self.output is None:
            return raw
        return self.output.forward(raw,target_count)
