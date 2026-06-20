"""Model 1:只根据单粒子 latent 预测局部 affine P2G correction。"""


class Model1:
    name="model1"

    def __init__(self,mlp_factory,device,seed):
        self.decoder=mlp_factory(
            [16,32,32,4],device=device,seed=seed,zero_last=True
        )

    def parameters(self):
        return self.decoder.parameters()

    def forward(self,context):
        raw_affine=self.decoder(context.particle_latent)
        particle_affine=context.affine_from_raw(raw_affine)
        grid_momentum,grid_velocity=context.affine_p2g(particle_affine)
        regularizer=context.affine_regularizer(particle_affine)
        return {
            "momentum":grid_momentum,
            "velocity":grid_velocity,
            "regularizer":regularizer,
            "affine":particle_affine,
        }
