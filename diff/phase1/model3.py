"""Model 3:使用周期 CNN 邻域 context 预测每粒子 affine correction。"""


class Model3:
    name="model3"

    def __init__(self,mlp_factory,cnn_factory,device,seed):
        self.cnn=cnn_factory(
            20,16,device=device,seed=seed
        )
        self.decoder=mlp_factory(
            [32,32,32,4],device=device,seed=seed+100,zero_last=True
        )

    def parameters(self):
        return self.cnn.parameters()+self.decoder.parameters()

    def forward(self,context):
        grid_features=context.grid_features()
        grid_context=self.cnn(grid_features)
        particle_context=context.gather_grid_context(
            grid_context.reshape((context.num_grids,16))
        )
        decoder_input=context.concatenate(
            context.particle_latent,particle_context
        )
        raw_affine=self.decoder(decoder_input)
        particle_affine=context.affine_from_raw(raw_affine)
        grid_momentum,grid_velocity=context.affine_p2g(particle_affine)
        regularizer=context.affine_regularizer(particle_affine)
        return {
            "momentum":grid_momentum,
            "velocity":grid_velocity,
            "regularizer":regularizer,
            "affine":particle_affine,
        }
