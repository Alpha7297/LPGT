## Phase 6实验设计

周期性边界:

$$
u(x,0,t)=u(x,1,t)\\
u(0,y,t)=u(1,y,t)\\
p(x,0,t)=p(x,1,t)\\
p(0,y,t)=p(1,y,t)
$$

初始流体速度为

$$
u=u_0(\sin{2\pi x}\cos{2\pi y},-\cos{2\pi x}\sin{2\pi y})
$$

初始压强分布为

$$
p=-\frac{\rho_0 u_0^2}{4}(\cos{4\pi x}+\cos{4\pi y})
$$

一定时间演化后

$$
u=u_0\mathrm{e}^{-8\pi^2\nu t}(\sin{2\pi x}\cos{2\pi y},-\cos{2\pi x}\sin{2\pi y})\\
p=-\frac{\rho_0 u_0^2}{4}(\cos{4\pi x}+\cos{4\pi y})e^{-16\pi^2\nu t}
$$

### 实验统计结果

每个实验都包含几个结果

速度平均L2误差，格点密度L2误差，振幅，残差

其中振幅和残差定义为

$$
v_0=(\sin{2\pi x}\cos{2\pi y},-\cos{2\pi x}\sin{2\pi y})\\
\mathrm{amp}=\sum (v_0\cdot v_i)/\sum(v_0\cdot v_0)\\
\mathrm{residual}=\sqrt{\sum(v_i-\mathrm{amp}\cdot v_0)^2/\sum(\mathrm{amp}\cdot v_0)^2}
$$

物理意义为，振幅是实验速度投影到理论结果的振幅，残差为实验速度中除了理论的部分，混入了多少其他成分。