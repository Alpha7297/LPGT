import os


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATPLOTLIB_CACHE_PATH=os.path.join(ROOT_DIR,"outputs","matplotlib_cache")
os.makedirs(MATPLOTLIB_CACHE_PATH,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",MATPLOTLIB_CACHE_PATH)

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pysplashsurf


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


INPUT_PATH=os.path.join(ROOT_DIR,"outputs","3D","falling_block_particles.npz")
VIDEO_DIR=os.path.join(ROOT_DIR,"outputs","videos")
FRAME_DIR=os.path.join(ROOT_DIR,"outputs","3D","frames")
PARTICLE_VIDEO_PATH=os.path.join(VIDEO_DIR,"falling_block_particles.mp4")
SURFACE_VIDEO_PATH=os.path.join(VIDEO_DIR,"falling_block_surface.mp4")

FPS=60
FIG_SIZE=(8.0,8.0)
DPI=120
DOMAIN_MIN=0.0
DOMAIN_MAX=100.0
BORDER_MIN=3.0
BORDER_MAX=97.0
PARTICLE_POINT_SIZE=0.05
MAX_RENDER_PARTICLES=120000
SURFACE_MAX_PARTICLES=120000
SURFACE_PARTICLE_RADIUS=0.5
SURFACE_SMOOTHING_LENGTH=2.5
SURFACE_CUBE_SIZE=1.2
SURFACE_ISO=0.52
SURFACE_SMOOTHING_ITERS=4
SURFACE_ALPHA=0.9
SURFACE_STRIDE=1
VIEW_ELEV=18.0
VIEW_AZIM=-62.0
BORDER_COLOR="#F2F5F7"
BORDER_LINEWIDTH=1.8
BORDER_ALPHA=0.95


def frame_keys(data):
    keys=[
        key for key in data.files
        if key.startswith("particle_pos_")
    ]
    return sorted(keys)


def sample_particles(positions,max_particles):
    if positions.shape[0]<=max_particles:
        return positions,1.0
    rng=np.random.default_rng(0)
    indices=rng.choice(positions.shape[0],size=max_particles,replace=False)
    indices.sort()
    sampled=positions[indices]
    radius_scale=(positions.shape[0]/float(sampled.shape[0]))**(1.0/3.0)
    return sampled,radius_scale


def sample_particle_positions(positions,max_particles):
    sampled,_=sample_particles(positions,max_particles)
    return sampled


def setup_axis(ax):
    ax.set_xlim(DOMAIN_MIN,DOMAIN_MAX)
    ax.set_ylim(DOMAIN_MIN,DOMAIN_MAX)
    ax.set_zlim(DOMAIN_MIN,DOMAIN_MAX)
    ax.set_box_aspect((1.0,1.0,1.0))
    ax.view_init(elev=VIEW_ELEV,azim=VIEW_AZIM)
    ax.set_axis_off()


def draw_box_frame(ax):
    lo=BORDER_MIN
    hi=BORDER_MAX
    corners=np.asarray(
        [
            [lo,lo,lo],
            [hi,lo,lo],
            [hi,hi,lo],
            [lo,hi,lo],
            [lo,lo,hi],
            [hi,lo,hi],
            [hi,hi,hi],
            [lo,hi,hi],
        ],
        dtype=np.float32,
    )
    edges=(
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7),
    )
    for start,end in edges:
        p0=corners[start]
        p1=corners[end]
        ax.plot(
            [p0[0],p1[0]],[p0[2],p1[2]],[p0[1],p1[1]],
            color=BORDER_COLOR,linewidth=BORDER_LINEWIDTH,
            alpha=BORDER_ALPHA,
        )


def figure_frame(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba(),dtype=np.uint8)[...,:3].copy()


def save_particle_video(input_path=INPUT_PATH,video_path=PARTICLE_VIDEO_PATH):
    os.makedirs(VIDEO_DIR,exist_ok=True)
    with np.load(input_path) as data:
        keys=frame_keys(data)
        if not keys:
            raise ValueError(f"Missing particle_pos frames in {input_path}")
        fig=plt.figure(figsize=FIG_SIZE,dpi=DPI,facecolor="black")
        ax=fig.add_subplot(111,projection="3d",facecolor="black")
        setup_axis(ax)
        writer=imageio.get_writer(video_path,fps=FPS,codec="libx264",quality=8)
        try:
            for frame,key in enumerate(keys):
                ax.cla()
                setup_axis(ax)
                draw_box_frame(ax)
                positions=sample_particle_positions(data[key],MAX_RENDER_PARTICLES)
                ax.scatter(
                    positions[:,0],positions[:,2],positions[:,1],
                    s=PARTICLE_POINT_SIZE,c="#68B7FF",alpha=0.72,
                    linewidths=0.0,depthshade=False,
                )
                ax.text2D(
                    0.03,0.95,f"frame {frame+1}/{len(keys)}",
                    transform=ax.transAxes,color="white",
                )
                writer.append_data(figure_frame(fig))
                if (frame+1)%10==0 or frame+1==len(keys):
                    print(f"particle_video={frame+1}/{len(keys)}")
        finally:
            writer.close()
            plt.close(fig)
    print(f"saved={video_path}")
    return video_path


def mesh_from_result(result):
    if isinstance(result,tuple):
        result=result[0]
    if hasattr(result,"mesh"):
        return result.mesh
    return result


def largest_triangle_component(triangles):
    if triangles.shape[0]==0:
        return triangles
    parent=np.arange(triangles.shape[0],dtype=np.int32)

    def find(value):
        while parent[value]!=value:
            parent[value]=parent[parent[value]]
            value=parent[value]
        return value

    edge_owner={}
    for triangle_id,triangle in enumerate(triangles):
        edges=(
            (triangle[0],triangle[1]),
            (triangle[1],triangle[2]),
            (triangle[2],triangle[0]),
        )
        for start,end in edges:
            start=int(start)
            end=int(end)
            if start>end:
                start,end=end,start
            owner=edge_owner.get((start,end))
            if owner is None:
                edge_owner[(start,end)]=triangle_id
            else:
                root_a=find(triangle_id)
                root_b=find(owner)
                if root_a!=root_b:
                    parent[root_a]=root_b
    counts={}
    roots=np.empty(triangles.shape[0],dtype=np.int32)
    for triangle_id in range(triangles.shape[0]):
        root=find(triangle_id)
        roots[triangle_id]=root
        counts[root]=counts.get(root,0)+1
    largest=max(counts,key=counts.get)
    return triangles[roots==largest]


def reconstruct_mesh(positions):
    sampled,radius_scale=sample_particles(positions,SURFACE_MAX_PARTICLES)
    sampled=sampled.astype(np.float64)
    particle_radius=SURFACE_PARTICLE_RADIUS*radius_scale
    aabb_pad=(
        2.0*SURFACE_SMOOTHING_LENGTH*particle_radius
        +2.0*particle_radius
    )
    aabb_min=np.maximum(sampled.min(axis=0)-aabb_pad,DOMAIN_MIN).tolist()
    aabb_max=np.minimum(sampled.max(axis=0)+aabb_pad,DOMAIN_MAX).tolist()
    result=pysplashsurf.reconstruction_pipeline(
        sampled,
        particle_radius=particle_radius,
        smoothing_length=SURFACE_SMOOTHING_LENGTH,
        cube_size=SURFACE_CUBE_SIZE,
        iso_surface_threshold=SURFACE_ISO,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        multi_threading=True,
        mesh_cleanup=True,
        decimate_barnacles=True,
        mesh_smoothing_iters=SURFACE_SMOOTHING_ITERS,
    )
    return mesh_from_result(result)


def draw_surface_mesh(ax,positions):
    mesh=reconstruct_mesh(positions)
    vertices=np.asarray(mesh.vertices)
    triangles=np.asarray(mesh.triangles,dtype=np.int64)
    triangles=largest_triangle_component(triangles)
    if vertices.shape[0]>0 and triangles.shape[0]>0:
        polys=vertices[triangles]
        polys=polys[:,:,[0,2,1]]
        collection=Poly3DCollection(
            polys,facecolor="#58B7FF",edgecolor="none",
            alpha=SURFACE_ALPHA,
        )
        ax.add_collection3d(collection)
    return vertices.shape[0],triangles.shape[0]


def save_surface_frame(
    frame_index=0,
    input_path=INPUT_PATH,
    image_path=None,
):
    os.makedirs(FRAME_DIR,exist_ok=True)
    if image_path is None:
        image_path=os.path.join(
            FRAME_DIR,f"falling_block_surface_{frame_index:04d}.png"
        )
    with np.load(input_path) as data:
        keys=frame_keys(data)
        if not keys:
            raise ValueError(f"Missing particle_pos frames in {input_path}")
        key=keys[frame_index]
        fig=plt.figure(figsize=FIG_SIZE,dpi=DPI,facecolor="black")
        ax=fig.add_subplot(111,projection="3d",facecolor="black")
        setup_axis(ax)
        draw_box_frame(ax)
        vertices,triangles=draw_surface_mesh(ax,data[key])
        ax.text2D(
            0.03,0.95,f"surface frame {frame_index+1}/{len(keys)}",
            transform=ax.transAxes,color="white",
        )
        fig.savefig(image_path,facecolor=fig.get_facecolor())
        plt.close(fig)
    print(
        f"saved={image_path},vertices={vertices},triangles={triangles}"
    )
    return image_path


def save_surface_video(input_path=INPUT_PATH,video_path=SURFACE_VIDEO_PATH):
    os.makedirs(VIDEO_DIR,exist_ok=True)
    with np.load(input_path) as data:
        keys=frame_keys(data)[::SURFACE_STRIDE]
        if not keys:
            raise ValueError(f"Missing particle_pos frames in {input_path}")
        fig=plt.figure(figsize=FIG_SIZE,dpi=DPI,facecolor="black")
        ax=fig.add_subplot(111,projection="3d",facecolor="black")
        setup_axis(ax)
        writer=imageio.get_writer(video_path,fps=FPS,codec="libx264",quality=8)
        try:
            for frame,key in enumerate(keys):
                ax.cla()
                setup_axis(ax)
                draw_box_frame(ax)
                draw_surface_mesh(ax,data[key])
                ax.text2D(
                    0.03,0.95,f"surface {frame+1}/{len(keys)}",
                    transform=ax.transAxes,color="white",
                )
                writer.append_data(figure_frame(fig))
                if (frame+1)%10==0 or frame+1==len(keys):
                    print(f"surface_video={frame+1}/{len(keys)}")
        finally:
            writer.close()
            plt.close(fig)
    print(f"saved={video_path}")
    return video_path


def main():
    save_particle_video()
    save_surface_video()


if __name__=="__main__":
    main()
