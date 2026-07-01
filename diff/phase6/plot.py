import os

import imageio.v2 as imageio
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT_DIR=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_DIR=os.path.join(ROOT_DIR,"outputs","phase6")
IMAGE_DIR=os.path.join(ROOT_DIR,"outputs","phase6","images")
VIDEO_DIR=os.path.join(ROOT_DIR,"outputs","phase6","videos")
METHODS=("APIC","PolyPIC","learnedPG")
GRID_RESOLUTIONS=(40,52,60,64)
VIDEO_GRID_LEN=64
FPS=60
RES=800
POINT_SIZE=0.6
COLORS={
    "APIC":"#66CCFF",
    "PolyPIC":"#F7D154",
    "learnedPG":"#78D08A",
}
METRICS=(
    ("velocity_l2","Velocity L2 error","velocity_l2.png"),
    ("amp_l2","Amplitude L2 error","amp_l2.png"),
    ("residual","Residual","residual.png"),
)


def save_video(method):
    npz_path=os.path.join(INPUT_DIR,f"{method}_{VIDEO_GRID_LEN}.npz")
    video_path=os.path.join(VIDEO_DIR,f"{method}.mp4")
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Missing {npz_path};run generate.py first")
    os.makedirs(VIDEO_DIR,exist_ok=True)
    with np.load(npz_path) as data:
        particle_frames=data["particle_pos"]
        fig=plt.figure(figsize=(RES/100.0,RES/100.0),dpi=100,facecolor="black")
        ax=fig.add_axes((0.0,0.0,1.0,1.0))
        ax.set_facecolor("black")
        ax.set_xlim(0.0,1.0)
        ax.set_ylim(0.0,1.0)
        ax.set_aspect("equal")
        ax.set_axis_off()
        scatter=ax.scatter(
            particle_frames[0,:,0],
            particle_frames[0,:,1],
            s=POINT_SIZE,
            c=COLORS.get(method,"#66CCFF"),
            linewidths=0.0,
        )
        frame_text=ax.text(
            0.02,0.96,f"{method} step 0",
            color="white",transform=ax.transAxes,ha="left",va="top",
        )
        writer=imageio.get_writer(video_path,fps=FPS,codec="libx264",quality=8)
        try:
            for step in range(particle_frames.shape[0]):
                scatter.set_offsets(particle_frames[step])
                frame_text.set_text(f"{method} step {step}")
                fig.canvas.draw()
                frame=np.asarray(
                    fig.canvas.buffer_rgba(),dtype=np.uint8
                )[...,:3].copy()
                writer.append_data(frame)
                if (step+1)%60==0 or step+1==particle_frames.shape[0]:
                    print(
                        f"video={video_path},frame={step+1}/"
                        f"{particle_frames.shape[0]}"
                    )
        finally:
            writer.close()
            plt.close(fig)
    return video_path


def load_metric_row(method,grid_len):
    csv_path=os.path.join(INPUT_DIR,f"{method}_{grid_len}.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing {csv_path};run generate.py first")
    data=np.genfromtxt(csv_path,names=True)
    return np.atleast_1d(data)[-1]


def save_metric_image(metric,label,filename):
    os.makedirs(IMAGE_DIR,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.0,4.6),dpi=150)
    for method in METHODS:
        values=[
            float(load_metric_row(method,grid_len)[metric])
            for grid_len in GRID_RESOLUTIONS
        ]
        ax.plot(
            GRID_RESOLUTIONS,values,marker="o",linewidth=2.0,
            color=COLORS.get(method),label=method,
        )
    ax.set_xlabel("Grid resolution")
    ax.set_ylabel(label)
    ax.set_xticks(GRID_RESOLUTIONS)
    ax.grid(True,alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    image_path=os.path.join(IMAGE_DIR,filename)
    fig.savefig(image_path)
    plt.close(fig)
    print(f"saved={image_path}")
    return image_path


def save_metric_images():
    for metric,label,filename in METRICS:
        save_metric_image(metric,label,filename)


def main():
    for method in METHODS:
        save_video(method)
    save_metric_images()


if __name__=="__main__":
    main()
