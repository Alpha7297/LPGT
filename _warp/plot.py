import os

import imageio.v2 as imageio
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


INPUT_PATH="outputs/APIC.npz"
OUTPUT_PATH="outputs/videos/APIC.mp4"
FPS=60
RES=800
POINT_SIZE=1.0
POINT_COLOR="#66CCFF"


def save_video(npz_path=INPUT_PATH,video_path=OUTPUT_PATH,fps=FPS):
    os.makedirs(os.path.dirname(video_path) or ".",exist_ok=True)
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
            c=POINT_COLOR,
            linewidths=0.0,
        )
        frame_text=ax.text(
            0.02,
            0.96,
            "frame 0",
            color="white",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        writer=imageio.get_writer(video_path,fps=fps,codec="libx264",quality=8)
        try:
            for step in range(particle_frames.shape[0]):
                scatter.set_offsets(particle_frames[step])
                frame_text.set_text(f"frame {step}")
                fig.canvas.draw()
                frame=np.asarray(fig.canvas.buffer_rgba(),dtype=np.uint8)[...,:3].copy()
                writer.append_data(frame)
                if (step+1)%60==0 or step+1==particle_frames.shape[0]:
                    print(f"write frame {step+1}/{particle_frames.shape[0]}")
        finally:
            writer.close()
            plt.close(fig)
    return video_path


if __name__=="__main__":
    save_video()
