import os

ROOT_DIR=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MPLCONFIG_DIR=os.path.join(ROOT_DIR,"outputs","matplotlib_cache")
os.environ.setdefault("MPLCONFIGDIR",MPLCONFIG_DIR)
os.makedirs(MPLCONFIG_DIR,exist_ok=True)

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


INPUT_ROOT=os.path.join(ROOT_DIR,"outputs","phase7_velocity_only")
IMAGE_DIR=os.path.join(INPUT_ROOT,"images")
GRID_RESOLUTIONS=(40,44,48,52,56,60,64)
WAVE_NUMBERS=(1,2,3,4,5,6,7,8,9)
METHODS=(
    ("APIC","APIC","#2468B2"),
    ("PolyPIC","PolyPIC","#D18F00"),
    ("phase7VO5000","learned","#2C8C4A"),
)


def wave_dir(wave_number):
    if wave_number==1:
        return os.path.join(INPUT_ROOT,"eval")
    if wave_number==9:
        return os.path.join(INPUT_ROOT,"eval_k9")
    return os.path.join(INPUT_ROOT,"eval_k2_8",f"k{wave_number}")


def load_method_grid(wave_number,method,grid_len):
    path=os.path.join(
        wave_dir(wave_number),f"{method}_{grid_len}_100step.csv"
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path};run eval.py first")
    data=np.genfromtxt(path,names=True)
    return np.atleast_1d(data)


def mean_curve(wave_number,method):
    curves=[]
    times=None
    for grid_len in GRID_RESOLUTIONS:
        data=load_method_grid(wave_number,method,grid_len)
        if times is None:
            times=np.asarray(data["time"],dtype=np.float64)
        curves.append(np.asarray(data["velocity_l2"],dtype=np.float64))
    return times,np.mean(np.stack(curves,axis=0),axis=0)


def save_wave_image(wave_number):
    os.makedirs(IMAGE_DIR,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.2,4.8),dpi=160)
    for method,label,color in METHODS:
        times,values=mean_curve(wave_number,method)
        ax.plot(times,values,linewidth=2.0,label=label,color=color)
    ax.set_title(f"Green-Taylor velocity L2 error,k={wave_number}")
    ax.set_xlabel("time")
    ax.set_ylabel("velocity L2 error")
    ax.grid(True,alpha=0.28)
    ax.legend(frameon=False)
    ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,3))
    fig.tight_layout()
    path=os.path.join(IMAGE_DIR,f"velocity_l2_k{wave_number}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"saved={path}")
    return path


def main():
    for wave_number in WAVE_NUMBERS:
        save_wave_image(wave_number)


if __name__=="__main__":
    main()
