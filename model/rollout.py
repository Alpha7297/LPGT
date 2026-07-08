import os
import sys

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
WARP_CACHE_DIR=os.path.join(ROOT,"outputs","warp_cache")
os.environ.setdefault("WARP_CACHE_PATH",WARP_CACHE_DIR)

import warp as wp


if ROOT not in sys.path:
    sys.path.insert(0,ROOT)
try:
    wp.config.kernel_cache_dir=WARP_CACHE_DIR
except AttributeError:
    pass

from model import train


DEVICE="cuda:0"
MAX_EPOCHS=30000
CHECKPOINT_INTERVAL=500
LOSS_WEIGHTS=(1.0,1.0,1.0)
MINIBATCH_SIZE=1


def run(
    max_epochs=MAX_EPOCHS,
    save_interval=CHECKPOINT_INTERVAL,
    loss_weights=LOSS_WEIGHTS,
    seed=train.SEED,
    device=DEVICE,
    minibatch_size=MINIBATCH_SIZE,
):
    train.ROLLOUT_STEPS=5
    train.WARMUP_EPOCHS=0
    return train.train_rollout(
        max_epochs=int(max_epochs),
        save_interval=int(save_interval),
        loss_weights=loss_weights,
        seed=int(seed),
        device=device,
        minibatch_size=int(minibatch_size),
    )


if __name__=="__main__":
    run()
