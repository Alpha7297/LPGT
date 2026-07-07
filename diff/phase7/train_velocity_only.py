import os

import train


RUN_NAME="phase7_velocity_only"
OUTPUT_DIR=os.path.join(train.ROOT_DIR,"outputs",RUN_NAME)
CHECKPOINT_DIR=os.path.join(OUTPUT_DIR,"checkpoints")

train.OUTPUT_DIR=OUTPUT_DIR
train.CHECKPOINT_DIR=CHECKPOINT_DIR
train.LOG_PATH=os.path.join(OUTPUT_DIR,"train_log.jsonl")
train.STATE_PATH=os.path.join(OUTPUT_DIR,"state.json")
train.CONTROL_PATH=os.path.join(OUTPUT_DIR,"control.json")
train.PHASE7_PHASE1_LATEST=os.path.join(CHECKPOINT_DIR,"phase1_latest.npz")
train.PHASE7_PHASE2_LATEST=os.path.join(CHECKPOINT_DIR,"phase2_latest.npz")
os.makedirs(CHECKPOINT_DIR,exist_ok=True)

if not os.path.exists(train.CONTROL_PATH):
    train.write_json(
        train.CONTROL_PATH,
        {
            "stop":False,
            "save_now":False,
            "K":2,
            "lr":1.0e-4,
            "mode":"joint",
            "auto":False,
            "note":"velocity-only phase7 restart",
        },
    )

train.train(max_updates=5000)
