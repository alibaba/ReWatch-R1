nnodes=${nnodes:-1}

python -m verl.trainer.main \
    config=configs/config.yaml \
    trainer.nnodes=${nnodes}