#!/bin/bash

#SBATCH --job-name TFG_train              # Nombre del proceso
#SBATCH --partition dios                  # Cola para ejecutar (dios, dgx, dgx2)
#SBATCH --gres=gpu:1                      # Numero de gpus a usar
#SBATCH --output /mnt/homeGPU/plinari/codigo/slurm-%j.out   # Log de stdout/stderr (%j = id del job)

CODE_DIR=/mnt/homeGPU/plinari/codigo
ENV_DIR=/mnt/homeGPU/plinari/codigo/.venv      # Entorno conda (prefix)

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate "$ENV_DIR"

cd "$CODE_DIR"

# -u: salida sin buffer, para ver el progreso en el log mientras entrena
python -u src/train.py

mail -s "Proceso finalizado" TUEMAIL@gmail.com <<< "El proceso ha finalizado (job $SLURM_JOB_ID)"
