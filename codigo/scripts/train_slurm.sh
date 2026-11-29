#!/bin/bash

#SBATCH --job-name TFG_train              # Nombre del proceso
#SBATCH --partition dios                  # Cola para ejecutar (dios, dgx, dgx2)
#SBATCH --gres=gpu:1                      # Numero de gpus a usar

export PATH="/opt/anaconda/anaconda3/bin:$PATH"
export PATH="/opt/anaconda/bin:$PATH"
eval "$(conda shell.bash hook)"
conda activate /mnt/homeGPU/$USER/envs/tfg

cd /mnt/homeGPU/$USER/TFG/codigo

python src/train.py

mail -s "Proceso finalizado" TUEMAIL@gmail.com <<< "El proceso ha finalizado"
