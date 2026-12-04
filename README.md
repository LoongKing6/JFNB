# JFNB
JFNB
Until the paper is accepted, we are providing a dataset of participants' data：
https://drive.google.com/file/d/1K4uXp_DMbXEGev9JDHdo1e83E0Xjt7S2/view?usp=drive_link


Details about the dataset can be found under “github-pages” in the lower-right corner：
https://loongking6.github.io/JFNB/

Note: The complete RESB dataset and the data_eeg_EMO_Axis dataset (created by concatenating all preprocessed RESB data) will be released once our paper has been accepted.

## Folder Description: 
The ERA_Expert_Ensemble folder contains the training scheme and related model code for the “two-dimensional projection of the five-class probabilities.” Since our design of this training method was primarily inspired by ATDGNN, we mainly compare JFNB with ATDGNN.

The ERA_results file contains all results and the optimal model obtained using our JFNB model under the ERA_Expert_Ensemble training method.

The JFNB folder contains training schemes for the JFNB model in binary, six-class, and seven-class classification tasks, along with comparisons to other models on the ‘RESB’, ‘DEAP’, ‘EEGMAT’, and ‘ISRUC’ datasets.

The JFNB_MIP folder contains training schemes for the JFNB model in binary, six-class, and seven-class classification tasks, along with comparisons to other models on the MIP dataset.


## How to Run:

### ERA_Expert_Ensemble :
1,Training Individual Experts:

python main.py --model 'JFNB'  --mode individual --data-dir data_eeg_EMO_Axis --checkpoint-dir checkpoints --oof-dir oof --geometry-dir subject_geometry

2，Regenerate all subject geometries and shared templates:

python main.py --model 'JFNB' --mode geometry --oof-dir oof --geometry-dir subject_geometry

3，Four Global Ablations in a Single Training Session:

python main.py --model 'JFNB' --mode global --data-dir data_eeg_EMO_Axis --checkpoint-dir checkpoints --oof-dir oof --geometry-dir subject_geometry --run-global-ablations

4，Evaluation of the Four Ablations:

python -m train.evaluate_global_ablations --model-dir checkpoints --data-dir data_eeg_EMO_Axis

5，Known RESB subject reasoning:

python inference.py --model-dir checkpoints --global-checkpoint Global_final.pth --dataset RESB --data-dir data_eeg_EMO_Axis

### JFNB and JFNB_MIP:

Select the task you want to run in `config`, then click “Run” in `main.py`.

python main.py --dataset EMO --model 'JFNB'  --num-class 2  --data-path /home/RESB --label-type A --train_method n_fold  --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset EMO --model 'JFNB'  --num-class 2  --data-path /home/RESB --label-type A --train_method loso    --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset EMO --model 'JFNB'  --num-class 6  --data-path /home/RESB --label-type S --train_method n_fold  --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset EMO --model 'JFNB'  --num-class 6  --data-path /home/RESB --label-type S --train_method loso    --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset EMO --model 'JFNB'  --num-class 7  --data-path /home/RESB --label-type T --train_method n_fold  --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset EMO --model 'JFNB'  --num-class 7  --data-path /home/RESB --label-type T --train_method loso    --graph-type 'fro'  --input-shape' "1,32,2000"

python main.py --dataset DEAP --model 'JFNB'  --num-class 2  --data-path /home/DEAP --label-type A --train_method n_fold  --graph-type 'fro'  --input-shape' "1,32,800"

python main.py --dataset DEAP --model 'JFNB'  --num-class 2  --data-path /home/DEAP --label-type A --train_method loso    --graph-type 'fro'  --input-shape' "1,32,800"

python main.py --dataset EEGMAT --model 'JFNB'  --num-class 2  --data-path /home/EEGMAT --label-type A --train_method loso    --graph-type 'fro'  --input-shape' "1,20,800"

python main.py --dataset ISRUC --model 'JFNB'  --num-class 2  --data-path /home/ISRUC --label-type A --train_method n_fold  --graph-type 'fro'  --input-shape' "1,6,3000"

python main.py --dataset ISRUC --model 'JFNB'  --num-class 2  --data-path /home/ISRUC --label-type A --train_method loso    --graph-type 'fro'  --input-shape' "1,32,3000"

python main.py --dataset MIP --model 'JFNB'  --num-class 2  --data-path /home/multisensory --label-type A --train_method n_fold  --graph-type 'fro'

python main.py --dataset MIP --model 'JFNB'  --num-class 2  --data-path /home/multisensory --label-type A --train_method loso    --graph-type 'fro'


