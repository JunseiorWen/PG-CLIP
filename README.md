# PG-CLIP
Code for papaer *PG-CLIP: Zero-Shot Anomaly Detection via Progressively-Guided CLIP with Fine-grained Prompts*

<h3>The proposed framework</h3>

![framework](asset/framework.png)


## Getting Started
<h3>1.Installation</h3>

```bash
git clone https://github.com/JunseiorWen/PG-CLIP.git
cd PG-CLIP
conda create -n pgclip python=3.11 -y
conda activate pgclip
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
cd method/GroundingDINO
pip install -e . 
```

<h3>2.Datasets</h3>

Our experiments are performed on six industrial defect detection datasets (MVTec AD, VisA, BTAD, MPDD, DAGM, DTD-Synthetic) and seven medical anomaly detection datasets (Br35H, BrainMRI, HeadCT, ColonDB, ClinicDB, ISIC, TN3K). Access to these datasets is provided in the Dataset Preparation section of [AdaCLIP](https://github.com/caoyunkang/AdaCLIP). We will organize the detailed acquisition information for each dataset upon formal acceptance of this paper.

<h3>3.Training & Evaluation</h3>

<h3>Train</h3>

```bash
# pre-trained on MVtec and colondb
CUDA_VISIBLE_DEVICES=0 nohup python train.py --save_fig False --training_data mvtec colondb --testing_data visa > log/train.log 2>&1 &

# pre-trained on Visa and Clinicdb
CUDA_VISIBLE_DEVICES=0 nohup python train.py --save_fig False --training_data visa clinicdb --testing_data mvtec > log/train2.log 2>&1 &
```

<h3>Test</h3>

```bash
#without GroundingDINO
CUDA_VISIBLE_DEVICES=0 python test.py --testing_model dataset --ckt_path $save_path --save_fig False --ifdino False --testing_data $dataset

#use GroundingDINO
CUDA_VISIBLE_DEVICES=0 python test.py --testing_model dataset --ckt_path $save_path --save_fig False --ifdino True --grounded_checkpoint $dino_weight --testing_data $dataset
```

<h3>Weights</h3>

Two testable checkpoints of PG-CLIP are available at the link below: [BaiduDrive](https://pan.baidu.com/s/1jS25m_451598I_UOi-Uuug?pwd=e8ux)


The GroundingDINO model can be found at the link: [BaiduDrive](https://pan.baidu.com/s/1iu6oEfSQySmg9uesMVA9rg?pwd=34n1)


## Results
<h3>The visulization of the results</h3>

![visualization](asset/visualization.png)

<h3>Comparison of image-level metrics (AUROC, F1-Max, AP) across different ZSAD methods</h3>

![metric1](asset/metric1.png)

<h3>Comparison of pixel-level metrics (AUROC, F1-Max, AP) across different ZSAD methods</h3>

![metric2](asset/metric2.png)


The full source code will be made publicly available after acceptance

