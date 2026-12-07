# SLT_26_284

This repository contains two implementations each exploiting a separate decoder for single speaker text-to-speech experiments. Each implementation has its own code environment saved as module.yml right under each top level folder. 
## Three top level folders for two implementations

| [EXPs_Grad_TTS_decoder](EXPs_Grad_TTS_decoder/) | 
| [EXPs_SGMSEpls_decoder](EXPs_SGMSEpls_decoder/) | 
| [sgmse](sgmse/) | 

EXPs_Grad_TTS_decoder and EXPs_SGMSEpls_decode are two repo each containing an implementaion exploiting a separate decoder for single speaker text-to-speech experiments.  Each implementation has its own code environment saved as module.yml right under each top level folder. sgmse is the modified code of [NCSN_v2](https://github.com/sp-uhh/sgmse/blob/main/sgmse/backbones/ncsnpp_v2.py) 

```text
SLT_26_284/
├── README.md
├── sgmse
├── EXPs_Grad_TTS_decoder/
│   ├── module.yml
│   ├── add/
│   ├── blur/
│   ├── fm/
│   ├── levy/
│   ├── mask/
│   ├── product/
│   └── score/
└── EXPs_SGMSEpls_decoder/
    ├── module.yml
    ├── add/
    ├── blur/
    ├── fm/
    ├── levy/
    ├── mask/
    ├── product/
    └── score/
```


## Running experiments

1. Create the environment for the chosen decoder. When create env for EXPs_SGMSEpls_decoder, replace CUDA124_sgmsetts/lib/python3.11/site-packages/sgmse with the sgmse folder right under SLT_26_284 folder to use a smaller version of the NCSNpp_v2.
2. Enter its experiment variant directory, such as `EXPs_Grad_TTS_decoder/add/` or `EXPs_SGMSEpls_decoder/add/`.
3. Configure dataset paths, checkpoint paths, and output locations in the variant's configuration files and scripts.
4. Review `run.sh`, `inference.sh`, and the available metric scripts for the experiment. Adapt cluster-specific modules, Slurm settings, and absolute paths to your system.

## Data and checkpoints

[Download model checkpoints from Google Drive](https://drive.google.com/drive/folders/1wwiHbAnYU7OO7Wj7gasy_ZGncf8rfpF3?usp=sharing).

