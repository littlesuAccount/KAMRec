## Dataset
```
We conducted experiments on three publicly available real-world recommendation datasets from the Amazon platform:
Baby, Sports, and Clothing. Each dataset contains item-side multimodal information (image and text), along with collaborative information and user ratings.

Due to the large file size, please download it via the link below, and create a /data folder in the root directory, then place the downloaded dataset files into it.
https://drive.google.com/drive/folders/1ahKhOfCVyKqQg0cOXmHKC9InRRrVYZuB?usp=drive_link

```

## Environment Requirements

The main environment dependencies are listed below：

| Component         | Version         |
|-------------------|-----------------|
| Python            | 3.7.12          |
| CUDA              | 11.3            |
| GPU               | NVIDIA RTX 4090 |
| PyTorch           | 1.12.1          |
| PyTorch Geometric | 2.3.1           |
| DGL               | 1.1.1+cu113     |
| NumPy             | 1.21.5          |
| SciPy             | 1.7.3           |
| Scikit-learn      | 1.0.2           |



## RUN

```bash
# Run the following command:

#baby：
python main.py --gpu 4 --seed 1 --dataset baby --trans_fusion_reg 1.5e-2 --rl_reward_scale 10 --diff_weight 1.2

#sports：
python main.py --gpu 1 --seed 1 --dataset sports --rl_reward_scale 4 --res 0.15 --steps 350

#clothing：
python main.py --gpu 1 --seed 1 --dataset clothing --diff_weight 0.9 --trans_reg 5e-3 --trans_fusion_reg 5e-3 --steps 150

```

