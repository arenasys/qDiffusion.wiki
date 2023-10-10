## Ubuntu 22
Confirmed working ROCm setup for a fresh 22.04.3 install:
```
cd ~
sudo apt install curl libxcb-xinerama0 libstdc++-12-dev
wget https://repo.radeon.com/amdgpu-install/23.20/ubuntu/jammy/amdgpu-install_5.7.50700-1_all.deb
sudo apt install ./amdgpu-install_5.7.50700-1_all.deb
sudo amdgpu-install --usecase=hip
sudo usermod -a -G render,video $LOGNAME
```
Then **REBOOT** and install qDiffusion like normal.