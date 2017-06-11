DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
export GADEI_HOME=$DIR
export GADEI_USER_HOME=${GADEI_HOME}/user/c/
if  [ x$NLC_PLATFORM == "xlocal" ] 
then
     echo "local"
     export TORCH_HOME=/home/weiz/torch/distro/install
     export CUDA_HOME=/usr/local/cuda-7.0

elif [ x$NLC_PLATFORM == "xMAC" ] 
then
     echo "MAC"
     export TORCH_HOME=/Users/weiz/torch/install
     export CUDA_HOME=/Developer/NVIDIA/CUDA-8.0
elif [ x$NLC_PLATFORM == "xx1" ] 
then
     echo "X1 Carbon"
     export TORCH_HOME=/home/wei/torch/install/
     export CUDA_HOME=/usr/local/cuda-8.0/
elif [ x$NLC_PLATFORM == "xt1" ] 
then
     echo "t1 POWER cluster"
     #export TORCH_HOME=/opt/DL/torch/
     export TORCH_HOME=/home/mfeng/torch/install
     export CUDA_HOME=/usr/local/cuda-8.0/
elif [ x$NLC_PLATFORM == "xt3" ] 
then
     echo "t3 POWER cluster"
     export TORCH_HOME=/opt/DL/torch/
     export CUDA_HOME=/usr/local/cuda-8.0/
elif [ x$NLC_PLATFORM == "xdigits" ] 
then
     echo "digits"
     #export TORCH_HOME=/home/minwei/torch/install/
     export TORCH_HOME=/raid/weiz/torch/install/
     export CUDA_HOME=/usr/local/cuda-8.0/
elif [ x$NLC_PLATFORM == "xdyce" ] 
then
     echo "dyce"
     export TORCH_HOME=/mnt/nfs/nfsshare/user_homes/weiz/torch/install/
     export CUDA_HOME=/usr/local/cuda-8.0/
elif [ x$NLC_PLATFORM == "xbluej" ] 
then
     echo "bluej"
     export TORCH_HOME=/home/mfeng/torch/install/
     export CUDA_HOME=/usr/local/cuda/
elif [ x$NLC_PLATFORM == "xk80_16" ]
then
     echo "k80-16 softlayer"
     export TORCH_HOME=/torch/install/
     export CUDA_HOME=/usr/local/cuda/
elif [ x$NLC_PLATFORM == "xres92" ]
then
     echo "res92 cluster"
     export TORCH_HOME=/home/weiwisc/torch-distro/install/
     export CUDA_HOME=/usr/local/cuda/
else
     echo "softlayer"
     export TORCH_HOME=/root/torch/install/
     export CUDA_HOME=/usr/local/cuda/
fi
