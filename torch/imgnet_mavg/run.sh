#!/bin/bash
rm -fr /tmp/shm/imgnet
mkdir -p /tmp/shm
rm -fr ./*std*


export LUA_CPATH="$GADEI_HOME/lib/?.so;$GADEI_HOME/lua/gadei/?.so;"$LUA_CPATH
export LUA_PATH="$GADEI_HOME/lua/?/init.lua;"$LUA_PATH
export LD_LIBRARY_PATH="$GADEI_HOME/lib/":$LD_LIBRARY_PATH


# Options:
#   -cache         subdirectory in which to save/log experiments [/imagenet/checkpoint/]
#   -data          Home of ImageNet dataset [/imagenet]
#   -manualSeed    Manually set RNG seed [2]
#   -GPU           Default preferred GPU [1]
#   -nGPU          Number of GPUs to use by default [1]
#   -backend       Options: cudnn | nn [cudnn]
#   -nDonkeys      number of donkeys to initialize (data loading threads) [2]
#   -imageSize     Smallest side of the resized image [256]
#   -cropSize      Height and Width of image crop to be used as input layer [224]
#   -nClasses      number of classes in the dataset [1000]
#   -nEpochs       Number of total epochs to run [55]
#   -epochSize     Number of batches per epoch [10000]
#   -epochNumber   Manual epoch number (useful on restarts) [1]
#   -batchSize     mini-batch size (1 = pure stochastic) [128]
#   -LR            learning rate; if set, overrides default LR/WD recipe [0]
#   -momentum      momentum [0.9]
#   -weightDecay   weight decay [0.0005]
#   -netType       Options: alexnet | overfeat | alexnetowtbn | vgg | googlenet [alexnetowtbn]
#   -retrain       provide path to model to retrain with [none]
#   -optimState    provide path to an optimState to reload from [none]
#   -flattenParams use -flattenParams for DataParallelTable [false]
#   -usenccl       use -usenccl for DataParallelTable [false]


# launcher                                                                                                                                                                                                                                 
$GADEI_USER_HOME/launchermain ./imgnet_ipc.conf

# ps                                                                                                                                                                                                                                         
($GADEI_USER_HOME/psmain ./imgnet_ipc.conf > ./ps.stdout) &> ./ps.stderr &


(th main.lua -data /data/imagenet -cache ./exp -GPU 1 -nDonkeys 8 -nEpochs 55 -batchSize 128 -epochSize 10000 -netType alexnetowtbn -gadei_conf ./imgnet_ipc.conf -gadei_lid 0 > lid-0.stdout) &> ./lid-0.stderr &
(th main.lua -data /data/imagenet -cache ./exp -GPU 2 -nDonkeys 8 -nEpochs 55 -batchSize 128 -epochSize 10000 -netType alexnetowtbn -gadei_conf ./imgnet_ipc.conf -gadei_lid 1 > lid-1.stdout) &> ./lid-1.stderr &
(th main.lua -data /data/imagenet -cache ./exp -GPU 3 -nDonkeys 8 -nEpochs 55 -batchSize 128 -epochSize 10000 -netType alexnetowtbn -gadei_conf ./imgnet_ipc.conf -gadei_lid 2 > lid-2.stdout) &> ./lid-2.stderr &
(th main.lua -data /data/imagenet -cache ./exp -GPU 4 -nDonkeys 8 -nEpochs 55 -batchSize 128 -epochSize 10000 -netType alexnetowtbn -gadei_conf ./imgnet_ipc.conf -gadei_lid 3 > lid-3.stdout) &> ./lid-3.stderr &
