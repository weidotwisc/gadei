rm -fr /tmp/shm/cifar
mkdir -p /tmp/shm
rm -fr ./ps.result.txt
rm -fr ./test.result.txt
rm -fr ./*std*
export LUA_CPATH="$GADEI_HOME/lib/?.so;$GADEI_HOME/lua/gadei/?.so;"$LUA_CPATH
export LUA_PATH="$GADEI_HOME/lua/?/init.lua;"$LUA_PATH
export LD_LIBRARY_PATH="$GADEI_HOME/lib/":$LD_LIBRARY_PATH

# launcher
$GADEI_USER_HOME/launchermain ./cifar_ipc.conf

# ps
($GADEI_USER_HOME/psmain ./cifar_ipc.conf > ./ps.stdout) &> ./ps.stderr &

# worker
(OMP_NUM_THREADS=1 th yf_train.lua    --max_epoch 1 --batchSize 128 --epoch_step 25 --model vgg_bn_drop -s logs/vgg2_0 --type cuda --gadei_conf ./cifar_ipc.conf --gadei_lid 0 --gpu_id 1 > lid-0.stdout) &> lid-0.stderr &
(OMP_NUM_THREADS=1 th yf_train.lua    --max_epoch 1 --batchSize 128 --epoch_step 25 --model vgg_bn_drop -s logs/vgg2_1 --type cuda --gadei_conf ./cifar_ipc.conf --gadei_lid 1 --gpu_id 2 > lid-1.stdout) &> lid-1.stderr &
(OMP_NUM_THREADS=1 th yf_train.lua    --max_epoch 1 --batchSize 128 --epoch_step 25 --model vgg_bn_drop -s logs/vgg2_0 --type cuda --gadei_conf ./cifar_ipc.conf --gadei_lid 2 --gpu_id 3 > lid-2.stdout) &> lid-2.stderr &
(OMP_NUM_THREADS=1 th yf_train.lua    --max_epoch 1 --batchSize 128 --epoch_step 25 --model vgg_bn_drop -s logs/vgg2_1 --type cuda --gadei_conf ./cifar_ipc.conf --gadei_lid 3 --gpu_id 4 > lid-3.stdout) &> lid-3.stderr &

## --load /raid/weiz/cifar.e1.model.net
