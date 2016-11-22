rm -fr /tmp/shm/jewel
mkdir -p /tmp/shm
rm -fr ./ps.result.txt
rm -fr ./test.result.txt
rm -fr *.stderr *.stdout
export LUA_CPATH="$GADEI_HOME/lib/?.so;$GADEI_HOME/lua/gadei/?.so;"$LUA_CPATH
export LUA_PATH="$GADEI_HOME/lua/?/init.lua;"$LUA_PATH
export LD_LIBRARY_PATH="$GADEI_HOME/lib/":$LD_LIBRARY_PATH

# launcher
$GADEI_USER_HOME/launchermain ./jewel_ipc.conf

# ps
$GADEI_USER_HOME/psmain ./jewel_ipc.conf > ./ps.result.stdout &> ps.result.stderr &

# worker
#cnn.lua -batchSize 16 -type cuda -batchSizeTest 1 -trainFile NLC_data/yelp/train_500k -validFile NLC_data/yelp/valid_2000 -testFile NLC_data/yelp/test_2000 -embeddingFile NLC_data/filtered.vectors100.txt -numLabels 5
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding -numLabels 311  -type cuda -gadeiConf $GADEI_HOME"/torch/nlc/jewel_ipc.conf" -gadeiLid 0 -gpuID 1 > lid-0.stdout 2> lid-0.stderr &
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding  -numLabels 311 -type cuda -gadeiConf $GADEI_HOME"/torch/nlc/jewel_ipc.conf" -gadeiLid 1 -gpuID 2 > lid-1.stdout 2> lid-1.stderr &

