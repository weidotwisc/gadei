rm -fr /tmp/shm/
mkdir -p /tmp/shm
rm -fr ./ps.result.txt
rm -fr ./test.result.txt
rm -fr *.stderr *.stdout
export LUA_CPATH="$GADEI_HOME/lib/?.so;$GADEI_HOME/lua/gadei/?.so;"$LUA_CPATH
export LUA_PATH="$GADEI_HOME/lua/?/init.lua;"$LUA_PATH
export LD_LIBRARY_PATH="$GADEI_HOME/lib/":$LD_LIBRARY_PATH

#export conf_file=/raid/weiz/gadei_ibm/gadei/gadeimodelavg/jewel_mavg.conf
export conf_file=./jewel_mavg_E200.conf
export num_epoch=200
export ci=100
# launcher
$GADEI_USER_HOME/launchermain $conf_file

# ps
$GADEI_USER_HOME/psmain $conf_file > ./ps.result.stdout 2> ps.result.stderr &

# worker
#cnn.lua -batchSize 16 -type cuda -batchSizeTest 1 -trainFile NLC_data/yelp/train_500k -validFile NLC_data/yelp/valid_2000 -testFile NLC_data/yelp/test_2000 -embeddingFile NLC_data/filtered.vectors100.txt -numLabels 5
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding -numLabels 311  -type cuda -epoch $num_epoch -gadeiConf $conf_file -gadeiLid 0 -gpuID 1 -gadeiSolver MAVG -gadeiCI $ci > lid-0.stdout 2> lid-0.stderr &
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding  -numLabels 311 -type cuda -epoch $num_epoch -gadeiConf $conf_file -gadeiLid 1 -gpuID 2 -gadeiSolver MAVG -gadeiCI $ci > lid-1.stdout 2> lid-1.stderr &
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding -numLabels 311  -type cuda -epoch $num_epoch -gadeiConf $conf_file -gadeiLid 2 -gpuID 3 -gadeiSolver MAVG -gadeiCI $ci > lid-2.stdout 2> lid-2.stderr &
th cnn.lua -batchSize 2 -type cuda -batchSizeTest 32 -trainFile /home/minwei/NLC_data/jewel_train -testFile /home/minwei/NLC_data/jewel_test -validFile /home/minwei/NLC_data/jewel_valid -embeddingFile /home/minwei/NLC_data/embedding  -numLabels 311 -type cuda -epoch $num_epoch -gadeiConf $conf_file -gadeiLid 3 -gpuID 4 -gadeiSolver MAVG -gadeiCI $ci > lid-3.stdout 2> lid-3.stderr &

