rm -fr /tmp/shm/yelp
mkdir -p /tmp/shm
rm -fr ./ps.result.txt
rm -fr ./test.result.txt
# launcher
$GADEI_USER_HOME/launchermain ./yelp_ipc.conf

# ps
nohup $GADEI_USER_HOME/psmain yelp_ipc.conf > ./ps.result.txt &

# worker
nohup $GADEI_USER_HOME/learnermain yelp_ipc.conf 0 &
nohup $GADEI_USER_HOME/learnermain yelp_ipc.conf 1 &
nohup $GADEI_USER_HOME/learnermain yelp_ipc.conf 2 &
nohup $GADEI_USER_HOME/learnermain yelp_ipc.conf 3 &

# tester
nohup $GADEI_USER_HOME/testermain yelp_ipc.conf > ./test.result.txt 
