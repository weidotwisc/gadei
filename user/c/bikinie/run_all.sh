pushd ./jewel
export OMP_NUM_THREADS=1
OMP_NUM_THREADS=1 nohup ./run.sh
popd
pushd ./welltok
export OMP_NUM_THREADS=1
OMP_NUM_THREADS=1 nohup ./run.sh
popd
pushd ./yelp
export OMP_NUM_THREADS=1
OMP_NUM_THREADS=1 nohup ./run.sh
