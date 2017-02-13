#!/bin/bash


# step 1 test if there are the right number of arguments 
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 data_dir workload num_of_gpus solver_type" >&2
    exit 1
fi
data_dir=$1
workload=$2
num_of_gpus=$3
solver_type=$4

# step 3 sweep through the parameter search space
timestamp=`date +"%Y-%m-%d-%T"`
rm -fr ${timestamp}.LOG
echo "START" >> ${timestamp}.LOG

# this script sweeps through grid-search to report ASGD and MAVG performance w/ NLC dataset
L_array=(16 8 4 2)
#ci_array=(128 64 32 16 8 4 2 1)
ci_array=(1,10)
mul_array=(4,16,64)
for l in ${L_array[@]}; do
    for mul in ${mul_array[@]}; do
	for ci in ${ci_array[@]}; do
	    echo "------" >> ${timestamp}.LOG 
	    echo "${GADEI_HOME}/scripts/submit_nlc.sh ${data_dir} ${workload}  ${l} ${num_of_gpus} ${solver_type} ${ci} ${mul}" >> ${timestamp}.LOG
	    nohup time ${GADEI_HOME}/scripts/submit_nlc_lr.sh ${data_dir} ${workload}  ${l} ${num_of_gpus} ${solver_type} ${ci} ${mul}
	    sleep 5s
	    killall psmain
	    killall luajit
	    echo "------" >> ${timestamp}.LOG
	    echo "" >> ${timestamp}.LOG
	done
    done
done

