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
# step 2 build all the maps
# step 2.1 sample_num map
declare -A sample_num_map=(["jewel"]=2459 ["welltok"]=7001 ["age"]=68000 ["yelp"]=500000)
# step 2.2 bs map
declare -A bs_map=(["jewel"]=2 ["welltok"]=2 ["age"]=4 ["yelp"]=32)
# step 2.3 bsTest_map
declare -A bsTest_map=(["jewel"]=32 ["welltok"]=32 ["age"]=32 ["yelp"]=32)
# step 2.4 num_labels map
declare -A num_labels_map=(["jewel"]=311 ["welltok"]=3595 ["age"]=5 ["yelp"]=32)
# step 2.5 num_epochs map
declare -A num_epochs_map=(["jewel"]=200 ["welltok"]=200 ["age"]=200 ["yelp"]=20)
# step 2.6 param_num map , note we use default filter size, which is 1000 for age; had we use 4000 filter size, the #elements would have been 18215405
declare -A param_num_map=(["jewel"]=1923711 ["welltok"]=5179395 ["age"]=14012405 ["yelp"]=24650105)



# step 3 sweep through the parameter search space
timestamp=`date +"%Y-%m-%d-%T"`
rm -fr ${timestamp}.LOG
echo "START" >> ${timestamp}.LOG
sample_num=${sample_num_map[${workload}]}
echo "sample_num: ${sample_num}"
# this script sweeps through grid-search to report ASGD and MAVG performance w/ NLC dataset
# L_array=(16 8 4 2)
# ci_array=(128 64 32 16 8 4 2 1)
L_array=(16 8)
ci_array=(64 32 16)
for l in ${L_array[@]}; do
    for ci in ${ci_array[@]}; do
	sample_num=${sample_num_map[${workload}]}
	bs=${bs_map[${workload}]}
	bsTest=${bsTest_map[${workload}]}
	num_labels=${num_labels_map[${workload}]}
	num_epochs=${num_epochs_map[${workload}]}
	param_num_elements=${param_num_map[${workload}]}
	echo "------" >> ${timestamp}.LOG 
	echo "submit_nlc.sh ${data_dir} ${workload} ${sample_num} $bs $bsTest  ${num_labels} ${num_epochs} ${param_num_elements} ${l} ${num_of_gpus} ${solver_type} ${ci}" >> ${timestamp}.LOG
	nohup ${GADEI_HOME}/scripts/submit_nlc.sh ${data_dir} ${workload} ${sample_num} $bs $bsTest  ${num_labels} ${num_epochs} ${param_num_elements} ${l} ${num_of_gpus} ${solver_type} ${ci}
	sleep 5s
	killall psmain
	killall luajit
	echo "------" >> ${timestamp}.LOG
	echo "" >> ${timestamp}.LOG
    done
done

