#!/bin/bash
# this script collects data from runs from sweep_nlc.sh
# this script is supposed to be called in k80-x directory, which contains directories like jewel_ASGD_E200_ci1_L16, i.e. for one dataset and one solver type
# step 1 test if there are the right number of arguments 
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 workload solver_type" >&2
    exit 1
fi
workload=$1
solver_type=$2
declare -A num_epochs_map=(["jewel"]=200 ["welltok"]=200 ["age"]=200 ["yelp"]=20)
L_array=(2 4 8 16)
ci_array=(1 2 4 8 16 32 64 128)

# step 2 build up the title file and the accuracy logs
rm -fr acc-loss.LOG.files
rm -fr title.tmp
num_epochs=${num_epochs_map[${workload}]}
for ci in ${ci_array[@]}; do
    for l in ${L_array[@]}; do
	
	job_id=${workload}_${solver_type}_E${num_epochs}_CI${ci}_L${l} # compatible with submit_nlc.sh
	if [ -d "${job_id}" ]; then
	    echo "ci${ci}_l${l}_acc" >> title.tmp
	    echo "ci${ci}_l${l}_loss" >> title.tmp
	    pushd ${job_id}
	    newest_dir=$(ls -td ./*/| head -1) # find the newest directory, */ means only search for directories
	    pushd ${newest_dir}
	    rm -fr ./acc.LOG
	    rm -fr ./loss.LOG
	    rm -fr ./acc-loss.LOG
	    grep "Acc" lid-0.stdout | cut -d':' -f2 | cut -d',' -f1 > ./acc.LOG
	    grep "loss" lid-0.stdout | cut -d'=' -f4 > loss.LOG
	    paste acc.LOG loss.LOG > ./acc-loss.LOG
	    popd
	    popd
	    echo "./${job_id}/${newest_dir}/acc-loss.LOG" >> acc-loss.LOG.files
	fi
    done
done
rm -fr title.LOG
cat title.tmp | tr '\n' '\t' > title.LOG
rm -fr title.tmp
ofile=${workload}_${solver_type}.acc-loss.LOG
rm -fr ./${ofile}
cat title.LOG >> ./${ofile}
echo "" >> ./${ofile}
paste `cat acc-loss.LOG.files` >> ./${ofile}
rm -fr title.LOG
rm -fr acc.LOG.files
