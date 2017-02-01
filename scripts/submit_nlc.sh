#!/bin/bash
# This scripts takes arguments:
# submit_nlc.sh data_dir workload bs bsTest  num_labels num_epochs param_num_elements num_of_learners num_of_gpus solver_type comm_intvl 
# TODO add the learning rate options


# step 1 test if there are the right number of arguments 
if [ "$#" -ne 12 ]; then
    echo "Usage: $0 data_dir workload sample_num bs bsTest  num_labels num_epochs param_num_elements num_of_learners num_of_gpus solver_type comm_intvl" >&2
    exit 1
fi

source ${GADEI_HOME}/gadei.profile

data_dir=$1
workload=$2
sample_num=$3
bs=$4
bsTest=$5
num_labels=$6
num_epochs=$7
param_num=$8
l_num=$9
gpu_num=${10}
solver_type=${11}
ci=${12} 


#step 2 generate the experiment directory in Workload_SOLVER_E_CI_LX (workload, solver type, epoch, comm interval)
echo $workload
echo $solver_type
echo $num_epochs
echo $ci
echo $l_num
job_id=${workload}_${solver_type}_E${num_epochs}_CI${ci}_L${l_num}
echo ${job_id}
mkdir -p ${job_id}
pushd ${job_id}
timestamp=`date +"%Y-%m-%d-%T"`
mkdir -p $timestamp
pushd $timestamp

#step 3 soft link all the lua files
ln -s $GADEI_HOME/torch/nlc_mavg/*.lua ./

#step 4 generate conf file
rm -fr tmp.conf
#step 4.1 put default stuff
echo "onGPU=1" >> tmp.conf
echo "testFreq=0" >> tmp.conf
echo "optLevel=2" >> tmp.conf
echo "psOmpThdNum=4" >> tmp.conf
echo "testOnGPU=1" >> tmp.conf
echo "lockfree=true" >> tmp.conf
#step 4.2 put job specific stuff
echo "jobID=${job_id}" >> tmp.conf
echo "psUpdateRule=${solver_type}" >> tmp.conf
echo "numWorker=${l_num}" >> tmp.conf
echo "numEpochs=${num_epochs}" >> tmp.conf
echo "modelElemNum=${param_num}" >> tmp.conf
x=`echo "${param_num}*4" | bc -l`
echo "modelSize=${x}" >> tmp.conf
if [ x${solver_type} == "xASGD" ]
then
    X_numerator=`echo "scale=2; ${sample_num}/(${bs}*${ci})" | bc -l`
    echo "X_numerator ${X_numerator}"
    X=`echo "scale=0;  (${X_numerator}+0.5)/1*${num_epochs}" | bc -l` # rounding the update per epoch so that PS won't hang
    if [ "$X" -lt "${num_epochs}" ]
    then
	X=${num_epochs}
    fi
    echo "totalUpdateTimes=${X}" >> tmp.conf
elif [[ x${solver_type} == "xMAVG" || x${solver_type} == "xCMAVG" ]]
then
    X_numerator=`echo "scale=2; ${sample_num}/(${bs}*${ci}*${l_num})" | bc -l`
    echo "X_numerator ${X_numerator}"
    X=`echo "scale=0; (${X_numerator}+0.5)/1*${num_epochs}" | bc -l` # rounding the update per epoch so that PS won't hang
    if [ "$X" -lt "${num_epochs}" ]
    then
	X=${num_epochs}
    fi
    echo "X:${X}"
    echo "totalUpdateTimes=${X}" >> tmp.conf
else
    echo "Unknown solver type: ${solver_type}"
    exit 1
fi
mv tmp.conf ${job_id}.conf

#step5 generate run.sh
rm -fr ./run.sh

#step5.1 remove unnessary files 
yes | cp $GADEI_HOME/scripts/run.sh.template ./run.sh


#step5.2 launcher
echo "${GADEI_USER_HOME}/launchermain ${job_id}.conf" >> ./run.sh

#step5.3 ps
echo "${GADEI_USER_HOME}/psmain ${job_id}.conf > ./ps.result.stdout 2> ps.result.stderr &" >> ./run.sh

#step 5.4 loop around learners and start each learner

for ((i=1;i<=${l_num};i++)); do
    lid=`echo "$i-1" | bc -l`
    gpuid=$((lid%${gpu_num}+1))
    if [ "$i" -eq "${l_num}" ]
    then
	echo "${TORCH_HOME}/bin/th cnn.lua -batchSize ${bs} -type cuda -batchSizeTest ${bsTest} -trainFile ${data_dir}/${workload}_train -testFile ${data_dir}/${workload}_test -validFile ${data_dir}/${workload}_valid -embeddingFile ${data_dir}/embedding -numLabels ${num_labels}  -type cuda -epoch ${num_epochs} -gadeiConf ${job_id}.conf -gadeiLid $lid -gpuID $gpuid -gadeiSolver ${solver_type} -gadeiCI $ci > lid-${lid}.stdout 2> lid-${lid}.stderr " >> run.sh
    else
	echo "${TORCH_HOME}/bin/th cnn.lua -batchSize ${bs} -type cuda -batchSizeTest ${bsTest} -trainFile ${data_dir}/${workload}_train -testFile ${data_dir}/${workload}_test -validFile ${data_dir}/${workload}_valid -embeddingFile ${data_dir}/embedding -numLabels ${num_labels}  -type cuda -epoch ${num_epochs} -gadeiConf ${job_id}.conf -gadeiLid $lid -gpuID $gpuid -gadeiSolver ${solver_type} -gadeiCI $ci > lid-${lid}.stdout 2> lid-${lid}.stderr &" >> run.sh
    fi
done

chmod +x run.sh
./run.sh

popd
popd
