#!/bin/bash
# This scripts takes arguments:
# submit_imgnet.sh data_dir bs num_epochs num_of_learners num_of_gpus solver_type comm_intvl 
# TODO add the learning rate options
cmd_log=`echo $0 $@`
echo "cmd log is ${cmd_log}"

# step 1 test if there are the right number of arguments 
if [[ "$#" -ne 8 && "$#" -ne 9 ]]; then
    echo "Usage: $0 data_dir cache_dir bs num_epochs num_of_learners num_of_gpus solver_type comm_intvl (gpu_offset)" >&2
    exit 1
fi


source ${GADEI_HOME}/gadei.profile
workload="imagenet"
param_num=61119528 # fixed for ImageNet alexnetowtbn model
sample_num=1280000 # fixed for ImageNet dataset
data_dir=$1
cache_dir=$2
bs=$3
num_epochs=$4
l_num=$5
gpu_num=$6
solver_type=$7
ci=$8
gpu_offset=0
if [ "$#" -eq 9 ] 
then
    gpu_offset=$9
fi
epoch_size=0 # how many batches to train in one epoch per learner
echo "gpu_offset: ${gpu_offset}"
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
echo "$cmd_log" >> ./cmd_log 
#step 3 soft link all the lua files 
ln -s $GADEI_HOME/torch/imgnet_mavg/*.lua ./
ln -s $GADEI_HOME/torch/imgnet_mavg/models ./


#step 4 generate conf file
rm -fr tmp.conf
#step 4.1 put default stuff
echo "onGPU=1" >> tmp.conf
echo "testFreq=0" >> tmp.conf
echo "optLevel=2" >> tmp.conf
echo "psOmpThdNum=4" >> tmp.conf
echo "testOnGPU=1" >> tmp.conf
echo "lockfree=false" >> tmp.conf # for ImageNet we dont use hogwild! algo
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


epochSize=`echo "scale=0; ${sample_num}/(${bs}*${l_num})" | bc -l`
echo "epochSize $epochSize"

mv tmp.conf ${job_id}.conf

#step5 generate run.sh
rm -fr ./run.sh

#step5.1 remove unnessary files 
sed -e "s/jobid/${job_id}/g" $GADEI_HOME/scripts/run.sh.template > ./run.sh



#step5.2 launcher
echo "${GADEI_USER_HOME}/launchermain ${job_id}.conf" >> ./run.sh

#step5.3 ps
echo "${GADEI_USER_HOME}/psmain ${job_id}.conf > ./ps.result.stdout 2> ps.result.stderr &" >> ./run.sh

#step 5.4 loop around learners and start each learner
# (th main.lua -data /data/imagenet -cache ./exp -GPU 1 -nDonkeys 8 -nEpochs 55 -batchSize 128 -epochSize 10000 -netType alexnetowtbn -gadei_conf ./imgnet_ipc.conf -gadei_lid 0 > lid-0.stdout) &> ./lid-0.stderr &
for ((i=1;i<=${l_num};i++)); do
    lid=`echo "$i-1" | bc -l`
    gpuid=$(((lid+${gpu_offset})%${gpu_num}+1))
    if [ "$i" -eq "${l_num}" ]
    then # last learner
	echo "(${TORCH_HOME}/bin/th main.lua -data ${data_dir} -cache ${cache_dir} -nDonkeys 4 -nEpochs ${num_epochs} -batchSize ${bs} -epochSize ${epochSize} -netType alexnetowtbn -gadei_conf ./${job_id}.conf -gadei_lid ${lid} -GPU ${gpuid} -gadei_solver ${solver_type} -gadei_ci ${ci} > lid-${lid}.stdout) &> lid-${lid}.stderr" >> run.sh
    else
	echo  "(${TORCH_HOME}/bin/th main.lua -data ${data_dir} -cache ${cache_dir} -nDonkeys 4 -nEpochs ${num_epochs} -batchSize ${bs} -epochSize ${epochSize} -netType alexnetowtbn -gadei_conf ./${job_id}.conf -gadei_lid ${lid} -GPU ${gpuid} -gadei_solver ${solver_type} -gadei_ci ${ci} > lid-${lid}.stdout) &> lid-${lid}.stderr &">> run.sh
    fi
done

chmod +x run.sh
./run.sh

popd
popd
