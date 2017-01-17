# This scripts takes arguments:
# submit_nlc.sh data_dir workload bs bsTest  num_labels num_epochs param_num_elements num_of_learners num_of_gpus solver_type comm_intvl 



# step 1 test if there are the right number of arguments 
if [ "$#" -ne 11 ]; then
    echo "Usage: $0 data_dir workload bs bsTest  num_labels num_epochs param_num_elements num_of_learners num_of_gpus solver_type comm_intvl" >&2
    exit 1
fi



data_dir=$1
workload=$2
bs=$3
bsTest=$4
num_labels=$5
num_epochs=$6
param_num=$7
l_num=$8
gpu_num=$9
solver_type=${10}
ci=${11} 


#step 2 generate the experiment directory in Workload_SOLVER_E_CI_LX (workload, solver type, epoch, comm interval)
echo $workload
echo $solver_type
echo $num_epochs
echo $ci
echo $l_num
work_dir=${workload}_${solver_type}_E${num_epochs}_$ci_L${l_num}
echo $work_dir
mkdir -p $work_dir
