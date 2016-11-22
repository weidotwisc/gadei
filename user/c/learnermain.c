#include <gadei/GadeiC.h>
#include <luai/cintf/WorkerLuaIC.h>
void run(int workerID){

	// step 1: gadei register
	registerAsALearner(workerID); // GADEI function

	if(workerID == 0){
	  //copyOutParams(getWorkerWeights()); // added on 2016-07-07, let worker 0 initialize the weights
	}
	// step 2: wait at the barrier
	psWorkerBarrier(); // GADEI function
	copyInParams(getWorkerWeights());
	psWorkerBarrier();

	// step 3: run
	while(!isFinished()){
		float *grad = calGradeints();

		pushGrad(grad); // GADEI function

		float *weights = getWorkerWeights();

		getWeights(weights); // GADEI function

	}


}

int main(int argc, char **argv){

	if(argc != 3){
		perror("Needs 3 arguments: ./learnermain xxx.conf workerid"); // xxx.conf contains job_id and num_workers
		exit(-1);
	}else{
		initGadei(argv[1]); // GADEI function
		int workerID = atoi(argv[2]);
		initWorkerLuaIC(workerID);
		run(workerID);
		reclaimGadei();
	}
}
