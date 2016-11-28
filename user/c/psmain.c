/*
 * psmain.c
 *
 *  Created on: Jun 29, 2016
 *      Author: weiz
 */

#include <gadei/GadeiC.h>
//#include <utils/GadeiParams.h>
#define ASGD 0
#define MAVG 1
//#include <luai/cintf/PSLuaIC.h>
void runASGD(){
	// step 1 register to gadei
	registerAsPS(); // GADEI function


	// step 2 copy out parameters to gadei
	//printf("about to copyoutParams \n");
	//copyOutParams(getFloatWeightsPtr()); // copyOutParams is GADEI function
	//printf("finished copy out params.\n");
	// step 3 wait at barrier
	psWorkerBarrier(); // GADEI function
	// nop
	psWorkerBarrier();

	// step 4 run
	printf("is finished %d \n", isFinished());
	while(!isFinished()){ // GADEI function
		consumeOneGradient(); // GADEI function
	}
}

// run model averaging
void runMAVG(){

	while(!isFinished()){ // Gadei function
		psWorkerBarrier();// wait for the weights copied in from the learners
		consumeOneWeight(); // Gadei function
		psWorkerBarrier(); // wait for weights copied out to the learners
	}
}

int main(int argc, char **argv){

	if(argc != 2){
		perror("Needs 2 arguments: ./psmain xxx.conf"); // xxx.conf contains job_id and num_workers
		exit(-1);
	}else{
		initGadei(argv[1]); // GADEI function
		int psUpdateRule = getPSUpdateRule();
		switch(psUpdateRule){
		case ASGD:
			runASGD();
			break;
		case MAVG:
			runMAVG();
			break;
		default:
			printf("a ps update rule that has not been implemented. Exit ...");
			break;
		}

		reclaimGadei();
	}
}

