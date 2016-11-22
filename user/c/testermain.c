/*
 * testermain.c
 *
 *  Created on: Jun 29, 2016
 *      Author: weiz
 */

#include <gadei/GadeiC.h>
#include <luai/cintf/TSLuaIC.h>

void run(){


	//logistics of the testing
	 int epochsTested = 0;
	 int epochsToTest = getEpochsToTest();


	 	// step 1 register as a tester
	registerAsTester(); // GADEI function
	// step 2
	while(epochsTested < epochsToTest){
		float *testerWeightsPtr = getWeightsPtr();
		int returnedEpochID = getWeightsForTesting(testerWeightsPtr, epochsTested+1); // GADEI function
		testValid(); // only test on the validation dataset for NLC workload
		epochsTested++;
	}
}

int main(int argc, char **argv){

	if(argc != 2){
		perror("Needs 2 arguments: ./testermain xxx.conf"); // xxx.conf contains job_id and num_workers
		exit(-1);
	}else{
		initGadei(argv[1]); // GADEI function
		initTSLuaIC();
		run();
		reclaimGadei();
	}
}


