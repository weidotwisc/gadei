/*
 * psmain.c
 *
 *  Created on: Jun 29, 2016
 *      Author: weiz
 */

#include <gadei/GadeiC.h>
#include <stdio.h>
//#include <utils/GadeiParams.h>
#define ASGD 0
#define MAVG 1
#define CMAVG 2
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
  printf("PS running MAVG ... ");
	// step 1 register to gadei
	registerAsPS(); // GADEI function
	fprintf(stdout, "MAVG finished register as PS \n");
	fflush(stdout);
	psWorkerBarrier(); // GADEI function
	// nop
	psWorkerBarrier();
	fprintf(stdout, "MAVG is about to enter the main loop \n");
	fflush(stdout);

	while(!isFinished()){ // Gadei function
		psWorkerBarrier();// wait for the weights copied in from the learners
		consumeOneWeight(); // Gadei function
		psWorkerBarrier(); // wait for weights copied out to the learners
	}
}

void runP2P(){
	printf("PS running P2P ... ");
		// step 1 register to gadei
		registerAsPS(); // GADEI function
		fprintf(stdout, "P2P finished register as PS \n");
		fflush(stdout);
		psWorkerBarrier(); // GADEI function
		// nop
		psWorkerBarrier();
		fprintf(stdout, "P2P is about to enter the main loop \n");
		fflush(stdout);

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
		  fprintf(stdout, "about to run MAVG");
		  fflush( stdout );
		        runMAVG();
			
			break;
		case CMAVG:
		  fprintf(stdout, "about to run CMAVG");
		  fflush( stdout );
		        runMAVG();
			
			break;
		case P2P:
			  fprintf(stdout, "about to run P2P ");
			  fflush( stdout );
			  runP2P();

		default:
			printf("a ps update rule that has not been implemented. Exit ...");
			break;
		}

		reclaimGadei();
	}
}

