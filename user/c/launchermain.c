/*
 * launchermain.c
 *
 *  Created on: Jun 29, 2016
 *      Author: weiz
 */

#include <gadei/GadeiC.h>
void run(){
	panguMemory(); // GADEI function
}
int main(int argc, char **argv){

	if(argc != 2){
		perror("Needs 2 arguments: ./launchermain xxx.conf"); // xxx.conf contains job_id and num_workers
		exit(-1);

	}else{
		initGadei(argv[1]); // GADEI function
		run();
		reclaimGadei();
	}
}

