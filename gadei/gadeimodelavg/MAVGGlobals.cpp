/*
 * GadeiGlobals.cpp
 *
 *  Created on: Jun 13, 2016
 *      Author: weiz
 */


#include <sys/mman.h>
#include <iostream>
#include <stdlib.h>
#ifndef __APPLE__
	#include <error.h>
	#include <errno.h>
#else
	#include <mach/error.h>
	#include <sys/errno.h>

#endif

#include <stdio.h>
#include "utils/GadeiParams.h"
#include "cuda/CudaUtils.h"
#include "utils/CPUSyncUtils.h"
#include "utils/MemUtils.h"
#include "utils/Logger.h"
#include <assert.h>

#include "MAVGGlobals.h"
namespace gadei_mavg {

float *_g_q_buffer = NULL;
float **g_q_buffer = NULL;
float *g_param_ptr = NULL; // global param ptr

gadeistate *g_state = NULL;


void createGadeiGlobals(){
	assert(gadei::g_role == gadei::LAUNCHER);
	// step 0 set up root dir
	std::string rootdir = gadei::GadeiParams::getSHMRootDir();
	gadei::MemUtils::createMmapRootdir(rootdir);

	// step 1 create named mapping for g_state
	std::string g_state_name = gadei::GadeiParams::getSHMFieldDir("g_state");
	size_t g_state_sz = sizeof(gadeistate);
	gadei::MemUtils::createNamedMmap(g_state_name, g_state_sz);
	g_state = (gadeistate*) gadei::MemUtils::registerMmap(g_state_name, g_state_sz);

	g_state->numWorker= gadei::GadeiParams::numWorker;
	g_state->totalSlots = g_state->numWorker; // in model averaging, we are using the same number of total slots as number of workers
	g_state->g_finished = false;
	g_state->whichEpoch = 1; // start from epoch 1

	g_state->g_param_version_num = 0;

	gadei::Logger::log(gadei::INFO,"@ initGadeiGlobals");


	/** initialize global barriers **/
	// init barrier
	gadei::CPUSyncUtils::initpthreadbarrier(&(g_state->barrier), gadei::GadeiParams::numWorker+1);
	/** end of initialize global parameter mutex **/
	if(msync(g_state, g_state_sz, MS_SYNC) != 0){
	  gadei::Logger::log(gadei::FATAL, "Wasn't able to msync g_state");
	}


	// step 2 init producer consumer queue for gradients and param buffer
	std::string g_buffer_name = gadei::GadeiParams::getSHMFieldDir("g_buffer");
	size_t g_buffer_sz = sizeof(float) * (g_state->numWorker) * gadei::GadeiParams::modelElemNum;
	gadei::Logger::log(gadei::INFO, "sz of float %d, numWorker %d, modelElemNum %d \n", sizeof(float) , (g_state->numWorker) , gadei::GadeiParams::modelElemNum);
	gadei::MemUtils::createNamedMmap(g_buffer_name, g_buffer_sz);


	std::string g_param_name = gadei::GadeiParams::getSHMFieldDir("g_param_buffer");
	size_t g_param_sz = sizeof(float) * gadei::GadeiParams::modelElemNum;
	gadei::MemUtils::createNamedMmap(g_param_name, g_param_sz);
}



void registerGadeiGlobals(){
	assert(gadei::g_role == gadei::PS_ROLE || gadei::g_role == gadei::WORKER);
	std::string g_state_name = gadei::GadeiParams::getSHMFieldDir("g_state");
	size_t g_state_sz = sizeof(gadeistate);
	g_state = (gadeistate*) gadei::MemUtils::registerMmap(g_state_name, g_state_sz);
	std::string g_buffer_name = gadei::GadeiParams::getSHMFieldDir("g_buffer");
	size_t g_buffer_sz = sizeof(float) * (g_state->totalSlots) * gadei::GadeiParams::modelElemNum;
	_g_q_buffer = (float*) gadei::MemUtils::registerMmap(g_buffer_name, g_buffer_sz);

	std::string g_param_name = gadei::GadeiParams::getSHMFieldDir("g_param_buffer");
	size_t g_param_sz =  gadei::GadeiParams::modelSize;
	g_param_ptr = (float*) gadei::MemUtils::registerMmap(g_param_name, g_param_sz);

	size_t sz = sizeof(float *) * gadei::GadeiParams::numWorker;
	g_q_buffer = (float **) malloc (sz);
	for(size_t i = 0; i < gadei::GadeiParams::numWorker; ++i){
		g_q_buffer[i] = &(_g_q_buffer[i*gadei::GadeiParams::modelElemNum]);
	}

}

void printGadeiGlobals(){
  printf("Print GadeiGlobals:\n g_finished:%d\t numWorker:%d\t totalSlots:%d\t g_param_version_num:%ld \n ", g_state->g_finished, g_state->numWorker, g_state->totalSlots, g_state->g_param_version_num);
}


void releaseGadeiGlobals(){
	// do nothing
}




} /* namespace gadei */

