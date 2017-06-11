/*
 * GadeiGlobals.cpp
 *
 *  Created on: Jun 13, 2016
 *      Author: weiz
 */


#include "GadeiGlobals.h"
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
namespace gadei {

float *_g_buffer = NULL;
float *g_param_ptr = NULL; // global param ptr
gadeistate *g_state = NULL;

float ***g_q_buffer = NULL;
pcqstate *g_qStates = NULL;

void createGadeiGlobals(){
	assert(g_role == LAUNCHER);
	// step 0 set up root dir
	std::string rootdir = GadeiParams::getSHMRootDir();
	MemUtils::createMmapRootdir(rootdir);

	// step 1 create named mapping for g_state
	std::string g_state_name = GadeiParams::getSHMFieldDir("g_state");
	size_t g_state_sz = sizeof(gadeistate);
	MemUtils::createNamedMmap(g_state_name, g_state_sz);
	g_state = (gadeistate*) MemUtils::registerMmap(g_state_name, g_state_sz);

	g_state->numWorker= GadeiParams::numWorker;
	g_state->perQSize = 2; // for now make it 2
	g_state->g_finished = false;
	g_state->whichEpoch = 1; // start from epoch 1
	g_state->totalSlots = g_state->numWorker*g_state->perQSize;
	g_state->g_param_version_num = 0;

	Logger::log(INFO,"@ initGadeiGlobals");


	/** initialize global parameter mutex **/
	// init exclusive lock
	CPUSyncUtils::initpthreadlock(&(g_state->paramLock));
	// init rw lock
	CPUSyncUtils::initpthreadrwlock(&(g_state->paramRWLock));
	// init barrier
	CPUSyncUtils::initpthreadbarrier(&(g_state->barrier), GadeiParams::numWorker+1);
	/** end of initialize global parameter mutex **/
	if(msync(g_state, g_state_sz, MS_SYNC) != 0){
	  Logger::log(FATAL, "Wasn't able to msync g_state");
	}


	// step 2 init producer consumer queue for gradients and param buffer
	std::string g_buffer_name = GadeiParams::getSHMFieldDir("g_buffer");
	size_t g_buffer_sz = sizeof(float) * (g_state->totalSlots) * GadeiParams::modelElemNum;
	MemUtils::createNamedMmap(g_buffer_name, g_buffer_sz);


	std::string g_param_name = GadeiParams::getSHMFieldDir("g_param_buffer");
	size_t g_param_sz = sizeof(float) * GadeiParams::modelElemNum;
	MemUtils::createNamedMmap(g_param_name, g_param_sz);
}



void registerGadeiGlobals(){
	assert(g_role == PS_ROLE || g_role == WORKER);
	std::string g_state_name = GadeiParams::getSHMFieldDir("g_state");
	size_t g_state_sz = sizeof(gadeistate);
	g_state = (gadeistate*) MemUtils::registerMmap(g_state_name, g_state_sz);
	std::string g_buffer_name = GadeiParams::getSHMFieldDir("g_buffer");
	size_t g_buffer_sz = sizeof(float) * (g_state->totalSlots) * GadeiParams::modelElemNum;
	_g_buffer = (float*) MemUtils::registerMmap(g_buffer_name, g_buffer_sz);

	std::string g_param_name = GadeiParams::getSHMFieldDir("g_param_buffer");
	size_t g_param_sz = sizeof(float) * GadeiParams::modelElemNum;
	g_param_ptr = (float*) MemUtils::registerMmap(g_param_name, g_param_sz);

}

void printGadeiGlobals(){
  printf("Print GadeiGlobals:\n g_finished:%d\t numWorker:%d\t perQSize:%d\t totalSlots:%d\t g_param_version_num:%ld \n ", g_state->g_finished, g_state->numWorker, g_state->perQSize, g_state->totalSlots, g_state->g_param_version_num);
}

void createpcqGlobals(){
	assert(g_role == LAUNCHER);
	// step 1, create named mapping for pcqstates
	std::string name = GadeiParams::getSHMFieldDir("g_qStates");
	size_t sz = sizeof(pcqstate) * GadeiParams::numWorker;
	MemUtils::createNamedMmap(name, sz);
	g_qStates = (pcqstate*) MemUtils::registerMmap(name, sz);
	for(size_t i = 0; i < GadeiParams::numWorker; ++i){
		g_qStates[i].use_ptr = 0; // head pointer
		g_qStates[i].fill_ptr = 0; // tail pointer
		g_qStates[i].sz = g_state->perQSize; // assume at this point, g_state is already registered by
		g_qStates[i].cnt = 0;
		CPUSyncUtils::initpthreadlock(&(g_qStates[i].gradPCLock));
		CPUSyncUtils::initpthreadcv(&(g_qStates[i].gradPCEmptyCV));
	}
	if(msync(g_qStates, sz, MS_SYNC) != 0){
	  Logger::log(FATAL, "Wasn't able to msync g_qStates");
	}




}

void registerpcqGlobals(){
	assert(g_role == PS_ROLE || g_role == WORKER);
	// step 1, register named mapping for pcqstates
	std::string name = GadeiParams::getSHMFieldDir("g_qStates");
	size_t sz = sizeof(pcqstate) * GadeiParams::numWorker;
	g_qStates = (pcqstate*) MemUtils::registerMmap(name, sz);
	// step 2, register named mapping for g_q_buffer and initialize the pointers
	sz = sizeof(float **) * GadeiParams::numWorker;
	g_q_buffer = (float ***) malloc (sz);
	size_t k = 0;
	for(size_t i = 0; i < GadeiParams::numWorker; ++i){
		g_q_buffer[i] = (float **) malloc(sizeof(float*) * g_state->perQSize); // assume g_state is already registered
		for(size_t j = 0; j < g_state->perQSize; ++j){
			g_q_buffer[i][j] = &(_g_buffer[k*GadeiParams::modelElemNum]); // assume _g_buffer is already registered
			++k;
		}
	}
}

void printpcqGlobals(){
  printf("Print pcqGlobals: \n");
  for(size_t i = 0; i < GadeiParams::numWorker; ++i){
    printf("pcq %d: user_ptr:%d\tfill_ptr:%d\tsz:%d\tcnt:%d\n", i, g_qStates[i].use_ptr, g_qStates[i].fill_ptr,
	   g_qStates[i].sz, g_qStates[i].cnt);
  }

}

void releasepcqGlobals(){
	assert(g_role == PS_ROLE || g_role == WORKER);
	for(size_t i = 0; i < GadeiParams::numWorker; ++i){
		free(g_q_buffer[i]);
	}
	free(g_q_buffer);
}

void releaseGadeiGlobals(){
	// do nothing
}




} /* namespace gadei */

