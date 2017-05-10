/*
 * P2PWorkerProc.cpp
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#include <iostream>
#include <string.h>
#include "utils/MemUtils.h"
#include "utils/Logger.h"
#include "cuda/CudaUtils.h"
#include <sstream>
#include <iostream>
#include <assert.h>

#include "P2PWorkerProc.h"

#include "P2PGlobals.h"
namespace gadei {

P2PWorkerProc::P2PWorkerProc(int _tid, int _sz):tid(_tid), sz(_sz){
	this->leftTid = (_tid + _sz - 1) % _sz;
	this->rightTid = (_tid + _sz + 1) % _sz;
}

void P2PWorkerProc::init(){
	// step 1 set up device ID
	int device;
	CudaUtils::mycudaGetDevice(&device);
	// step 2 register host memory
	std::cout<<"P2PWorkerProc "<<tid<<" allocated memory on Device "<<device<<std::endl;
	CudaUtils::mycudaHostRegister(gadei_p2p::_g_q_buffer, sizeof(float) * (gadei_p2p::g_state->totalSlots) * GadeiParams::modelElemNum);
	CudaUtils::mycudaHostRegister(gadei_p2p::g_param_ptr, sizeof(float) *  GadeiParams::modelElemNum);
	Logger::log(gadei::INFO, "P2PWorkerProc %d pinned memory on Device %d", tid, device);
	// step 3 initilize GPU weight buffers
	CudaUtils::mycudaMalloc(&left_buf_gpu, GadeiParams::modelSize);
	CudaUtils::mycudaMalloc(&right_buf_gpu, GadeiParams::modelSize);

}


/**
 * send weights to PS. Directly memory copy to the host memory
 * @param, weights stored on learner in Torch
 */
void P2PWorkerProc::sendWeights(float *weights){
	CudaUtils::memcpyDevice2Host(gadei_p2p::g_q_buffer[tid], weights, GadeiParams::modelSize);
	pthread_mutex_lock(&(gadei_p2p::g_state->ctrlLock));
	gadei_p2p::g_state->updateTimes++;
	if(gadei_p2p::g_state->updateTimes / GadeiParams::updateTimesPerEpoch >
	   (gadei_p2p::g_state->whichEpoch - 1)){
	  gadei_p2p::g_state->whichEpoch++;
	  if(gadei_p2p::g_state->whichEpoch == GadeiParams::numEpochs+1){
	    gadei_p2p::g_state->g_finished = true;
	  }
	}
	pthread_mutex_unlock(&(gadei_p2p::g_state->ctrlLock));

}


/*
 * @param weightsStorPtr the pointer in torch that we copy weights to
 */
bool P2PWorkerProc::recvWeights(float *weightStorPtr){

	CudaUtils::memcpyHost2Device(left_buf_gpu, gadei_p2p::g_q_buffer[leftTid], GadeiParams::modelSize);
	CudaUtils::memcpyHost2Device(right_buf_gpu, gadei_p2p::g_q_buffer[rightTid], GadeiParams::modelSize);
	CudaUtils::mycudaCublasAdd(left_buf_gpu, right_buf_gpu, GadeiParams::modelSize/sizeof(float));
	CudaUtils::mycudaCublasAdd(weightStorPtr, left_buf_gpu, GadeiParams::modelSize/sizeof(float));
	// TODO feed in the right data, basically average out left, right and myself
	//CudaUtils::memcpyHost2Device(weightStorPtr, gadei_p2p::g_q_buffer[tid], GadeiParams::modelSize);
	return true;
}




P2PWorkerProc::~P2PWorkerProc() {
}


} /* namespace shmnlc */
