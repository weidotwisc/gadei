/*
 * MAVGWorkerProc.cpp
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

#include "MAVGWorkerProc.h"

#include "MAVGGlobals.h"
namespace gadei {

MAVGWorkerProc::MAVGWorkerProc(int _tid):tid(_tid){

}

void MAVGWorkerProc::init(){
	// step 1 set up device ID
	int device;
	CudaUtils::mycudaGetDevice(&device);
	// step 2 register host memory
	std::cout<<"MAVGWorkerProc "<<tid<<" allocated memory on Device "<<device<<std::endl;
	CudaUtils::mycudaHostRegister(gadei_mavg::_g_q_buffer, sizeof(float) * (gadei_mavg::g_state->totalSlots) * GadeiParams::modelElemNum);
	CudaUtils::mycudaHostRegister(gadei_mavg::g_param_ptr, sizeof(float) *  GadeiParams::modelElemNum);
	Logger::log(gadei::INFO, "MAVGWorkerProc %d pinned memory on Device %d", tid, device);
	

}


/**
 * send weights to PS. Directly memory copy to the host memory
 * @param, weights stored on learner in Torch
 */
void MAVGWorkerProc::sendWeights(float *weights){
	CudaUtils::memcpyDevice2Host(gadei_mavg::g_q_buffer[tid], weights, GadeiParams::modelElemNum);
}


/*
 * @param weightsStorPtr the pointer in torch that we copy weights to
 */
bool MAVGWorkerProc::recvWeights(float *weightStorPtr){
	CudaUtils::memcpyHost2Device(weightStorPtr, gadei_mavg::g_param_ptr, GadeiParams::modelSize);
	return true;
}




MAVGWorkerProc::~MAVGWorkerProc() {
}


} /* namespace shmnlc */
