/*
 * MAVGPSProc.cpp
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#include "gadei/tester/TesterGlobals.h"
#include <iostream>
#include <sstream>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <ctime>
#include "cuda/CudaUtils.h"
#include "MAVGPSProc.h"

#include "MAVGGlobals.h"
#include "utils/MathUtils.h"
#include "utils/MemUtils.h"
#include "utils/Logger.h"
#include "utils/CheckUtils.h"
#include "utils/macposix.h"
//#include <cblas.h>
namespace gadei {

MAVGPSProc::MAVGPSProc(int workNum) :
		workerNum(workNum), learner_head(0), firstGradientFlag(false) {
#ifdef NLC_PROFILE
	recvTimer=PerfTimer("PS recvTimer");
	recvMemcpyTimer=PerfTimer("PS recvMemcpyTimer");
	sendTimer=PerfTimer("PS sendTimer");
	sendMemcpyTimer=PerfTimer("PS sendMemcpyTimer");
	applyUpdateTimer=PerfTimer("PS applyUpdateTimer");
	applyUpdateGrabLockTimer=PerfTimer("PS applyUpdateGrabLockTimer");
	testTimer=PerfTimer("PS testTimer");
#endif

	updateTimes = 0;
	whichEpoch = 1;
	omp_set_num_threads(gadei::GadeiParams::psOmpThdNum);
	gadei::Logger::log(gadei::INFO, "%s:%d",  "psOmpThdNum ", gadei::GadeiParams::psOmpThdNum);
}


void MAVGPSProc::avgWeights(){
	// step 1 memset g_param_ptr 0
	memset(gadei_mavg::g_param_ptr, 0, gadei::GadeiParams::modelSize);

	// step 2
	for(size_t i = 0; i < workerNum; ++i){
		gadei::MathUtils::s_vec_add(gadei_mavg::g_param_ptr, (gadei_mavg::g_q_buffer[i]), gadei::GadeiParams::modelElemNum);
	}

	gadei::MathUtils::s_vec_div(gadei_mavg::g_param_ptr, (float) workerNum, gadei::GadeiParams::modelElemNum);
	//gadei::Logger::log(gadei::INFO, "g_param_ptr[100] %f \n", gadei_mavg::g_param_ptr[100]);
	// step 3 update global state data (e.g., updateTimes, which epoch and etc)
	updateTimes++;
	if(updateTimes / GadeiParams::updateTimesPerEpoch > whichEpoch ){
		whichEpoch++;
		gadei_mavg::g_state->whichEpoch = whichEpoch;
		if(whichEpoch > GadeiParams::numEpochs){
			gadei_mavg::g_state->g_finished = true;
		}
	}
}

// added on 2017-01-27, use formula
// W'= w_1+w_2+...w_n - (n-1)*W, w_k is weights from k-th learner
// W is the weights on server, W' is the new weights
void MAVGPSProc::conciousAvgWeights(){
  	// step 1 memset g_param_ptr 0
  float mul = -1.0f*(workerNum-1);
  gadei::MathUtils::s_vec_mul(gadei_mavg::g_param_ptr, mul, gadei::GadeiParams::modelElemNum);
	

	// step 2
	for(size_t i = 0; i < workerNum; ++i){
		gadei::MathUtils::s_vec_add(gadei_mavg::g_param_ptr, (gadei_mavg::g_q_buffer[i]), gadei::GadeiParams::modelElemNum);
	}

	
	//gadei::Logger::log(gadei::INFO, "g_param_ptr[100] %f \n", gadei_mavg::g_param_ptr[100]);
	// step 3 update global state data (e.g., updateTimes, which epoch and etc)
	updateTimes++;
	if(updateTimes / GadeiParams::updateTimesPerEpoch > whichEpoch ){
		whichEpoch++;
		gadei_mavg::g_state->whichEpoch = whichEpoch;
		if(whichEpoch > GadeiParams::numEpochs){
			gadei_mavg::g_state->g_finished = true;
		}
	}


}












MAVGPSProc::~MAVGPSProc() {


}

} /* namespace shmnlc */
