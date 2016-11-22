/*
 * PSProc.cpp
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#include "PSProc.h"
#include "GadeiGlobals.h"
#include "gadei/tester/TesterGlobals.h"
#include <iostream>
#include <sstream>
#include <stdlib.h>
#include <omp.h>
#include <ctime>
#include "cuda/CudaUtils.h"
#include "utils/MathUtils.h"
#include "utils/MemUtils.h"
#include "utils/Logger.h"
#include "utils/CheckUtils.h"
//#include <cblas.h>
namespace gadei {

PSProc::PSProc(int workNum) :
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
	omp_set_num_threads(GadeiParams::psOmpThdNum);
	Logger::log(INFO, "%s:%d",  "psOmpThdNum ", GadeiParams::psOmpThdNum);
}

void PSProc::get() {

	float* src = g_q_buffer[learner_head][g_qStates[learner_head].use_ptr];
#ifdef NLC_PROFILE
	applyUpdateGrabLockTimer.tic();
#endif
	if (!GadeiParams::lockfree) {
			pthread_rwlock_wrlock(&(g_state->paramRWLock));
	}
#ifdef NLC_PROFILE
		applyUpdateTimer.tic();
#endif
		//printf("[DEBUG] PS before add g_param_ptr[101] %f\n", g_param_ptr[100]);	
	MathUtils::s_vec_add(g_param_ptr, src, GadeiParams::modelElemNum);
	//printf("[DEBUG] PS after add g_param_ptr[101] %f\n", g_param_ptr[100]);
	g_state->g_param_version_num++;
#ifdef NLC_PROFILE
	applyUpdateTimer.toc();
#endif
	if (!GadeiParams::lockfree) {
		pthread_rwlock_unlock(&(g_state->paramRWLock));
	}
#ifdef NLC_PROFILE
	applyUpdateGrabLockTimer.toc();
#endif
	(g_qStates[learner_head]).use_ptr =
			((g_qStates[learner_head]).use_ptr + 1)% (g_qStates[learner_head].sz);

}





void PSProc::preConsumeOneGradient(){
	if(!firstGradientFlag){
		gettimeofday(&start, NULL);
		firstGradientFlag = true;
	}
}

/**
 * consume one gradient
 */
void PSProc::consumeOneGradient() {
	preConsumeOneGradient();
	Logger::log(DEBUG, "PS here 0");
 	while (true) {
	  Logger::log(DEBUG, "PS here 1");
		if (g_qStates[learner_head].cnt == 0) {
			learner_head = (learner_head + 1) % workerNum; // go to next slot
			Logger::log(DEBUG, "PS here 2");
		} else {
			this->get();
			pthread_mutex_lock(&((g_qStates[learner_head]).gradPCLock));
			g_qStates[learner_head].cnt--;
			pthread_cond_signal(&(g_qStates[learner_head].gradPCEmptyCV)); // signal waiting workerProc
			pthread_mutex_unlock(&(g_qStates[learner_head].gradPCLock));
			learner_head = (learner_head + 1) % workerNum; // reposition to next
			Logger::log(DEBUG, "PS here 3");
			break; // process one gradient
		}
	}
	Logger::log(DEBUG, "PS here 4");
	postConsumeOneGradient();

}

void PSProc::postConsumeOneGradient(){
	updateTimes++;
	if (updateTimes % 100 == 0){
		Logger::log(INFO, "update@ %d", updateTimes);
	}
	if(updateTimes == GadeiParams::totalUpdateTimes) {
		g_state->g_finished = true;
		for (int i = 0; i < workerNum; ++i) { // notify every worker that it is time to quit
			pthread_mutex_lock(&(g_qStates[i].gradPCLock));
			pthread_cond_broadcast(&(g_qStates[i].gradPCEmptyCV));
			pthread_mutex_unlock(&(g_qStates[i].gradPCLock));
		}
		this->printFinishStats();
	}
	if (updateTimes / GadeiParams::updateTimesPerEpoch > (whichEpoch - 1)) { // a minor change on 2016-07-11,so that whichEpoch starts from 1
		whichEpoch++;
		g_state->whichEpoch = whichEpoch; // reflect it on g_state
		if (GadeiParams::testFreq > 0
				&& (whichEpoch % GadeiParams::testFreq == 0)) { // do test
#ifdef NLC_PROFILE
				testTimer.tic();
#endif
			CheckUtils::timestamp();
			this->notifyTestProc();
#ifdef NLC_PROFILE
			testTimer.toc();
#endif
		}
	}

}

int PSProc::getWhichEpoch(){
	return this->whichEpoch;
}

// producer of the test weights buffer
void PSProc::notifyTestProc() {
	pthread_mutex_lock(&(g_testerstate->testLock));
	while (g_testerstate->test_buf_cnt == g_testerstate->test_buf_sz) {
		pthread_cond_wait(&(g_testerstate->testEmptyCV), &(g_testerstate->testLock));
	}
	putTestWeights();
	pthread_cond_signal(&(g_testerstate->testFillCV));
	pthread_mutex_unlock(&(g_testerstate->testLock));
}

void PSProc::putTestWeights() {

	MemUtils::memcpyNLC(
			g_testerstate_test_buf[g_testerstate->test_fill_ptr], false,
			g_param_ptr, false,
			GadeiParams::modelSize);
	g_testerstate_test_cnt[g_testerstate->test_fill_ptr] = whichEpoch; //bug fixed on 2016-06-27, record, which epoch this is
	g_testerstate->test_fill_ptr = (g_testerstate->test_fill_ptr + 1)
			% (g_testerstate->test_buf_sz);
	g_testerstate->test_buf_cnt++;
}


void PSProc::printFinishStats(){
	gettimeofday(&end, NULL);
	time_t startSec = start.tv_sec;
	suseconds_t startUSec = start.tv_usec;
	time_t endSec = end.tv_sec;
	suseconds_t endUSec = end.tv_usec;
	float timeSec = float(
			((endSec - startSec) * 1e6 + (endUSec - startUSec)) / 1e6);
	std::cout << "launched ..." << std::endl;
	size_t totalMemTraffic = GadeiParams::modelSize * GadeiParams::totalUpdateTimes
			* 4;
	std::cout << "Total Traffic(MB): " << totalMemTraffic / 1E6
			<< " Total Running time(sec): " << timeSec
			<< " Bandwidth Utilization(MB/s): "
			<< totalMemTraffic / timeSec / 1E6 << std::endl;
	std::cout << " global version number " << g_state->g_param_version_num
			<< std::endl;

}


// note: when testing simple gradient+1 case, one can use grep -o "xxx" | wc -l to see if the specific number appears for modelElemNum times





PSProc::~PSProc() {
#ifdef NLC_PROFILE
	recvTimer.report();
	recvMemcpyTimer.report();
	sendTimer.report();
	sendMemcpyTimer.report();
	applyUpdateTimer.report();
	applyUpdateGrabLockTimer.report();
	testTimer.report();
#endif

}

} /* namespace shmnlc */
