/*
 * TestProc.cpp
 *
 *  Created on: May 14, 2016
 *      Author: weiz
 */

#include "TestProc.h"
#include <pthread.h>
#include <omp.h>
#include "utils/MemUtils.h"
#include "utils/Logger.h"
namespace gadei {

TestProc::TestProc(){
}


/**
 * @param weightsBufferDst to where Tester process copy PS's weight to test, it can be on CPU or GPU
 * @return the actual epoch Tester process got
 */
int TestProc::getWeights(float * weightsBufferDst){
	copyInWeights(weightsBufferDst, g_testerstate_test_buf[g_testerstate->test_use_ptr]);
	int epochID = g_testerstate_test_cnt[g_testerstate->test_use_ptr];
	g_testerstate->test_use_ptr = (g_testerstate->test_use_ptr + 1) % (g_testerstate->test_buf_sz);
	g_testerstate->test_buf_cnt--;
	return epochID;
}

void TestProc::copyInWeights(float *dst_weights, float *src_weights){
	MemUtils::memcpyNLC(dst_weights, src_weights, GadeiParams::modelSize, GadeiParams::testOnGPU, SCHEDULER_TO_TORCH);
}

 int TestProc::getWeightsForTesting(float* weightsBufferDst, int desiredEpochID){
	 	pthread_mutex_lock(&(g_testerstate->testLock));
		while(g_testerstate->test_buf_cnt == 0){
			pthread_cond_wait(&(g_testerstate->testFillCV), &(g_testerstate->testLock));
		}
		int epochID = this->getWeights(weightsBufferDst);
		if(epochID != desiredEpochID){
			Logger::log(WARNING, "Tester wants to get %d epoch, but get this %d epoch", desiredEpochID, epochID);
		}
		pthread_cond_signal(&(g_testerstate->testEmptyCV));
		pthread_mutex_unlock(&(g_testerstate->testLock));

		return epochID;
 }



TestProc::~TestProc(){

}

} /* namespace shmnlc */
