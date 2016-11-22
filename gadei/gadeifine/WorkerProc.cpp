/*
 * WorkerProc.cpp
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#include "WorkerProc.h"
#include <iostream>
#include "GadeiGlobals.h"
#include <string.h>
#include "utils/MemUtils.h"
#include "utils/Logger.h"
#include "cuda/CudaUtils.h"
#include <sstream>
#include <iostream>
#include <assert.h>
namespace gadei {

WorkerProc::WorkerProc(int _tid):tid(_tid), p_version(0) {
#ifdef NLC_PROFILE
	 std::ostringstream tmp;
	 tmp<<_tid;
	 recvTimer=PerfTimer("WorkerProc"+tmp.str()+" recvTimer");
	 recvMemcpyTimer=PerfTimer("WorkerProc" + tmp.str() + " recvMemcpyTimer");
	 sendTimer=PerfTimer("WorkerProc"+tmp.str()+ " sendTimer");
	 sendMemcpyTimer=PerfTimer("WorkerProc"+tmp.str() + " sendMemcpyTimer");
	 trainTimer=PerfTimer("WorkerProc" +tmp.str() + " trainTimer");
	 asyncPushCudaMemcpyTimer=PerfTimer("WorkerProc" +tmp.str() + " asyncPushCudaMemcpyTimer");
#endif
	 // device id is already set by the lua script


	 this->initAsyncPushPullThds();
	 this->recvNewWeightsFlag = false;

}

void WorkerProc::init(){
	CudaUtils::mycudaMalloc(&grad_buf_gpu, GadeiParams::modelSize);
	CudaUtils::mycudaMalloc(&weights_buf_gpu, GadeiParams::modelSize);
	int device;
	CudaUtils::mycudaGetDevice(&device);
	std::cout<<"WorkerProc "<<tid<<" allocated memeory on Devce "<<device<<std::endl;
	CudaUtils::mycudaHostRegister(_g_buffer, sizeof(float) * (g_state->totalSlots) * GadeiParams::modelElemNum);
	CudaUtils::mycudaHostRegister(g_param_ptr, sizeof(float) *  GadeiParams::modelElemNum);
	Logger::log(INFO, "WorkerProc %d pinned memeory on Devce %d", tid, device);
	MemUtils::initCudaStreams(); // added on 2016-05-02, initialize streams
	Logger::log(INFO, "WorkerProc %d init-ed streams ", tid);
	printpcqGlobals();
	this->startPushThd();
	this->startPullThd();
	Logger::log(INFO, "WorkerProc %d started both push and pull threads ", tid);
}

void WorkerProc::initAsyncPushPullThds(){
	this->done = false;
	this->initAsyncPushThd();
	this->initAsyncPullThd();
}

void WorkerProc::initAsyncPushThd(){
	this->pushCntMAX = 1;
	this->pushCnt = 0;
	pthread_mutex_init(&(pushMtx), NULL);
	pthread_cond_init(&(pushEmptyCV), NULL);
	pthread_cond_init(&(pushFillCV), NULL);
}

void WorkerProc::initAsyncPullThd(){
	this->pullCnt = 0;
	pthread_mutex_init(&(pullMtx), NULL);
	pthread_cond_init(&(pullEmptyCV), NULL);
	pthread_cond_init(&(pullFillCV), NULL);
}

void WorkerProc::put(float *grad) {
	if(GadeiParams::fastcheck){
		if(grad[0] == 0){
			std::cout<<" OMG wrong! tid "<<tid<<std::endl;
		}
	}

	//memcpy(buffer[fill_ptr], grad, NLCParams::modelSize); // copy from WorkerProc to the queue
#ifdef NLC_PROFILE
	sendMemcpyTimer.tic();
#endif

	  //MemUtils::memcpyNLC(g_state->qStates[tid].q_buffer[g_state->qStates[tid].fill_ptr], grad, NLCParams::modelSize, TORCH_TO_SCHEDULER);
	Logger::log(DEBUG, "WorkerProc %d in put() about to do  MemUtils::memcpyNLCCudaStreamEnabled", tid);
	
	MemUtils::memcpyNLCCudaStreamEnabled(g_q_buffer[tid][g_qStates[tid].fill_ptr],
			  grad, GadeiParams::modelSize, TORCH_TO_SCHEDULER); // added 2016-05-02 enable async stream copying
	  Logger::log(DEBUG, "WorkerProc %d in put() finished  MemUtils::memcpyNLCCudaStreamEnabled", tid);
#ifdef NLC_PROFILE
	sendMemcpyTimer.toc();
#endif
	(g_qStates[tid]).fill_ptr = ((g_qStates[tid]).fill_ptr + 1) % g_qStates[tid].sz;
	pthread_mutex_lock(&(g_qStates[tid].gradPCLock));
	g_qStates[tid].cnt++;
	Logger::log(DEBUG, "WorkerProc %d q count %d", tid, g_qStates[tid].cnt);
	pthread_mutex_unlock(&(g_qStates[tid].gradPCLock));

}

struct push_thd_args{
	WorkerProc *instance;

};
void* WorkerProc::pushThdHook(void *args){
	push_thd_args *sta = (push_thd_args*) args;
	sta->instance->pushThdRun();
}

// push thread, in the point view of worker proc, is the consumer,
void WorkerProc::pushThdRun(){
	while(!done){
		pthread_mutex_lock(&pushMtx);
		while(pushCnt == 0 && !done){
			 pthread_cond_wait(&pushFillCV, &pushMtx);
		}
		if(done){
			pthread_mutex_unlock(&pushMtx);
			return;
		}
		Logger::log(DEBUG, "WorkerProc %d pushthd is about to send gradients", tid);
		this->sendGradients(grad_buf_gpu); // "blocking"-send to host memory, if we still suffer from occasional
		                                 // blocking, we could allocate another buffer on gpu and send it there
		Logger::log(DEBUG, "WorkerProc %d pushthd has finished sending gradients", tid);
		pushCnt--;
		pthread_cond_signal(&pushEmptyCV);
		pthread_mutex_unlock(&pushMtx);

	}
}

void WorkerProc::startPushThd(){
	push_thd_args *wta = new push_thd_args();
	wta->instance = this;
	printpcqGlobals();
	for(size_t i = 0; i < GadeiParams::numWorker; ++i){
	  printf("pcq %d: user_ptr:%d\tfill_ptr:%d\tsz:%d\tcnt:%d\n", i, g_qStates[i].use_ptr, g_qStates[i].fill_ptr,
	   g_qStates[i].sz, g_qStates[i].cnt);
	}
	Logger::log(DEBUG, "WorkerProc %d, g_qStates[tid].sz %d", tid, g_qStates[tid].sz);
	assert(g_qStates[tid].sz == 2);
	pthread_create(&pushThdTid, NULL, &(WorkerProc::pushThdHook), wta);
}

struct pull_thd_args{
	WorkerProc *instance;
};

// pull thread, in the point view of worker proc (main thread), is the producer
void WorkerProc::pullThdRun(){
	while(!done){
		pthread_mutex_lock(&pullMtx);
		while((pullCnt == 1) && (!done)){
			pthread_cond_wait(&pullEmptyCV, &pullMtx);
		}
		if(done){
			pthread_mutex_unlock(&pullMtx);
			return;
		}
		this->recvParams(weights_buf_gpu); // blocking recieve to the weights_buf_gpu
		pullCnt++;
		pthread_cond_signal(&pullFillCV);
		pthread_mutex_unlock(&pullMtx);
	}
}

void* WorkerProc::pullThdHook(void *args){
	pull_thd_args *pta = (pull_thd_args*) args;
	pta->instance->pullThdRun();
}

void WorkerProc::startPullThd(){
	pull_thd_args *pta = new pull_thd_args();
	pta->instance = this;
	pthread_create(&pullThdTid, NULL, &(WorkerProc::pullThdHook), pta);
}

/**
 * a producer consumer paradigm to produce gradients,
 * "blocking"-send
 */
void WorkerProc::sendGradients(float *grad){
  Logger::log(DEBUG, "Worker %d about to block-sendGradients", tid);
	pthread_mutex_lock(&(g_qStates[tid].gradPCLock));
	Logger::log(DEBUG, "WorkerProc %d cnt:%d, sz:%d ", tid, g_qStates[tid].cnt, (g_qStates[tid].sz));
	while ((g_qStates[tid].cnt) == (g_qStates[tid].sz) && !(g_state->g_finished)){
		pthread_cond_wait(&(g_qStates[tid].gradPCEmptyCV), &(g_qStates[tid].gradPCLock));
	}
	if((g_state->g_finished)){
		pthread_mutex_unlock(&(g_qStates[tid].gradPCLock));
		return;
	}
	pthread_mutex_unlock(&(g_qStates[tid].gradPCLock));
	this->put(grad); // p4


}

/**
 * main thread, the producer of async send
 * @param grad is the gradient pointer on CuTorch
 */
void WorkerProc::asyncSendGradients(float *grad){
#ifdef NLC_PROFILE
  sendTimer.tic();
#endif
	pthread_mutex_lock(&pushMtx);
	while(pushCnt == 1){
		pthread_cond_wait(&pushEmptyCV, &pushMtx);
	}
#ifdef NLC_PROFILE
	asyncPushCudaMemcpyTimer.tic();
#endif
	CudaUtils::cudaMemcpyDevice2Device(grad_buf_gpu, grad, GadeiParams::modelSize);
	//CudaUtils::mycudaDeviceSynchronize();
	CudaUtils::mycudaStreamSynchronizeDefaultStream();
#ifdef NLC_PROFILE
	asyncPushCudaMemcpyTimer.toc();
#endif
	pushCnt++;
	Logger::log(DEBUG, "Worker Proc %d pushCnt %d", tid, pushCnt);
	pthread_cond_signal(&pushFillCV);
	pthread_mutex_unlock(&pushMtx);
#ifdef NLC_PROFILE
  sendTimer.toc();
#endif
}




// blocking-recv, the method used in the pull_thd
bool WorkerProc::recvParams(float *weightStorPtr){
	if(p_version >= g_state->g_param_version_num){ // if we haven't got new weights, just return
		recvNewWeightsFlag = false;
		return false;
	}
	if(!GadeiParams::lockfree){
		 pthread_rwlock_rdlock(&(g_state->paramRWLock)); // grab the read lock
	//	pthread_mutex_lock(&(g_state->paramLock));
	}
	if(p_version >= (g_state->g_param_version_num)){ // although it should always be smaller or equal to
		recvNewWeightsFlag = false;
		if(!GadeiParams::lockfree){
			//pthread_mutex_unlock(&(g_state->paramLock));
			pthread_rwlock_unlock(&(g_state->paramRWLock));
		}
		return false;
	}
	//memcpy(weightStorPtr, g_param_ptr, NLCParams::modelSize); // Scheduler to Torch
#ifdef NLC_PROFILE
	recvMemcpyTimer.tic();
#endif

		//MemUtils::memcpyNLC(weightStorPtr, (g_state->g_param_ptr), NLCParams::modelSize, SCHEDULER_TO_TORCH);
		MemUtils::memcpyNLCCudaStreamEnabled(weightStorPtr, (g_param_ptr), GadeiParams::modelSize, SCHEDULER_TO_TORCH); // added on 2016-05-02, enable async copy via streams
#ifdef NLC_PROFILE
	recvMemcpyTimer.toc();
#endif
	p_version = g_state->g_param_version_num;
	recvNewWeightsFlag = true;
	if(!GadeiParams::lockfree){
		//pthread_mutex_unlock(&(g_state->paramLock));
		pthread_rwlock_unlock(&(g_state->paramRWLock));
	}
	return true;
}

/**
 * main thread, consumer thread of weights_gpu_buf
 */
bool WorkerProc::asyncRecvParams(float *weightStorPtr){
#ifdef NLC_PROFILE
  recvTimer.tic();
#endif
	bool tmpRecvNewWeightsFlag = false;
	pthread_mutex_lock(&pullMtx);
	while(pullCnt == 0){
		pthread_cond_wait(&pullFillCV, &pullMtx);
	}
	if(recvNewWeightsFlag){
		CudaUtils::cudaMemcpyDevice2Device(weightStorPtr, weights_buf_gpu, GadeiParams::modelSize);
		//CudaUtils::mycudaDeviceSynchronize();
		CudaUtils::mycudaStreamSynchronizeDefaultStream();
		tmpRecvNewWeightsFlag = true;
	}
	pullCnt--;
	pthread_cond_signal(&pullEmptyCV);
	pthread_mutex_unlock(&pullMtx);
#ifdef NLC_PROFILE
  recvTimer.toc();
#endif
	return tmpRecvNewWeightsFlag;
}


WorkerProc::~WorkerProc() {
#ifdef NLC_PROFILE
	recvTimer.report();
	recvMemcpyTimer.report();
	sendTimer.report();
	sendMemcpyTimer.report();
	trainTimer.report();
	asyncPushCudaMemcpyTimer.report();
#endif
	if(GadeiParams::optLevel == LEVEL2){
		CudaUtils::mycudaFree(grad_buf_gpu);
		CudaUtils::mycudaFree(weights_buf_gpu);
		done = true;
		// collect the push thread
		pthread_mutex_lock(&pushMtx);
		pthread_cond_broadcast(&pushFillCV);
		pthread_mutex_unlock(&pushMtx);
		pthread_join(pushThdTid, NULL);
		// collect the push thread
		pthread_mutex_lock(&pullMtx);
		pthread_cond_broadcast(&pullEmptyCV);
		pthread_mutex_unlock(&pullMtx);
		pthread_join(pullThdTid, NULL);
	}
}


} /* namespace shmnlc */
