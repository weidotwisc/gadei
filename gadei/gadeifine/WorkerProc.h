/*
 * WorkerProc.h
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#ifndef WORKERPROC_H_
#define WORKERPROC_H_
#include "utils/GadeiParams.h"
#include "utils/PerfTimer.h"
/*extern "C"{
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include "luaT.h"
#include "TH/TH.h"
}*/
#include <pthread.h>
namespace gadei {

class WorkerProc {
public:
	WorkerProc(int id);
	void init(); // added on 2016-06-21 , init threads and gpu memory


	void sendGradients(float *grad);
	void asyncSendGradients(float *grad);
	bool recvParams(float *weights);
	bool asyncRecvParams(float *weights);


	virtual ~WorkerProc();
private:

	int tid;
	long p_version;
#ifdef NLC_PROFILE
	PerfTimer recvTimer;
	PerfTimer recvMemcpyTimer;
	PerfTimer sendTimer;
	PerfTimer sendMemcpyTimer;
	PerfTimer trainTimer;
	PerfTimer asyncPushCudaMemcpyTimer;

#endif
	bool recvNewWeightsFlag;
	void put(float *grad);

	/* LEVEL2 optimization staging GPU memory */
	float *grad_buf_gpu; // gradient buffer on gpu, used only when opt level is 2
	float *weights_buf_gpu; // weights buffer on gpu, used only when opt level is 2

	void initAsyncPushPullThds(); // init async push and pull thds
	void initAsyncPushThd();
	void initAsyncPullThd();
	bool done;

	/* start of push thread */
	pthread_cond_t pushEmptyCV;
	pthread_cond_t pushFillCV;
	pthread_mutex_t pushMtx;
	void startPushThd();
	static void* pushThdHook(void *args);
	void pushThdRun();

	pthread_t pushThdTid;
	int pushCnt;
	int pushCntMAX;
	/* end of push thread */

	/* start of pull thread */
	pthread_cond_t pullEmptyCV;
	pthread_cond_t pullFillCV;
	pthread_mutex_t pullMtx;
	void startPullThd();
	static void* pullThdHook(void *args);
	void pullThdRun();

	pthread_t pullThdTid;
	int pullCnt;
	/* end of pull thread */
	/* end of LEVEL2 optimization staging GPU memory */



};

} /* namespace gadei */

#endif /* WORKERPROC_H_ */
