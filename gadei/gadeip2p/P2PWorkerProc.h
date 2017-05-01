/*
 * P2PWorkerProc.h
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#ifndef GADEI_P2P_WORKERPROC_H_
#define GADEI_P2P_WORKERPROC_H_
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

class P2PWorkerProc {
public:
	P2PWorkerProc(int id, int sz);
	void init();
	void sendWeights(float *grad);
	bool recvWeights(float *weights);
	virtual ~P2PWorkerProc();
private:
	float *left_buf_gpu; // weights of left neighbor
	float *right_buf_gpu; // weights of right neighbor
	int tid;
	int sz;
	int leftTid;
	int rightTid;



};

} /* namespace gadei */

#endif /* GADEI_P2P_WORKERPROC_H_ */
