/*
 * MAVGWorkerProc.h
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#ifndef GADEI_MAVG_WORKERPROC_H_
#define GADEI_MAVG_WORKERPROC_H_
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

class MAVGWorkerProc {
public:
	MAVGWorkerProc(int id);
	void init();
	void sendWeights(float *grad);
	bool recvWeights(float *weights);
	virtual ~MAVGWorkerProc();
private:

	int tid;


};

} /* namespace gadei */

#endif /* GADEI_MAVG_WORKERPROC_H_ */
