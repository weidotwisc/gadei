/*
 * PSProc.h
 *
 *  Created on: Apr 4, 2016
 *      Author: weiz
 */

#ifndef GADEI_MAVG_PSPROC_H_
#define GADEI_MAVG_PSPROC_H_
#include "utils/GadeiParams.h"
/*extern "C"{
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include "luaT.h"
#include "TH/TH.h"
}*/

#include "utils/PerfTimer.h"
namespace gadei {

class MAVGPSProc {
public:
	MAVGPSProc(int workNum);
	void run();
	void consumeOneGradient();

	void applyGrad();
	void copyOutWeights(bool incVersionNumberFlag); // copy weights from the Lua land to C
	void copyInWeights(); // copy weights from C to the Lua land , for testing
	void initNLCParams();
	void printWeights();
	void fastcheckWeights();
	int getWhichEpoch(); // added on 2016-07-16

	void avgWeights();
	void conciousAvgWeights(); // added on 2017-01-27, use formula
                                   // W'= w_1+w_2+...w_n - (n-1)*W, w_k is weights from k-th learner
                                   // W is the weights on server, W' is the new weights 
	virtual ~MAVGPSProc();
private:
	int workerNum;
	void get();

	long updateTimes;

	int whichEpoch;
#ifdef NLC_PROFILE
	PerfTimer recvTimer;
	PerfTimer recvMemcpyTimer;
	PerfTimer applyUpdateGrabLockTimer;
	PerfTimer applyUpdateTimer;
	PerfTimer sendTimer;
	PerfTimer sendMemcpyTimer;
	
	PerfTimer testTimer;
#endif

	// added on 2016-04-28, record meta data for per learner pc queue
	int learner_head; // start from which learner

	void notifyTestProc(); // notify TestProc to test , added on 2016-05-16
	void putTestWeights();

	bool firstGradientFlag;
	void preConsumeOneGradient(); // added on 2016-6-21, set up some stats
	void postConsumeOneGradient(); // added on 2016-6-21, to update updateTimes, and notifyTestProcess or signal termination
	                         // if needed
	void printFinishStats();
	struct timeval start; // start of time when the first gradient is consumed
	struct timeval end;  // end of time when the last gradient is consumed

};

} /* namespace shmnlc */

#endif /* PSPROC_H_ */
