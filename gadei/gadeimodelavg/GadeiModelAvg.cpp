/*
 * GadeiModelAvg.cpp
 *
 *  Created on: Nov 21, 2016
 *      Author: wei
 */

#include "GadeiModelAvg.h"
#include "utils/Logger.h"
#include "utils/MemUtils.h"
#include "MAVGGlobals.h"
#include <string.h>
#include <assert.h>

#include "MAVGGlobals.h"
namespace gadei {

GadeiModelAvg::GadeiModelAvg() {
	
		
}
/*** START of Launcher process ***/
void GadeiModelAvg::panguMemory() {
    g_role = LAUNCHER;
	assert(g_role == LAUNCHER);
	gadei_mavg::createGadeiGlobals();
}
/*** END of Launcher process ***/ 


/*** START of SHARED by PS/WORKER ***/

void GadeiModelAvg::copyOutParams(float *src){
    if(g_role == PS_ROLE){
    	Logger::log(INFO, "Initialized weights from PS on CPU, g_param_ptr:%08x, src: %08x, sz: %d ", (void*) gadei_mavg::g_param_ptr, (void*)src, GadeiParams::modelSize);
    	MemUtils::memcpyNLC((void*)gadei_mavg::g_param_ptr, false, (void*)src, false, GadeiParams::modelSize);
    }else if (g_role == WORKER){
    	Logger::log(INFO, "Initialized weights from Worker, g_param_ptr:%08x, src: %08x, sz: %d ", (void*) gadei_mavg::g_param_ptr, (void*)src, GadeiParams::modelSize);
    	MemUtils::memcpyNLC((void*)gadei_mavg::g_param_ptr, false, (void*)src, GadeiParams::onGPU, GadeiParams::modelSize);
    }else{
    	Logger::log(FATAL, "copyOutParams MUST be used by either PS or WORKER.");
    }
}


void GadeiModelAvg::psWorkerBarrier(){
  Logger::log(DEBUG, " about to barrier");
  pthread_barrier_wait(&(gadei_mavg::g_state->barrier)); // added on 2016-06-21
  Logger::log(DEBUG, "finished barrier");

}

int GadeiModelAvg::getWhichEpoch(){
	return gadei_mavg::g_state->whichEpoch;
}


/*** END of SHARED by PS/WORKER ***/

/*** START of PS ***/


void GadeiModelAvg::registerAsPS(){
	g_role = PS_ROLE;
	assert(g_role == PS_ROLE);
	gadei_mavg::registerGadeiGlobals();
	gadei_mavg::printGadeiGlobals();
	
	ps = new MAVGPSProc(GadeiParams::numWorker);
}

/**
 * consume all the weights contributed by the learners
 * when this method is called, we must ensure that no datarace can occur
 */
void GadeiModelAvg::consumeOneWeight(){
	switch(GadeiParams::psUpdateRule){
	case MAVG:
		ps->avgWeights();
		break;
	case CMAVG:
		ps->conciousAvgWeights();
		break;
	default:
		Logger::log(FATAL, "non supported model averaging rule!");
		break;
	}

}

bool GadeiModelAvg::isFinished(){
		 return gadei_mavg::g_state->g_finished;
}

void GadeiModelAvg::consumeOneGradient() {
	Logger::log(FATAL, "consumeOneGradient() not implemented in GadeiModelAvg.cpp");
}


/*** END of PS ***/











/*** START of Learner ***/ 



void GadeiModelAvg::registerAsALearner(int workerID){
	g_role = WORKER;
	assert(g_role == WORKER);
	gadei_mavg::registerGadeiGlobals();
	gadei_mavg::printGadeiGlobals();
	
	worker = new MAVGWorkerProc(workerID);
	worker->init(); // init GPU memory and start push/pull thds
	
}

void GadeiModelAvg::copyInParams(float *dst){
	if(g_role == WORKER){
		MemUtils::memcpyNLC((void*)dst, GadeiParams::onGPU, (void*)gadei_mavg::g_param_ptr, false, GadeiParams::modelSize);
	}
}



void GadeiModelAvg::push(float* weightsBuffer){
    worker->sendWeights(weightsBuffer);
    this->psWorkerBarrier(); // added on 2016-11-28, after sending the gradients, get a barrier
}


bool GadeiModelAvg::pull(float* weightsBuffer){
	this->psWorkerBarrier();
	return worker->recvWeights(weightsBuffer);
}



/*** END of Learner ***/


GadeiModelAvg::~GadeiModelAvg() {
	// TODO Auto-generated destructor stub
}

} /* namespace gadei */
