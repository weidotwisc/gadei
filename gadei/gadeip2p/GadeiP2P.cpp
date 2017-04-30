/*
 * GadeiP2P.cpp
 *
 *  Created on: Nov 21, 2016
 *      Author: wei
 */

#include "GadeiP2P.h"
#include "utils/Logger.h"
#include "utils/MemUtils.h"
#include "MAVGGlobals.h"
#include <string.h>
#include <assert.h>

#include "MAVGGlobals.h"
namespace gadei {

GadeiP2P::GadeiP2P() {
	
		
}
/*** START of Launcher process ***/
void GadeiP2P::panguMemory() {
    g_role = LAUNCHER;
	assert(g_role == LAUNCHER);
	gadei_mavg::createGadeiGlobals();
}
/*** END of Launcher process ***/ 


/*** START of SHARED by PS/WORKER ***/

void GadeiP2P::copyOutParams(float *src){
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


void GadeiP2P::psWorkerBarrier(){
  Logger::log(DEBUG, " about to barrier");
  pthread_barrier_wait(&(gadei_mavg::g_state->barrier)); // added on 2016-06-21
  Logger::log(DEBUG, "finished barrier");

}

/*** END of SHARED by PS/WORKER ***/

/*** START of PS ***/


void GadeiP2P::registerAsPS(){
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
void GadeiP2P::consumeOneWeight(){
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

bool GadeiP2P::isFinished(){
		 return gadei_mavg::g_state->g_finished;
}

int GadeiP2P::getWhichEpoch(){
	return gadei_mavg::g_state->whichEpoch;
}

/*** END of PS ***/



void GadeiP2P::consumeOneGradient() {
	Logger::log(FATAL, "consumeOneGradient() not implemented in GadeiP2P.cpp");
}








/*** START of Learner ***/ 
void GadeiP2P::registerAsALearner(int workerID){
	g_role = WORKER;
	assert(g_role == WORKER);
	gadei_mavg::registerGadeiGlobals();
	gadei_mavg::printGadeiGlobals();
	
	worker = new MAVGWorkerProc(workerID);
	worker->init(); // init GPU memory and start push/pull thds
	
}

void GadeiP2P::copyInParams(float *dst){
	if(g_role == WORKER){
		MemUtils::memcpyNLC((void*)dst, GadeiParams::onGPU, (void*)gadei_mavg::g_param_ptr, false, GadeiParams::modelSize);
	}
}



void GadeiP2P::push(float* weightsBuffer){
    worker->sendWeights(weightsBuffer);
    this->psWorkerBarrier(); // added on 2016-11-28, after sending the gradients, get a barrier
}


bool GadeiP2P::pull(float* weightsBuffer){
	this->psWorkerBarrier();
	return worker->recvWeights(weightsBuffer);
}



/*** END of Learner ***/


GadeiP2P::~GadeiP2P() {
	// TODO Auto-generated destructor stub
}

} /* namespace gadei */
