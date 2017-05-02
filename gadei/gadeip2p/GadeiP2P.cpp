/*
 * GadeiP2P.cpp
 *
 *  Created on: Nov 21, 2016
 *      Author: wei
 */

#include "GadeiP2P.h"
#include "utils/Logger.h"
#include "utils/MemUtils.h"
#include "P2PGlobals.h"
#include <string.h>
#include <assert.h>

#include "P2PGlobals.h"
namespace gadei {

GadeiP2P::GadeiP2P() {
	
		
}
/*** START of Launcher process ***/
void GadeiP2P::panguMemory() {
    g_role = LAUNCHER;
	assert(g_role == LAUNCHER);
	gadei_p2p::createGadeiGlobals();
}
/*** END of Launcher process ***/ 


/*** START of SHARED by PS/WORKER ***/

void GadeiP2P::copyOutParams(float *src){
    if (g_role == WORKER){
    		Logger::log(INFO, "Initialized weights from Worker, g_param_ptr:%08x, src: %08x, sz: %d ", (void*) gadei_p2p::g_param_ptr, (void*)src, GadeiParams::modelSize);
    		MemUtils::memcpyNLC((void*)gadei_p2p::g_param_ptr, false, (void*)src, GadeiParams::onGPU, GadeiParams::modelSize);
    }else{
    		Logger::log(FATAL, "copyOutParams in GadeiP2P MUST be used by  WORKER.");
    }
}


void GadeiP2P::psWorkerBarrier(){
  Logger::log(DEBUG, " about to barrier");
  pthread_barrier_wait(&(gadei_p2p::g_state->barrier)); // added on 2016-06-21
  Logger::log(DEBUG, "finished barrier");

}

int GadeiP2P::getWhichEpoch(){
  return gadei_p2p::g_state->whichEpoch;
}

/*** END of SHARED by PS/WORKER ***/

/*** START of PS ***/


void GadeiP2P::registerAsPS(){
	Logger::log(FATAL, "GadeiP2P doesn't need a PS, registerAsPS() ");
}

/**
 * consume all the weights contributed by the learners
 * when this method is called, we must ensure that no datarace can occur
 */
void GadeiP2P::consumeOneWeight(){
	Logger::log(FATAL, "GadeiP2P doesn't need a PS, consumeOneWeight() ");
}

bool GadeiP2P::isFinished(){
	Logger::log(FATAL, "GadeiP2P doesn't need a PS, isFinished()");
}


/*** END of PS ***/



void GadeiP2P::consumeOneGradient() {
	Logger::log(FATAL, "consumeOneGradient() not implemented in GadeiP2P.cpp");
}








/*** START of Learner ***/ 
void GadeiP2P::registerAsALearner(int workerID){
	g_role = WORKER;
	assert(g_role == WORKER);
	gadei_p2p::registerGadeiGlobals();
	gadei_p2p::printGadeiGlobals();
	
	worker = new P2PWorkerProc(workerID, GadeiParams::numWorker);
	worker->init(); // init GPU memory and start push/pull thds
	
}

void GadeiP2P::copyInParams(float *dst){
	if(g_role == WORKER){
		MemUtils::memcpyNLC((void*)dst, GadeiParams::onGPU, (void*)gadei_p2p::g_param_ptr, false, GadeiParams::modelSize);
	}else{
		Logger::log(FATAL, "GadeiP2P::copyInParams should be called only by Worker");
	}
}



void GadeiP2P::push(float* weightsBuffer){
    worker->sendWeights(weightsBuffer);

}


bool GadeiP2P::pull(float* weightsBuffer){

	return worker->recvWeights(weightsBuffer);
}



/*** END of Learner ***/


GadeiP2P::~GadeiP2P() {
	// TODO Auto-generated destructor stub
}

} /* namespace gadei */
