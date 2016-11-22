/*
 * GadeiFine.cpp
 *
 *  Created on: Jun 8, 2016
 *      Author: weiz
 */

#include "GadeiFine.h"
#include "GadeiGlobals.h"
#include "gadei/tester/TesterGlobals.h"
#include "utils/GadeiParams.h"
#include "utils/MemUtils.h"
#include <assert.h>
#include "utils/Logger.h"
namespace gadei {

GadeiFine::GadeiFine() {
	// TODO Auto-generated constructor stub

}

/*** beginning of Launcher section ***/
void GadeiFine::panguMemory(){
	g_role = LAUNCHER;
	assert(g_role == LAUNCHER);
	createGadeiGlobals();
	createpcqGlobals();
	createTesterGlobals();
}
/*** end of Launcher section ***/

/*********  beginning of PS section  **********/

void GadeiFine::copyOutParams(float *src){
    if(g_role == PS_ROLE){
    	Logger::log(INFO, "Initialized weights from PS on CPU, g_param_ptr:%08x, src: %08x, sz: %d ", (void*) g_param_ptr, (void*)src, GadeiParams::modelSize);
    	MemUtils::memcpyNLC((void*)g_param_ptr, false, (void*)src, false, GadeiParams::modelSize);
    }else if (g_role == WORKER){
    	Logger::log(INFO, "Initialized weights from Worker, g_param_ptr:%08x, src: %08x, sz: %d ", (void*) g_param_ptr, (void*)src, GadeiParams::modelSize);
    	MemUtils::memcpyNLC((void*)g_param_ptr, false, (void*)src, GadeiParams::onGPU, GadeiParams::modelSize);
    }else{
    	Logger::log(FATAL, "copyOutParams MUST not be used by Tester.");
    }



}

void GadeiFine::registerAsPS(){
	g_role = PS_ROLE;
	assert(g_role == PS_ROLE);
	registerGadeiGlobals();
	printGadeiGlobals();
	registerpcqGlobals();
	printpcqGlobals();
	registerTesterGlobals();
	ps = new PSProc(GadeiParams::numWorker);
}

void GadeiFine::consumeOneGradient() {
	ps->consumeOneGradient();
}

void GadeiFine::consumeOneWeight(){
	Logger::log(FATAL, "GadeiFine::consumeOneWeight() is not implemented");
}

void GadeiFine::psWorkerBarrier(){
  Logger::log(DEBUG, " about to barrier");
	pthread_barrier_wait(&(g_state->barrier)); // added on 2016-06-21
	  Logger::log(DEBUG, "finished barrier");
	
}

/*********  end of PS section  **********/


/*********  Worker Section ************/
void GadeiFine::registerAsALearner(int workerID){
	g_role = WORKER;
	assert(g_role == WORKER);
	registerGadeiGlobals();
	printGadeiGlobals();
	registerpcqGlobals();
	printpcqGlobals();
	worker = new WorkerProc(workerID);
	worker->init(); // init GPU memory and start push/pull thds
	
}

void GadeiFine::copyInParams(float *dst){
	if(g_role == WORKER){
		MemUtils::memcpyNLC((void*)dst, GadeiParams::onGPU, (void*)g_param_ptr, false, GadeiParams::modelSize);
	}
}

void GadeiFine::pushGrad(float* gradBuffer){
	worker->asyncSendGradients(gradBuffer);
}

void GadeiFine::pushWeights(float *weightsBuffer){
	Logger::log(FATAL, "GadeiFine::pushWeights is not implemented.");
}

bool GadeiFine::getWeights(float* weightsBuffer){
	return worker->asyncRecvParams(weightsBuffer);
}

bool GadeiFine::isFinished(){
		 return g_state->g_finished;
}

int GadeiFine::getWhichEpoch(){
	return g_state->whichEpoch;
}
/*** End of Worker Section ********/


/*** Tester Section ******/
void GadeiFine::registerAsTester(){
	g_role = TESTER;
	assert(g_role == TESTER);
	registerTesterGlobals();
	tester = new TestProc();
}

int GadeiFine::getWeightsForTesting(float* weightsBufferDst, int desiredEpochID){
	return tester->getWeightsForTesting(weightsBufferDst, desiredEpochID);
}
/***** End of Teseter Section ***/




GadeiFine::~GadeiFine() {
	switch(g_role){
	case TESTER:
		delete tester;
		break;
	case WORKER:
		delete worker;
		break;
	case PS_ROLE:
		delete ps;
		break;
	default:
		break;
	}
}

} /* namespace gadei */
