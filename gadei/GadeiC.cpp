/*
 * GadeiC.cpp
 *
 *  Created on: Jun 28, 2016
 *      Author: weiz
 */


#include "GadeiC.h"
#include "Gadei.h"
#include "GadeiFactory.h"
#include "utils/Logger.h"
#include "utils/GadeiParams.h"
#include "utils/commons.h"
#include <string.h>
#ifdef __cplusplus
extern "C"{
#endif
gadei::Gadei *gd = 0;
void initGadei(const char * confFileName){
	gd = gadei::GadeiFactory::generateGadei(std::string(confFileName));
	gadei::Logger::log(gadei::DEBUG, "gd is generated at %08x", gd);
}

/** setter for GadeiParams ***/
void setCI(int ci){
	gadei::GadeiParams::setCI(ci);
}

void setMiniBatchSize(int mu){
	gadei::GadeiParams::setMiniBatchSize(mu);
}
/** end of setter for GadeiParams ***/

void panguMemory(){
	gd->panguMemory();
}
void copyOutParams(float *src){
	gd->copyOutParams(src);
}
void copyInParams(float *dst){
	gd->copyInParams(dst);
}
void registerAsPS(){
	gd->registerAsPS();
}
void consumeOneGradient(){
	gd->consumeOneGradient();
}

void consumeOneWeight(){
	gd->consumeOneWeight();
}
void psWorkerBarrier(){
	gd->psWorkerBarrier();
}
void registerAsALearner(int workerID){
	gd->registerAsALearner(workerID);
}
void push(float* pushBuffer){

	gd->push(pushBuffer);
}

bool pull(float* pullBuffer){
	return gd->pull(pullBuffer);
}
bool isFinished(){
	return gd->isFinished();
}
int getWhichEpoch(){
	return gd->getWhichEpoch();
}

/*
void registerAsTester(){
	gd->registerAsTester();
}
int getWeightsForTesting(float* weightsBuffer, int epochID){
	return gd->getWeightsForTesting(weightsBuffer, epochID);
}
*/

void reclaimGadei(){
	delete gd;
}


int getPSUpdateRule(){
	return gadei::GadeiParams::psUpdateRule;
}

#ifdef __cplusplus
}
#endif

