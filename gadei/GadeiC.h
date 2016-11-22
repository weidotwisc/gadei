#ifndef GADEIC_H_
#define GADEIC_H_
#include <stdbool.h>

//#include <utils/GadeiParams.h>
#ifdef __cplusplus
extern "C" {
#endif
/* invoke gadeifactory method */
void initGadei(const char * confFileName);
/** beginning for c wrapper of Gadei.h */
void panguMemory();
void copyOutParams(float *src); // copy params from learner/PS to
void copyInParams(float *dst);
void registerAsPS();
void consumeOneGradient();
void consumeOneWeight();
void psWorkerBarrier();
void registerAsALearner(int workerID);
void pushGrad(float* gradBuffer);
void pushWeights(float *weightsBuffer);
bool getWeights(float* weightsBuffer);
void registerAsALearner(int workerID);
bool isFinished();
int getWhichEpoch();
void registerAsTester();
int getWeightsForTesting(float* weightsBuffer, int epochID);
void reclaimGadei();

int getPSUpdateRule();

#ifdef __cplusplus
}
#endif

#endif /* GADEIC_H_ */


