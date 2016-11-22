/*
 * GadeiFine.h
 *
 *  Created on: Jun 8, 2016
 *      Author: weiz
 */

#ifndef GADEIFINE_H_
#define GADEIFINE_H_
#include "gadei/Gadei.h"
#include "PSProc.h"
#include "WorkerProc.h"
#include "gadei/tester/TestProc.h"
namespace gadei {

class GadeiFine: public Gadei {
public:
	GadeiFine();

	/*** beginning of Launcher section ***/
	void panguMemory();
	/*** end of Launcher section ***/

	/*** beginning of PS section ***/
	void registerAsPS();
	void copyOutParams(float *src);
	void consumeOneGradient();
	void consumeOneWeight();
	void psWorkerBarrier();
	/*********  end of PS section  **********/


	/*********  Worker Section ************/
	/**
	 * @param confFile, configuration file
	 * @param workerID , worker id
	 */
	 void registerAsALearner(int workerID);

	 void copyInParams(float *dst);
	/**
	 * @param gradBuffer, the gradient buffer, that Queue runtime needs to ship to the parameter server.
	 * This is a blocking call, when the call returns, the gradients in @gradBuffer has been staged safely, so that
	 * following training can overwrite @gradBuffer
	 * @gradBuffer can be either on CPU or GPU
	 */
	 void pushGrad(float* gradBuffer);

	 /**
	  * @param weightsBuffer, to support model averaging , added on 2016-09-27
	  */
	 void pushWeights(float *weightsBuffer);
	/**
	 * @param weightsBuffer, the weights buffer used by learner.
	 * @return true if the weightsBuffer is filled with updated weights; false if the weightsBuffer is not re-filled
	 * This is a blocking call. That is after the call returns, @weightsBuffer contains weights used for the training.
	 * @weightsBuffer can be either on CPU or GPU.
	 */
	 bool getWeights(float* weightsBuffer);

	 void registerAsTester();
	/**
	 * @param weightsBuffer, the weights buffer used by tester
	 * @param epochID, which epoch tester wants to test. User should call this function with a monotonously increased epochID,
	 * i.e., the queue runtime system doesn't keep history of the weights in memory.
	 * @return which epoch's weights have been returned.
	 */
	 int getWeightsForTesting(float* weightsBuffer, int epochID);

	/**
	 * @return training finished or not
	 */
	 bool isFinished();
	 int getWhichEpoch(); // added on 2016-07-11, get which epoch
	 ~GadeiFine();
private:
	 PSProc *ps;
	 WorkerProc *worker;
	 TestProc *tester;

};

} /* namespace gadei */

#endif /* GADEIFINE_H_ */
