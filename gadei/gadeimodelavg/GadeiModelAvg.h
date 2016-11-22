/*
 * GadeiModelAvg.h
 *
 *  Created on: Nov 21, 2016
 *      Author: wei
 */

#ifndef GADEIMODELAVG_GADEIMODELAVG_H_
#define GADEIMODELAVG_GADEIMODELAVG_H_
#include "gadei/Gadei.h"
#include "MAVGPSProc.h"
#include "MAVGWorkerProc.h"
namespace gadei {

class GadeiModelAvg : public Gadei{
public:
	GadeiModelAvg();
	
	/*** Launcher Section, the PanGu guy ***/
	/**
	 * allocate queue buffer and sync-related variables
	 */
	void panguMemory() = 0;
	/*** end of Launcher Section ***/

	/*********  PS section  **********/

	/**
	 * copy from src to global parameter
	 */
	 void copyOutParams(float *src);

	/**
	 * copy into dst from global parameter
	 */
	 void copyInParams(float *dst);
	/**
	 * @param confFile configuration file
	 */
	void registerAsPS();

	/**
	 * consume one gradient
	 */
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

	/**
	 * @param gradBuffer, the gradient buffer, that Queue runtime needs to ship to the parameter server.
	 * This is a blocking call, when the call returns, the gradients in @gradBuffer has been staged safely, so that
	 * following training can overwrite @gradBuffer
	 * @gradBuffer can be either on CPU or GPU
	 */
	void pushGrad(float* gradBuffer);

	/**
	 * @param weightsBuffer
	 * push weights, to support model averaging. Added on 2016-09-29
	 */
	void pushWeights(float* weightsBuffer);
	/**
	 * @param weightsBuffer, the weights buffer used by learner.
	 * @return true if the weightsBuffer is filled with updated weights; false if the weightsBuffer is not re-filled
	 * This is a blocking call. That is after the call returns, @weightsBuffer contains weights used for the training.
	 * @weightsBuffer can be either on CPU or GPU.
	 */
	bool getWeights(float* weightsBuffer);
	/**
	 * @param weightsBuffer, the weights buffer used by tester
	 * @param epochID, which epoch tester wants to test. User should call this function with a monotonously increased epochID,
	 * i.e., the queue runtime system doesn't keep history of the weights in memory.
	 * @return which epoch's weights have been returned.
	 */


	/**
	 * @return training finished or not
	 */
	bool isFinished();

	int getWhichEpoch();

	/*** End of Worker Section ********/
	
	
	virtual ~GadeiModelAvg();
private:
    MAVGPSProc *ps;
	MAVGWorkerProc *worker;
};

} /* namespace gadei */

#endif /* GADEIMODELAVG_GADEIMODELAVG_H_ */
