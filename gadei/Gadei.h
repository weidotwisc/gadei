/*
 * Gadei.h
 *
 *  Created on: Jun 8, 2016
 *      Author: weiz
 */

#ifndef GADEI_H_
#define GADEI_H_
#include"../utils/macposix.h"
namespace gadei {

class Gadei {
public:

	/*** Launcher Section, the PanGu guy ***/
	/**
	 * allocate queue buffer and sync-related variables
	 */
	virtual void panguMemory() = 0;
	/*** end of Launcher Section ***/

	/*********  PS section  **********/

	/**
	 * copy from src to global parameter
	 */
	virtual void copyOutParams(float *src) = 0;

	/**
	 * copy into dst from global parameter
	 */
	virtual void copyInParams(float *dst) = 0;
	/**
	 * @param confFile configuration file
	 */
	virtual void registerAsPS() = 0 ;

	/**
	 * consume one gradient
	 */
	virtual void consumeOneGradient() = 0;

	/**
	 * consume one weight, added 2016-11-22
	 */
	virtual void consumeOneWeight() = 0;

	virtual void psWorkerBarrier() = 0;
	/*********  end of PS section  **********/


	/*********  Worker Section ************/
	/**
	 * @param confFile, configuration file
	 * @param workerID , worker id
	 */
	virtual void registerAsALearner(int workerID) = 0;

	/**
	 * Modified on 2016-11-29, push could either push weights or push gradients
	 * When it is gradBuffer, the gradient buffer, that Queue runtime needs to ship to the parameter server.
	 * This is a blocking call, when the call returns, the gradients in @gradBuffer has been staged safely, so that
	 * following training can overwrite gradBuffer
	 * When it is weightsBuffer, we implement the easiest model averaging approach
	 * @pushBuffer can be either on CPU or GPU
	 */
	virtual void push(float* pushBuffer) = 0;

	/**
	 * @param pullBuffer, the weights buffer used by learner.
	 * @return true if the weightsBuffer is filled with updated weights; false if the weightsBuffer is not re-filled
	 * This is a blocking call. That is after the call returns, @weightsBuffer contains weights used for the training.
	 * @weightsBuffer can be either on CPU or GPU.
	 */
	virtual bool pull(float* pullBuffer) = 0;




	/**
	 * @return training finished or not
	 */
	virtual bool isFinished() = 0 ;

	virtual int getWhichEpoch() = 0;

	/*** End of Worker Section ********/


	virtual ~Gadei(){};

};

} /* namespace gadei */

#endif /* GADEI_H_ */
