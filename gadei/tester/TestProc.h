/*
 * TestProc.h
 * Support testing in parallel to the training
 *  Created on: May 14, 2016
 *      Author: weiz
 */

#ifndef TESTPROC_H_
#define TESTPROC_H_
#include "utils/GadeiParams.h"
#include "TesterGlobals.h"
#include "utils/PerfTimer.h"
namespace gadei {

class TestProc {
public:
	TestProc();
	int getWeightsForTesting(float* weightsBuffer, int epochID);

	virtual ~TestProc();
private:

	int getWeights(float *dst);
	void copyInWeights(float * dst, float *src_weights);

};

} /* namespace gadei */

#endif /* TESTPROC_H_ */
