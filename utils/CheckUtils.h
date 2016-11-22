/*
 * CheckUtils.h
 *
 *  Created on: Jun 21, 2016
 *      Author: weiz
 */

#ifndef CHECKUTILS_H_
#define CHECKUTILS_H_

#include "GadeiParams.h"
namespace gadei {

class CheckUtils{
public:
	static void printFloats(float *arr, size_t n);
	static void fastCheckWeights(float *weights, size_t n, float comp);
	static void timestamp();
};

} /* namespace gadei */

#endif /* CHECKUTILS_H_ */
