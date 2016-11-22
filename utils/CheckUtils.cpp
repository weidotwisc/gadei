/*
 * CheckUtils.cpp
 *
 *  Created on: Jun 21, 2016
 *      Author: weiz
 */

#include "CheckUtils.h"
#include <sstream>
#include <iostream>
#include "Logger.h"
#include <ctime>
namespace gadei {

void CheckUtils::printFloats(float *arr, size_t n){
	for (size_t i = 0; i < n; ++i) {
		printf("%f ", arr[i]);
	}
}

void CheckUtils::fastCheckWeights(float *weights_ptr, size_t n, float comp){
	bool success = true;
	for (size_t i = 0; i < n; ++i) {
		if (weights_ptr[i] != comp) {
			std::stringstream ss;
			ss << "weights_ptr[" << i << "] is " << weights_ptr[i]
					<< ", but it should be " << comp
					<< std::endl;
			Logger::log(WARNING, "%s", ss.str().c_str());
			success = false;

		}
	}
	if (success) {
		Logger::log(INFO, "%s", "Check Weights passed! \n");
	} else {
		Logger::log(WARNING, "%s", "Check Weights failed! \n");
	}

}

void CheckUtils::timestamp(){
	time_t t = time(0);
	struct tm * now = localtime( & t );
	std::stringstream ss;
	ss <<"[Tester] "<<(now->tm_year + 1900)<<'-'<<(now->tm_mon + 1)<<'-'<<now->tm_mday<<" "<<now->tm_hour<<":"<<now->tm_min<<":"<<now->tm_sec;
	Logger::log(INFO, "%s",ss.str().c_str());
}

} /* namespace gadei */
