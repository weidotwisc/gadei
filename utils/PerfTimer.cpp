/*
 * PerfTimer.cpp
 *
 *  Created on: Mar 28, 2016
 *      Author: weiz
 */

#include "PerfTimer.h"
#include <iostream>
namespace gadei {

PerfTimer::PerfTimer(std::string name):name(name), totalTicks(0),totalDelta(0){

}

void PerfTimer::tic(){
	  gettimeofday(&start, NULL);
}

void PerfTimer::toc(){
	 gettimeofday(&end, NULL);
	 this->totalTicks++;
	 this->totalDelta += this->getDelta();
}

 float PerfTimer::getDelta() const {
    time_t startSec = start.tv_sec;
    suseconds_t startUSec = start.tv_usec;
    time_t endSec = end.tv_sec;
    suseconds_t endUSec = end.tv_usec;
    return float(((endSec - startSec) * 1e6 + (endUSec - startUSec)) / 1e6);
  }

void PerfTimer::report(){
	std::cout<<name<<" total ticks: "<< totalTicks<<" total delta(sec): "<<totalDelta<<std::endl;
}
} /* namespace shmnlc */
