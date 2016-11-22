/*
 * PerfTimer.h
 *
 *  Created on: Mar 28, 2016
 *      Author: weiz
 */

#ifndef PERFTIMER_H_
#define PERFTIMER_H_
#include <string>
#include <sys/time.h>
namespace gadei {

class PerfTimer {
public:
	PerfTimer(){}
	PerfTimer(std::string name);
	void tic();
	void toc();
	float getDelta() const; // returns delta in seconds
	float getTotalDelta(); // return the total delta time in seconds
	void report();
private:
	struct timeval start;
	struct timeval end;
	std::string name;
	unsigned long totalTicks;
	float totalDelta; // total delta time (in sec)


};

} /* namespace shmnlc */

#endif /* PERFTIMER_H_ */
