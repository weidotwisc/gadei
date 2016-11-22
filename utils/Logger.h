/*
 * Logger.h
 *
 *  Created on: Jun 12, 2016
 *      Author: weiz
 */

#ifndef LOGGER_H_
#define LOGGER_H_
#include <stdio.h>
#include <stdarg.h>
namespace gadei {
enum LOG_LEVEL{
	DEBUG,
	INFO,
	WARNING,
	FATAL
};

class Logger {
public:
	static LOG_LEVEL loglevel;
	static void log(LOG_LEVEL l, char *fmt, ...);

};

} /* namespace gadei */

#endif /* LOGGER_H_ */
