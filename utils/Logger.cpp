/*
 * Logger.cpp
 *
 *  Created on: Jun 12, 2016
 *      Author: weiz
 */

#include "Logger.h"
#include <stdlib.h>
namespace gadei {
LOG_LEVEL Logger::loglevel = INFO;
void Logger::log(LOG_LEVEL level, char *fmt, ...){
	if(level < loglevel){
		return;
	}
	va_list args;
	switch(level){
	case DEBUG:

		va_start(args, fmt);
		fprintf(stdout, "[C++ DEBUG] ");
		vfprintf(stdout, fmt, args);
		fprintf(stdout, "\n");
		va_end(args);
		break;
	case INFO:

		va_start(args, fmt);
		fprintf(stdout, "[C++ INFO] ");
		vfprintf(stdout, fmt, args);
		fprintf(stdout, "\n");
		va_end(args);
		break;
	case WARNING:

		va_start(args, fmt);
		fprintf(stderr, "[C++ WARNING] ");
		vfprintf(stderr, fmt, args);
		fprintf(stderr, "\n");
		va_end(args);
		break;
	case FATAL:

		va_start(args, fmt);
		fprintf(stderr, "[C++ FATAL] ");
		vfprintf(stderr, fmt, args);
		fprintf(stderr, "\n");
		va_end(args);
		exit(1);
	default:
		break;
	}


}
} /* namespace gadei */
