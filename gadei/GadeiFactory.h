/*
 * GadeiFactory.h
 *
 *  Created on: Jun 8, 2016
 *      Author: weiz
 */

#ifndef GADEIFACTORY_H_
#define GADEIFACTORY_H_
#include "Gadei.h"
#include "utils/GadeiParams.h"
namespace gadei {

class GadeiFactory {
public:
	static bool gadeiParamsInitialized;
	static Gadei* generateGadei(std::string confFile);
};

} /* namespace gadei */

#endif /* GADEIFACTORY_H_ */
