/*
 * GadeiFactory.cpp
 *
 *  Created on: Jun 8, 2016
 *      Author: weiz
 */

#include "GadeiFactory.h"
#include "gadei/gadeifine/GadeiFine.h"
#include "gadei/gadeimodelavg/GadeiModelAvg.h"
#include "gadei/gadeip2p/GadeiP2P.h"
namespace gadei {
bool GadeiFactory::gadeiParamsInitialized = false;
Gadei* GadeiFactory::generateGadei(std::string confFile){
	GadeiParams::initFromFile(confFile);
	GadeiFactory::gadeiParamsInitialized = true;
	// switch(GadeiParams::optLevel){ // a legacy name carrying from NLCSHM, probably rename it later
	// case LEVEL2:
	// 	return new GadeiFine();
	// default:
	// 	std::cerr<<"[C++] GadeiParams optLevel "<<GadeiParams::optLevel<<" not implemented yet."<<std::endl;
	// 	break;

	// }

	switch(GadeiParams::psUpdateRule){ // a legacy name carrying from NLCSHM, probably rename it later
	case ASGD:
		return new GadeiFine();
	case MAVG: /*fall through MAVG and CMAVG use the same Gadei instance*/
	case CMAVG:
	  return new GadeiModelAvg();
	case P2P:
		return new GadeiP2P();
	default:
	  std::cerr<<"[C++] GadeiParams ps update rule "<<GadeiParams::psUpdateRule<<" not implemented yet."<<std::endl;
		break;

	}
	return NULL;
}

} /* namespace gadei */
