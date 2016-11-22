#ifndef PSLUAIC_H_
#define PSLUAIC_H_
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
void initPSLuaIC();
float* getFloatWeightsPtr();
#ifdef __cplusplus
}
#endif

#endif /* PSLUAIC_H_ */
