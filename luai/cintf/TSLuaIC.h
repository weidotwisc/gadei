#ifndef TSLUAIC_H_
#define TSLUAIC_H_
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
void initTSLuaIC();
float* getWeightsPtr();
void testValid();
int getEpochsToTest();
#ifdef __cplusplus
}
#endif

#endif /* TSLUAIC_H_ */
