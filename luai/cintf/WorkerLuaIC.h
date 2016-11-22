#ifndef WORKERLUAIC_H_
#define WORKERLUAIC_H_
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
void initWorkerLuaIC(int workerID);
float* calGradeints();
float* getWorkerWeights();
#ifdef __cplusplus
}
#endif

#endif /* WORKERLUAIC_H_ */
