// Raw native consumer. No Python, JS or sklearn runtime.
#include <stdio.h>
#include <math.h>
#include "bmath.h"

int main(void) {
    const double x[] = {1,2, 3,2, 5,2};
    const double y[] = {2,6,10};
    const double test[] = {0,2, 6,2};
    double state[7], predictions[2];
    if (bm_abi() != 1 ||
        bm_train(x,6,y,3,2,1.0,state,7) != 1 ||
        bm_predict(test,4,state,7,predictions,2) != 1 ||
        blood_last_trap_code() != 0) return 1;
    if (!(fabs(predictions[0]-1.5)<1e-12 && fabs(predictions[1]-10.5)<1e-12)) return 2;
    printf("native predictions %.8g %.8g\n", predictions[0], predictions[1]);
    return 0;
}
