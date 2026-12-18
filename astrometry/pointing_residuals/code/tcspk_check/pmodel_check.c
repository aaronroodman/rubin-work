/* Evaluate a TPOINT model file with Rubin's TCSpk term code and print the 7-term summary
 * model (IA, IE, FLOP, CA, NPAE, AW, AN) [arcsec] at given Az, El [deg] and rotator angle
 * [deg, auxiliary reading 1]. The loop is tcsPup's, without tcsPmt (which needs SLALIB).
 *
 *   pmodel_check MODEL_FILE AZ EL ROT
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "tcs.h"

int tptPterm(int, double, double[], int, double[], double, double, int, double[3][3],
             int, int, int, char[][9], char[][9], int, double[3], double[7]);

#define D2R (M_PI / 180.0)
#define R2AS (180.0 * 3600.0 / M_PI)
#define LAT (-30.2446 * D2R)

int main(int argc, char **argv) {
    static TPMOD pmod;
    double aux[MAXAUX] = {0}, pmodel[7] = {0}, vw[3], vc[3], x, z;
    double ae2nm[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double az = atof(argv[2]) * D2R, el = atof(argv[3]) * D2R;
    double roll = M_PI - az, slat = sin(LAT), clat = cos(LAT);
    int i, j;
    if ((j = tcsIntpm(argv[1], &pmod))) { fprintf(stderr, "tcsIntpm %d\n", j); return 1; }
    aux[0] = atof(argv[4]);
    vw[0] = cos(roll) * cos(el); vw[1] = sin(roll) * cos(el); vw[2] = sin(el);
    x = vw[0]; z = vw[2];
    vw[0] = slat * x + clat * z;
    vw[2] = -clat * x + slat * z;
    for (i = 0; i < 3; i++) vc[i] = vw[i];
    for (i = 0; i < MAXTRM && pmod.model[i]; i++) {
        j = tptPterm(pmod.model[i], pmod.coeffv[i], aux, 0, vw, slat, clat, ALTAZ, ae2nm,
                     pmod.nterml, pmod.ntermx, pmod.nterms, pmod.coeffn, pmod.coform, 1,
                     vc, pmodel);
        if (j) { fprintf(stderr, "tptPterm %d\n", j); return 1; }
        vw[0] = vc[0]; vw[1] = vc[1]; vw[2] = vc[2];
    }
    for (i = 0; i < 7; i++) printf("%.6f ", pmodel[i] * R2AS);
    printf("\n");
    return 0;
}
