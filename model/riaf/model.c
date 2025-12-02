#include "model.h"

#include "decs.h"
#include "coordinates.h"
#include "geometry.h"
#include "radiation.h"
#include "par.h"
#include "tetrads.h"

#include <ctype.h>
#include <string.h>

// Globals we're in charge of
double M_unit;
double L_unit;
double T_unit;
double U_unit;
double B_unit;
double RHO_unit;
// These actually set problem scale
double Te_unit = 1e11;
double Ne_unit = 5e6;

// Model parameters: private
static double MBH_solar = 4.3e6;

static double MBH;

double gam = 4./3;
// Require all these
double nth0, Te0, disk_h, pow_nth, pow_T;
// Default fully keplerian, no infall velocity
double keplerian_factor = 1.;
double infall_factor = 0.;
double r_isco;

typedef enum {
  B_GEOM_RADIAL,
  B_GEOM_VERTICAL,
  B_GEOM_DIPOLE,
  B_GEOM_QUADRUPOLE,
  B_GEOM_PARABOLIC,
  B_GEOM_COMBINED,
  B_GEOM_TOROIDAL
} BFieldGeometry;

static const double DIP_NU = 0.75;
static const double DIP_MU = 4.0;
static const double DIP_R0 = 4.0; // r_g

static BFieldGeometry b_geometry = B_GEOM_TOROIDAL;
static char b_geometry_name[STRLEN] = "toroidal";
static double B0_target = 5.0; // value in gauss;
static double parabolic_k = 0.75;
static double combined_p0 = -100.0;
static double B_scale = 1.0;
static int B_scale_ready = 0;
static int reverse_b_field = 0;
static double b_direction_sign = 1.0;

typedef struct {
  double aphi;
  double dA_dr;
  double dA_dth;
} AphiData;

static int strings_equal_ci(const char *a, const char *b);
static double hemisphere_sign(double cos_th);
static double abs_cos_with_floor(double cos_th);
static void set_b_geometry_from_name(void);
static void compute_aphi_data(double r, double th, AphiData *out);
static void compute_aphi_radial(double r, double th, AphiData *out);
static void compute_aphi_vertical(double r, double th, AphiData *out);
static void compute_aphi_dipole(double r, double th, AphiData *out);
static void compute_aphi_quadrupole(double r, double th, AphiData *out);
static void compute_aphi_parabolic(double r, double th, AphiData *out);
static void compute_aphi_combined(double r, double th, AphiData *out);
static void update_b_direction(void);

/**
 * This is a template for analytic problems, which consist of prescription:
 * X,K -> 4-vectors Ucon/cov, Bcon/cov
 * And either:
 * X,K -> emission coefficients jS, alphaS, rhoS
 * or:
 * X,K -> e- density and temperature ne, Thetae
 */

// Forward declarations for non-public functions
void set_units();

//// INITIALIZATION: Functions called from elsewhere in ipole ////

/**
 * This function is called for each word/value pair ipole encounters,
 * either from a parfile or the command line.
 * You can define new pairs here, skim what you need of ipole's defaults, or whatever
 * 
 * ipole will not warn on unspecified parameters. Have good defaults (set on declaration)
 */
void try_set_model_parameter(const char *word, const char *value)
{
  // Test the given word against our parameters' names,
  // and if it matches set the corresponding global
  set_by_word_val(word, value, "MBH", &MBH_solar, TYPE_DBL);
  set_by_word_val(word, value, "Ne_unit", &Ne_unit, TYPE_DBL);
  set_by_word_val(word, value, "Te_unit", &Te_unit, TYPE_DBL);
  // TODO NEED to move this into main parameters
  set_by_word_val(word, value, "rmax_geo", &rmax_geo, TYPE_DBL);
  set_by_word_val(word, value, "rmin_geo", &rmin_geo, TYPE_DBL);

  // Geometry parameters
  set_by_word_val(word, value, "a", &a, TYPE_DBL);
  // Fluid parameter (only used for pressure calculation for beta)
  set_by_word_val(word, value, "gam", &gam, TYPE_DBL);
  // RIAF model parameters, from Odyssey.
  // Note nth0,Te0 are *different* as they are unitless!
  set_by_word_val(word, value, "nth0", &nth0, TYPE_DBL);
  set_by_word_val(word, value, "Te0", &Te0, TYPE_DBL);
  set_by_word_val(word, value, "disk_h", &disk_h, TYPE_DBL);
  set_by_word_val(word, value, "pow_nth", &pow_nth, TYPE_DBL);
  set_by_word_val(word, value, "pow_T", &pow_T, TYPE_DBL);
  // Inflow model parameters
  set_by_word_val(word, value, "keplerian_factor", &keplerian_factor, TYPE_DBL);
  set_by_word_val(word, value, "infall_factor", &infall_factor, TYPE_DBL);

  int prev_reverse = reverse_b_field;
  set_by_word_val(word, value, "reverse_b_field", &reverse_b_field, TYPE_INT);
  if (reverse_b_field != prev_reverse) {
    update_b_direction();
  }

  if (strings_equal_ci(word, "b_geometry")) {
    strncpy(b_geometry_name, value, sizeof(b_geometry_name) - 1);
    b_geometry_name[sizeof(b_geometry_name) - 1] = '\0';
    set_b_geometry_from_name();
  }

  if (strings_equal_ci(word, "B0")) {
    sscanf(value, "%lf", &B0_target);
  }

  if (strings_equal_ci(word, "combined_p0")) {
    sscanf(value, "%lf", &combined_p0);
  }

  if (strings_equal_ci(word, "parabolic_k")) {
    sscanf(value, "%lf", &parabolic_k);
  }

  // Normal ipole pulls this, but we also need it for the GRRT problems
  // and this is easier than grabbing it from the 'params' struct
  //set_by_word_val(word, value, "freqcgs", &freqcgs, TYPE_DBL);
}

void verify_bfield_normalization(void)
{
  fprintf(stderr, "\n");
  fprintf(stderr, "=== Verifying B-field Normalization ===\n");
  
  // 测试1: 验证参考点 (r=3rg, θ=π/2) 是否达到目标值
  fprintf(stderr, "\nTest 1: Reference point verification\n");
  double X_ref[NDIM];
  X_ref[0] = 0.0;
  X_ref[1] = log(3.0);
  X_ref[2] = 0.5;
  X_ref[3] = 0.0;
  
  double B_ref = get_model_b(X_ref);
  double error_ref = fabs(B_ref - B0_target) / B0_target * 100.0;
  
  fprintf(stderr, "  r=3rg, θ=π/2, φ=0:\n");
  fprintf(stderr, "    B = %.6f G (target: %.6f G)\n", B_ref, B0_target);
  fprintf(stderr, "    Error: %.4f%%\n", error_ref);
  
  if (error_ref < 0.01) {
    fprintf(stderr, "    ✓ PASS\n");
  } else {
    fprintf(stderr, "    ✗ FAIL (error too large)\n");
  }
  
  // 测试2: 验证 φ 方向的轴对称性
  fprintf(stderr, "\nTest 2: Axisymmetry verification (r=3rg, θ=π/2)\n");
  double max_deviation = 0.0;
  
  for (int i = 0; i <= 8; i++) {
    double phi = i * M_PI / 4.0;
    X_ref[3] = phi;
    double B = get_model_b(X_ref);
    double deviation = fabs(B - B0_target) / B0_target * 100.0;
    
    fprintf(stderr, "  φ=%.3f (%.2fπ): B=%.6f G, deviation=%.4f%%\n", 
            phi, phi/M_PI, B, deviation);
    
    if (deviation > max_deviation) {
      max_deviation = deviation;
    }
  }
  
  fprintf(stderr, "  Maximum deviation: %.4f%%\n", max_deviation);
  if (max_deviation < 0.01) {
    fprintf(stderr, "  ✓ PASS (axisymmetric)\n");
  } else {
    fprintf(stderr, "  ✗ FAIL (not axisymmetric)\n");
  }
  
  // 测试3: 检查其他位置的磁场强度
  fprintf(stderr, "\nTest 3: B-field at different locations\n");
  double test_points[][3] = {
    {3.0,  M_PI/2.0, 0.0},  // 参考点
    {5.0,  M_PI/2.0, 0.0},  // 赤道面，更远
    {3.0,  M_PI/4.0, 0.0},  // 中纬度
    {3.0,  M_PI/3.0, 0.0},  // 另一纬度
    {10.0, M_PI/2.0, 0.0},  // 远处
    {2.0,  M_PI/2.0, 0.0},  // 接近视界
  };
  
  fprintf(stderr, "  Location               B [G]       Ratio to ref\n");
  fprintf(stderr, "  -------------------- ----------- --------------\n");
  
  for (int i = 0; i < 6; i++) {
    double X[NDIM];
    X[0] = 0.0;
    X[1] = log(test_points[i][0]);
    X[2] = test_points[i][1] / M_PI;
    X[3] = test_points[i][2];
    
    double B = get_model_b(X);
    double ratio = B / B0_target;
    
    fprintf(stderr, "  r=%4.1frg, θ=%5.3f   %10.6f   %10.6f\n", 
            test_points[i][0], test_points[i][1], B, ratio);
  }
  
  // 测试4: 验证代码单位和物理单位的转换
  fprintf(stderr, "\nTest 4: Unit conversion check\n");
  X_ref[0] = 0.0;
  X_ref[1] = log(3.0);
  X_ref[2] = 0.5;
  X_ref[3] = 0.0;
  
  double Kcon[NDIM] = {0};
  double Ucon[NDIM], Ucov[NDIM], Bcon[NDIM], Bcov[NDIM];
  get_model_fourv(X_ref, Kcon, Ucon, Ucov, Bcon, Bcov);
  
  double Bsq = 0.0;
  MULOOP Bsq += Bcon[mu] * Bcov[mu];
  double B_code = sqrt(fabs(Bsq));
  double B_phys = B_code * B_unit;
  
  fprintf(stderr, "  B in code units:     %.6f\n", B_code);
  fprintf(stderr, "  B_unit:              %.6f G\n", B_unit);
  fprintf(stderr, "  B in physical units: %.6f G\n", B_phys);
  fprintf(stderr, "  Target B:            %.6f G\n", B0_target);
  fprintf(stderr, "  Match: %s\n", 
          fabs(B_phys - B0_target) < 1e-4 ? "✓ YES" : "✗ NO");
  
  fprintf(stderr, "========================================\n\n");
}

/**
 * Initialization takes boundary times, for slow light.  Most analytic models won't use them.
 */
void init_model(double *tA, double *tB)
{
  // Set all the geometry globals we need
  // TODO do this in geometry?  Deal with model/geom interface...
  use_eKS_internal = 0;
  metric = METRIC_MKS;
  hslope = 1.0;

  // We already set stuff from parameters, so set_units here
  set_units();
  set_b_geometry_from_name();
  update_b_direction();

  fprintf(stderr, "Running RIAF model with a=%g, nth0=%g, Te0=%g, disk_h=%g, pow_nth=%g, pow_T=%g\n",
          a, nth0, Te0, disk_h, pow_nth, pow_T);
  fprintf(stderr, "Velocity model: Keplerian by %g, infall rate %g\n",
          keplerian_factor, infall_factor);
  fprintf(stderr, "Magnetic geometry: %s, B0=%g G, combined_p0=%g, parabolic_k=%g\n",
          b_geometry_name, B0_target, combined_p0, parabolic_k);
  // TODO B field when there are params

  double X_ref[NDIM];
  X_ref[0] = 0.0;           // t
  X_ref[1] = log(3.0);      // r = 3 rg
  X_ref[2] = 0.5;           // θ = π/2
  X_ref[3] = 0.0;           // φ
  // 计算该点的四速度和磁场
  double Kcon[NDIM] = {0};
  double Ucon[NDIM], Ucov[NDIM], Bcon[NDIM], Bcov[NDIM];
  get_model_fourv(X_ref, Kcon, Ucon, Ucov, Bcon, Bcov);
  double Bsq_ref = 0.0;
  MULOOP Bsq_ref += Bcon[mu] * Bcov[mu];
  
  // 磁场强度 (code units)
  double B_ref = sqrt(fabs(Bsq_ref))*B_unit;
  // 计算归一化因子
  if (B_ref > SMALL) {
    B_scale = B0_target / B_ref;
  } else {
    B_scale = 1.0;
    fprintf(stderr, "WARNING: B-field at reference point is too small (%g G)\n", B_ref);
  }
  
  B_scale_ready = 1;

  verify_bfield_normalization();

  // 输出归一化信息
  fprintf(stderr, "\n");
  fprintf(stderr, "=== B-field Normalization ===\n");
  fprintf(stderr, "Reference point: r=3rg, θ=π/2\n");
  fprintf(stderr, "  Unnormalized B: %g G\n", B_ref);
  fprintf(stderr, "  Target B:       %g G\n", B0_target);
  fprintf(stderr, "  Scale factor:   %g\n", B_scale);
  fprintf(stderr, "  B_unit:         %g G\n", B_unit);
  fprintf(stderr, "=============================\n\n");
}

void set_units()
{
  // Derive units we actually need
  // We already have Te_unit as a parameter
  MBH = MBH_solar * MSUN;
  L_unit = GNEWT * MBH / (CL * CL);
  T_unit = L_unit / CL;
  
  RHO_unit = Ne_unit * (MP + ME);
  B_unit = CL * sqrt(4.*M_PI*RHO_unit);
  M_unit = RHO_unit * pow(L_unit, 3);

  // Set all the geometry for coordinates.c
  // TODO function like initialize_coordinates, that makes sure these are all set.
  R0 = 0.;
  Rh = 1 + sqrt(1. - a * a);
  // These are for tracing.  We only *emit* inside *_geo parameters
  Rin = Rh;
  Rout = rmax_geo;

  double z1 = 1. + pow(1. - a * a, 1. / 3.) * (pow(1. + a, 1. / 3.) + pow(1. - a, 1. / 3.));
  double z2 = sqrt(3. * a * a + z1 * z1);
  r_isco = 3. + z2 - copysign(sqrt((3. - z1) * (3. + z1 + 2. * z2)), a);
  startx[0] = 0.0;
  startx[1] = log(Rin);
  startx[2] = 0.0;
  startx[3] = 0.0;
  stopx[0] = 0.0;
  stopx[1] = log(Rout);
  stopx[2] = 1.0;
  stopx[3] = 2*M_PI;
  MULOOP cstartx[mu] = startx[mu];
  MULOOP cstopx[mu] = stopx[mu];
}

static int strings_equal_ci(const char *a, const char *b)
{
  while (*a && *b) {
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
      return 0;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

static double hemisphere_sign(double cos_th)
{
  return cos_th >= 0.0 ? 1.0 : -1.0;
}

static double abs_cos_with_floor(double cos_th)
{
  return fmax(fabs(cos_th), 1e-12);
}

static void set_b_geometry_from_name(void)
{
  if (strings_equal_ci(b_geometry_name, "radial")) {
    b_geometry = B_GEOM_RADIAL;
  } else if (strings_equal_ci(b_geometry_name, "vertical")) {
    b_geometry = B_GEOM_VERTICAL;
  } else if (strings_equal_ci(b_geometry_name, "dipole")) {
    b_geometry = B_GEOM_DIPOLE;
  } else if (strings_equal_ci(b_geometry_name, "quadrupole")) {
    b_geometry = B_GEOM_QUADRUPOLE;
  } else if (strings_equal_ci(b_geometry_name, "parabolic")) {
    b_geometry = B_GEOM_PARABOLIC;
  } else if (strings_equal_ci(b_geometry_name, "combined")) {
    b_geometry = B_GEOM_COMBINED;
  } else {
    b_geometry = B_GEOM_TOROIDAL;
  }
}

static void compute_aphi_radial(double r, double th, AphiData *out)
{
  (void)r;
  double cos_th = cos(th);
  double sin_th = sin(th);

  out->aphi = 1.0 - fabs(cos_th);
  out->dA_dr = 0.0;
  out->dA_dth = sin_th * hemisphere_sign(cos_th);
}

static void compute_aphi_vertical(double r, double th, AphiData *out)
{
  double cos_th = cos(th);
  double sin_th = sin(th);

  out->aphi = r * sin_th;
  out->dA_dr = sin_th;
  out->dA_dth = r * cos_th;
}

static void compute_aphi_dipole(double r, double th, AphiData *out)
{
  double cos_th = cos(th);
  double sin_th = sin(th);
  double abs_cos = abs_cos_with_floor(cos_th);

  double Fm_pow = pow(cos_th, DIP_MU);
  double Fp_pow = pow(cos_th, DIP_MU);
  double Fm = 1.0 - Fm_pow;
  double Fp = 1.0 + Fp_pow;
  double lnFp = log(Fp);
  double r_term = pow(r + DIP_R0, DIP_NU);

  out->aphi = 0.5 * (r_term * Fm + 2.0 * Fp * (1.0 - lnFp));

  out->dA_dr = (0.375*(1 - pow(cos(th),4)))/pow(4 + r,0.25);

  out->dA_dth = pow(cos_th,3)*(2.*pow(4 + r,0.75) + 
                  4.*log(1 + pow(cos_th,4)))*sin_th;
}

static void compute_aphi_quadrupole(double r, double th, AphiData *out)
{
  AphiData dip_data;
  compute_aphi_dipole(r, th, &dip_data);
  double cos_th = cos(th);
  double sin_th = sin(th);

  out->aphi = dip_data.aphi * cos_th;
  out->dA_dr = dip_data.dA_dr * cos_th;
  out->dA_dth = (-1. - 0.5*pow(4 + r,0.75) + 
     1.*log(1 + pow(cos_th,4)) + 
     pow(cos_th,4)*
      (-1. + 2.5*pow(4 + r,0.75) + 
        5.*log(1 + pow(cos_th,4))))*sin_th;
}

static void compute_aphi_parabolic(double r, double th, AphiData *out)
{
  double cos_th = cos(th);
  double sin_th = sin(th);
  double abs_cos = fabs(cos_th);
  double r_safe = fmax(r, 1e-12);
  double radial_factor = pow(r_safe, parabolic_k);
  double angular = 1.0 - abs_cos;

  out->aphi = radial_factor * angular;
  if (parabolic_k == 0.0) {
    out->dA_dr = 0.0;
  } else {
    out->dA_dr = parabolic_k * pow(r_safe, parabolic_k - 1.0) * angular;
  }
  out->dA_dth = radial_factor * sin_th * hemisphere_sign(cos_th);
}

static void compute_aphi_combined(double r, double th, AphiData *out)
{
  double cos_th = cos(th);
  double sin_th = sin(th);
  double r2 = r * r;
  double a2 = a * a;
  double bl_gcov[NDIM][NDIM], bl_gcon[NDIM][NDIM];
  gcov_bl(r, th, bl_gcov);
  gcon_func(bl_gcov, bl_gcon);

  double g_tphi = bl_gcov[0][3];
  double g_phiphi = bl_gcov[3][3];

  double C_num = (r2 + a2) * fabs(cos_th);
  double C_den = r2 + a2 * cos_th * cos_th;
  double C = 0.0;
  if (C_den > SMALL) {
    C = C_num / C_den;
  }

  out->aphi = g_phiphi + 2.0 * a * g_tphi + combined_p0 * C;

  out->dA_dr = ((-7*pow(a,4) + 3*pow(a,4)*r + 12*pow(a,2)*pow(r,2) + 8*pow(a,2)*pow(r,3) + 8*pow(r,5) - 
       8*pow(a,2)*combined_p0*r*fabs(cos(th)) + 4*pow(a,2)*(pow(a,2)*(-2 + r) + pow(r,2)*(1 + 2*r))*cos(2*th) - 
       pow(a,4)*cos(4*th) + pow(a,4)*r*cos(4*th))*pow(sin(th),2))/(4.*pow(pow(r,2) + pow(a,2)*pow(cos(th),2),2));

  double mu = 1.0 + a2 * cos_th * cos_th / r2;
  double dmu_dth = -2.0 * a2 * sin_th * cos_th / r2;
  double sin_sq = sin_th * sin_th;
  double sin_cubed = sin_sq * sin_th;
  double sin_fourth = sin_sq * sin_sq;
  double inv_mu = 1.0 / mu;
  double inv_mu2 = inv_mu * inv_mu;

  double term_gphiphi = 2.0 * (r2 + a2) * sin_th * cos_th
    + (2.0 * a2 / r) * (4.0 * sin_cubed * cos_th * inv_mu - sin_fourth * dmu_dth * inv_mu2);
  double term_gtphi = (-4.0 * a2 / r) * (2.0 * sin_th * cos_th * inv_mu - sin_sq * dmu_dth * inv_mu2);

  double term_C = 0.0;
  if (C_den > SMALL) {
    double C_den_sq = C_den * C_den;
    term_C = combined_p0 * (r2 + a2) * sin_th * hemisphere_sign(cos_th)
      * (a2 * cos_th * cos_th - r2) / C_den_sq;
  }

  out->dA_dth = term_gphiphi + term_gtphi + term_C;
}

static void compute_aphi_data(double r, double th, AphiData *out)
{
  switch (b_geometry) {
    case B_GEOM_RADIAL:
      compute_aphi_radial(r, th, out);
      break;
    case B_GEOM_VERTICAL:
      compute_aphi_vertical(r, th, out);
      break;
    case B_GEOM_DIPOLE:
      compute_aphi_dipole(r, th, out);
      break;
    case B_GEOM_QUADRUPOLE:
      compute_aphi_quadrupole(r, th, out);
      break;
    case B_GEOM_PARABOLIC:
      compute_aphi_parabolic(r, th, out);
      break;
    case B_GEOM_COMBINED:
      compute_aphi_combined(r, th, out);
      break;
    case B_GEOM_TOROIDAL:
    default:
      out->aphi = 0.0;
      out->dA_dr = 0.0;
      out->dA_dth = 0.0;
      break;
  }
}


static void update_b_direction(void)
{
  b_direction_sign = reverse_b_field ? -1.0 : 1.0;
}

void output_hdf5()
{
  hdf5_set_directory("/header/");
  double zero = 0;
  hdf5_write_single_val(&zero, "t", H5T_IEEE_F64LE);
  hdf5_write_single_val(&a, "a", H5T_IEEE_F64LE);

  // TODO output all riaf terms

  hdf5_make_directory("units");
  hdf5_set_directory("/header/units/");
  // TODO set M_unit correctly
  hdf5_write_single_val(&zero, "M_unit", H5T_IEEE_F64LE);
  hdf5_write_single_val(&L_unit, "L_unit", H5T_IEEE_F64LE);
  hdf5_write_single_val(&T_unit, "T_unit", H5T_IEEE_F64LE);
  hdf5_write_single_val(&Ne_unit, "Ne_unit", H5T_IEEE_F64LE);
  hdf5_write_single_val(&Te_unit, "Te_unit", H5T_IEEE_F64LE);

  hdf5_set_directory("/");
}

//// INTERFACE: Functions called from elsewhere in ipole ////
double get_model_ne(double X[NDIM])
{
  // Matter model defined in Gold et al 2020 section 3
  double r, th;
  bl_coord(X, &r, &th);
  double zc=r*cos(th);
  double rc=r*sin(th);
  return nth0 * exp(-zc*zc/2./rc/rc/disk_h/disk_h) * pow(r,pow_nth) * Ne_unit;
}

double get_model_thetae(double X[NDIM])
{
  double r, th;
  bl_coord(X, &r, &th);
  return Te0 * pow(r, pow_T) * Te_unit * KBOL / (ME*CL*CL); 
}

double get_model_b(double X[NDIM])
{
  double Ucon[NDIM],Bcon[NDIM];
  double Ucov[NDIM],Bcov[NDIM];
  double Kcon[NDIM] = {0}; // TODO interface change if we ever need a real one here
  get_model_fourv(X, Kcon, Ucon, Ucov, Bcon, Bcov);
  return sqrt(fabs(Bcon[0]*Bcov[0] + Bcon[1]*Bcov[1] + Bcon[2]*Bcov[2] + Bcon[3]*Bcov[3])) * B_unit;
}
// TODO?
double get_model_sigma(double X[NDIM]) {return 0.;}
double get_model_beta(double X[NDIM]) {return 0.;}

void get_model_fourv(double X[NDIM], double Kcon[NDIM], double Ucon[NDIM], double Ucov[NDIM],
                     double Bcon[NDIM], double Bcov[NDIM])
{
  double r, th;
  bl_coord(X, &r, &th);

  // Metrics: BL
  double bl_gcov[NDIM][NDIM], bl_gcon[NDIM][NDIM];
  gcov_bl(r, th, bl_gcov);
  gcon_func(bl_gcov, bl_gcon);
  // Native
  double gcov[NDIM][NDIM], gcon[NDIM][NDIM];
  gcov_func(X, gcov);
  gcon_func(gcov, gcon);


  // Get the 4-velocity
  double bl_Ucon[NDIM];
  double bl_Ucov[NDIM];
  double omegaK, omegaFF, omega;
  double K, ur, ut;
  if (r < Rh) {
    // Inside r_h, none, 视界内本来也不存在静止观察者，这个配置不是真正物理解，只是“反正这块不会参与外部观测，随便填一个安全的 timelike 四速度
    bl_Ucov[0] = -1;
    bl_Ucov[1] = 0.;
    bl_Ucov[2] = 0.;
    bl_Ucov[3] = 0.;
    flip_index(bl_Ucov, bl_gcon, bl_Ucon);
  } else if (r < r_isco) {
    // Inside r_isco, freefall
    double omegaK_isco = 1. / (pow(r_isco, 3./2) + a); // 赤道面上有角动量的 Kepler 圆轨道角速度 at ISCO
  
    // Get conserved quantities at the ISCO... ur=0, uth=0, uphi/ut=omegaK_isco ,th = pi/2
    double bl_Ucon_isco[NDIM], bl_Ucov_isco[NDIM];
    bl_Ucon_isco[0] = 1.0;
    bl_Ucon_isco[1] = 0.0;
    bl_Ucon_isco[2] = 0.0;
    bl_Ucon_isco[3] = omegaK_isco;

    double bl_gcov_isco[NDIM][NDIM];
    gcov_bl(r_isco, th, bl_gcov_isco);

    normalize(bl_Ucon_isco, bl_gcov_isco);
    flip_index(bl_Ucon_isco, bl_gcov_isco, bl_Ucov_isco);
    double e = bl_Ucov_isco[0];
    double l = bl_Ucov_isco[3];

    // ...then set the infall velocity and find omega
    double bl_Ucon_tmp[NDIM], bl_Ucov_tmp[NDIM];
    double K_con = bl_gcon[0][0] * e * e + 2.0 * bl_gcon[0][3] * e * l + bl_gcon[3][3] * l * l;
    double urk_precut = -(1.0 + K_con) / bl_gcon[1][1];
    double urk = -sqrt(fmax(0.0, urk_precut));
    bl_Ucov_tmp[0] = e;
    bl_Ucov_tmp[1] = urk;
    bl_Ucov_tmp[2] = 0.0;
    bl_Ucov_tmp[3] = l;
    flip_index(bl_Ucov_tmp, bl_gcon, bl_Ucon_tmp);
    omegaK = bl_Ucon_tmp[3] / bl_Ucon_tmp[0];

    omegaFF = bl_gcon[0][3] / bl_gcon[0][0];
    // Compromise
    omega = omegaK + (1 - keplerian_factor)*(omegaFF - omegaK);

    // Then set the infall rate
    double urFF = -sqrt(fmax(0.0, -(1.0 + bl_gcon[0][0]) * bl_gcon[1][1]));
    ur = bl_Ucon_tmp[1] + infall_factor * (urFF - bl_Ucon_tmp[1]);

#if DEBUG
    if (fabs(ur) < 1e-10) {
      fprintf(stderr, "Bad ur: ur is %g\n", ur);
      fprintf(stderr, "Ucon BL: %g %g %g %g\n",
              bl_Ucon_tmp[0], bl_Ucon_tmp[1], bl_Ucon_tmp[2], bl_Ucon_tmp[3]);
      fprintf(stderr, "Ucov BL: %g %g %g %g\n",
              bl_Ucov_tmp[0], bl_Ucov_tmp[1], bl_Ucov_tmp[2], bl_Ucov_tmp[3]);
      fprintf(stderr, "urk was %g (%g pre-cut), e & l were %g %g\n", urk, urk_precut, e, l);
    }
#endif

    // Finally, get Ucon in BL coordinates
    K = bl_gcov[0][0] + 2*omega*bl_gcov[0][3] + omega*omega*bl_gcov[3][3]; //Uphi=omega*Ut
    ut = sqrt(fmax(0.0, -(1. + ur*ur*bl_gcov[1][1]) / K));
    bl_Ucon[0] = ut;
    bl_Ucon[1] = ur;
    bl_Ucon[2] = 0.;
    bl_Ucon[3] = omega * ut; // u^phi = 0
    // Get BL covariant components for use in magnetic 4-vector construction
    flip_index(bl_Ucon, bl_gcov, bl_Ucov);
  } else {
    // Outside r_isco, Keplerian
    omegaK = 1. / (pow(r, 3./2) + a); // 赤道面上有角动量的 Kepler 圆轨道角速度
    omegaFF = bl_gcon[0][3] / bl_gcon[0][0]; // 零角动量观察者”（Zero Angular Momentum Observer, ZAMO），

    // Compromise
    omega = omegaK + (1 - keplerian_factor)*(omegaFF - omegaK);
    // Set infall rate
    ur = infall_factor * -sqrt(fmax(0.0, -(1.0 + bl_gcon[0][0]) * bl_gcon[1][1])); //E=1，L=0 的自由落体速度

    // Get the normal observer velocity for Ucon/Ucov, in BL coordinates
    K = bl_gcov[0][0] + 2*omega*bl_gcov[0][3] + omega*omega*bl_gcov[3][3];
    ut = sqrt(fmax(0.0, -(1. + ur*ur*bl_gcov[1][1]) / K));
    bl_Ucon[0] = ut;
    bl_Ucon[1] = ur;
    bl_Ucon[2] = 0.;
    bl_Ucon[3] = omega * ut;
    // Get BL covariant components for use in magnetic 4-vector construction
    flip_index(bl_Ucon, bl_gcov, bl_Ucov);
  }


  // Transform to KS coordinates,
  double ks_Ucon[NDIM];
  bl_to_ks(X, bl_Ucon, ks_Ucon);
  // then to our coordinates,  由 BL 坐标变到 KS 坐标再到代码的本地坐标
  vec_from_ks(X, ks_Ucon, Ucon);

  // and grab Ucov
  flip_index(Ucon, gcov, Ucov);


  // Check
#if DEBUG
  //if (r < r_isco) { fprintf(stderr, "ur = %g\n", Ucon[1]); }
  double dot_U = Ucon[0]*Ucov[0] + Ucon[1]*Ucov[1] + Ucon[2]*Ucov[2] + Ucon[3]*Ucov[3];
  double sum_U = Ucon[0]+Ucon[1]+Ucon[2]+Ucon[3];
  // Following condition gets handled better above
  // (r < r_isco && fabs(Ucon[1]) < 1e-10) ||
  if (get_fluid_nu(Kcon, Ucov) == 1. ||
      fabs(fabs(dot_U) - 1.) > 1e-10 || sum_U < 0.1) {
    flip_index(bl_Ucon, bl_gcov, bl_Ucov);
    fprintf(stderr, "RIAF model problem at r, th, phi = %g %g %g\n", r, th, X[3]);
    fprintf(stderr, "Omega K: %g FF: %g Final: %g K: %g ur: %g ut: %g\n",
            omegaK, omegaFF, omega, K, ur, ut);
    fprintf(stderr, "K1: %g K2: %g K3: %g\n", bl_gcov[0][0], 2*omega*bl_gcov[0][3], omega*omega*bl_gcov[3][3]);
    fprintf(stderr, "Ucon BL: %g %g %g %g\n", bl_Ucon[0], bl_Ucon[1], bl_Ucon[2], bl_Ucon[3]);
    fprintf(stderr, "Ucon KS: %g %g %g %g\n", ks_Ucon[0], ks_Ucon[1], ks_Ucon[2], ks_Ucon[3]);
    fprintf(stderr, "Ucon native: %g %g %g %g\n", Ucon[0], Ucon[1], Ucon[2], Ucon[3]);
    fprintf(stderr, "Ucov: %g %g %g %g\n", Ucov[0], Ucov[1], Ucov[2], Ucov[3]);
    fprintf(stderr, "Ubl.Ubl: %g\n", bl_Ucov[0]*bl_Ucon[0]+bl_Ucov[1]*bl_Ucon[1]+
                                    bl_Ucov[2]*bl_Ucon[2]+bl_Ucov[3]*bl_Ucon[3]);
    fprintf(stderr, "U.U: %g\n", Ucov[0]*Ucon[0]+Ucov[1]*Ucon[1]+Ucov[2]*Ucon[2]+Ucov[3]*Ucon[3]);
  }
#endif

  double bl_B_lab_con[NDIM];
  double gdet = gdet_func(bl_gcov); // sqrt{|g|}
  double inv_gdet = 0.0;
  if (gdet > SMALL) {
    inv_gdet = 1.0 / gdet;
  }

  double Br = 0.0, Bth = 0.0, Bphi = 0.0;

  if (b_geometry == B_GEOM_TOROIDAL) {
    Bphi = inv_gdet;
  } else {
    AphiData data;
    compute_aphi_data(r, th, &data);
    Br = data.dA_dth * inv_gdet;
    Bth = -data.dA_dr * inv_gdet;
  }

  bl_B_lab_con[0] = 0.0;
  bl_B_lab_con[1] = Br;
  bl_B_lab_con[2] = Bth;
  bl_B_lab_con[3] = Bphi;

  double ks_Bcon[NDIM];
  double B_lab_con[NDIM];
  bl_to_ks(X, bl_B_lab_con, ks_Bcon);
  vec_from_ks(X, ks_Bcon, B_lab_con);

  // get Bcon
  Bcon[0] = B_lab_con[1]*Ucov[1] + B_lab_con[2]*Ucov[2] + B_lab_con[3]*Ucov[3];
  Bcon[1] = (B_lab_con[1] + Ucon[1] * Bcon[0]) / Ucon[0];
  Bcon[2] = (B_lab_con[2] + Ucon[2] * Bcon[0]) / Ucon[0];
  Bcon[3] = (B_lab_con[3] + Ucon[3] * Bcon[0]) / Ucon[0];
  
  // apply scaling and direction
  if (B_scale_ready) {
    for (int mu = 0; mu < NDIM; ++mu) {
      Bcon[mu] *= B_scale * b_direction_sign;
    }
  } else {
    // just apply direction
    for (int mu = 0; mu < NDIM; ++mu) {
      Bcon[mu] *= b_direction_sign;
    }
  }
  flip_index(Bcon, gcov, Bcov);

#if DEBUG  
  if (get_fluid_nu(Kcon, Ucov) == 1. ||
      fabs(fabs(dot_U) - 1.) > 1e-10 || sum_U < 0.1){
  double dot_UB = Ucov[0]*Bcon[0] + Ucov[1]*Bcon[1] + Ucov[2]*Bcon[2] + Ucov[3]*Bcon[3];
  fprintf(stderr, "U.B (cov*con): %g\n", dot_UB);}
#endif
}

int radiating_region(double X[NDIM])
{
  // If you don't want conditionals in get_model_jar, 
  // you can control here where the coefficients are applied
  double r, th;
  bl_coord(X, &r, &th);
  return r > Rh + 0.1 && r > rmin_geo && r < Rout;
}

//// STUBS: Functions for normal models which we don't use ////
// Define these to specify a fluid model: e- density/temperature for
// synchrotron radiation based on an energy distribution
void update_data(double *tA, double *tB) {return;}
void update_data_until(double *tA, double *tB, double tgt) {return;}
// This is only called for trace file output, and doesn't really apply to analytic models
void get_model_primitives(double X[NDIM], double *p) {return;}
void get_model_jk(double X[NDIM], double Kcon[NDIM], double *jnuinv, double *knuinv) {return;}
void get_model_jar(double X[NDIM], double Kcon[NDIM],
    double *jI, double *jQ, double *jU, double *jV,
    double *aI, double *aQ, double *aU, double *aV,
    double *rQ, double *rU, double *rV) {return;}
