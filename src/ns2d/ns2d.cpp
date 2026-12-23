// 2D thin-layer Navier-Stokes solver for NACA 0012 buffet onset, following Singh (2001), pp. 246-247:
// cell-centred finite volume on a C-grid; 5-stage Runge-Kutta (1/4, 1/6, 3/8, 1/2, 1) with dissipation at
// stages 1, 3, 5 blended .56/.44 and viscous fluxes at stage 1; JST scalar dissipation with Martinelli
// scaling; variable-coefficient implicit residual smoothing; FAS multigrid; Baldwin-Lomax.
//
//   mode=steady  every cell advances with its own time step (local time stepping), as in the paper
//   mode=dual    every cell advances with the same physical time step dt (BDF2, "inner" cycles per step)
// Both modes drive the same spatial residual, so they share the same steady states.
//
// Options are key=value; run_onset.py shows the settings used. Output for out=NAME:
//   NAME.log  cycle, time, Cl, Cd, residual, wall p at x=.524/.63/.9, shock x   (one line per cycle or step)
//             In dual mode the residual column is last/first within the step. It is an unweighted norm
//             dominated by the thinnest wall cells, so it is NOT a measure of convergence of the step.
//   NAME.sav  restart file (init=NAME.sav; add cont=1 to continue a dual run in time)
//   NAME.cp   side, x, Cp, Cf, y+, local time step
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <cstring>
using namespace std;
typedef vector<double> V;
static const double G = 1.4, PR = .72, PRT = .9;
map<string, string> opt;
double O(const char* k, double d) {
  auto i = opt.find(k);
  return i == opt.end() ? d : atof(i->second.c_str());
}
string S(const char* k, const char* d) {
  auto i = opt.find(k);
  return i == opt.end() ? d : i->second;
}
double Minf, al, Re, CFL, CFLS, K2, K4, KC, PSI, DTR = 0, CWK, CVIS, CFLC;
int IRS = 1, NLEV = 4, NG = 2, VORT = 1, BLINT = 1, BLF = 0;
double CLvort = 0, TREF;
double xtr;
double winf[4], pinf;
struct Lev {
  int ni, nj, iw, s;
  V vol, six, siy, sjx, sjy, W[4], p, W0[4], R[4], D[4], Dn[4], Qv[4], F[4], Wr[4], E[4], dtv, li, lj, ls, lt,
      bi, bj, mut, nu, xc, yc, yd;
  V ci, di, cj, dj;
  inline int id(int i, int j) const { return (j + 2) * s + i + 2; }
  void alloc(int a, int b, int c) {
    ni = a;
    nj = b;
    iw = c;
    s = ni + 4;
    int n = s * (nj + 4);
    for (V* v : {&vol, &six, &siy, &sjx, &sjy, &p,  &dtv, &li, &lj, &ls, &lt,
                 &bi,  &bj,  &mut, &nu,  &xc,  &yc, &yd,  &ci, &di, &cj, &dj})
      v->assign(n, 0.);
    for (int k = 0; k < 4; k++)
      for (V* v : {&W[k], &W0[k], &R[k], &D[k], &Dn[k], &Qv[k], &F[k], &Wr[k], &E[k]}) v->assign(n, 0.);
  }
};
vector<Lev> L;
static inline double mulam(double a2) {
  return Minf / Re * a2 * sqrt(a2) * (1 + 110.4 / TREF) / (a2 + 110.4 / TREF);
}  // a2=T/Tinf
void setinf() {
  pinf = 1 / G;
  winf[0] = 1;
  winf[1] = Minf * cos(al);
  winf[2] = Minf * sin(al);
  winf[3] = pinf / (G - 1) + .5 * Minf * Minf;
}
void ghostvol(Lev& l) {
  for (int i = 0; i < l.ni; i++) {
    bool wk = i < l.iw || i >= l.ni - l.iw;
    int m = l.ni - 1 - i;
    for (int g = 1; g <= 2; g++) {
      l.vol[l.id(i, -g)] = wk ? l.vol[l.id(m, g - 1)] : l.vol[l.id(i, g - 1)];
      l.vol[l.id(i, l.nj - 1 + g)] = l.vol[l.id(i, l.nj - 1)];
    }
  }
  for (int j = -2; j < l.nj + 2; j++)
    for (int g = 1; g <= 2; g++) {
      l.vol[l.id(-g, j)] = l.vol[l.id(0, j)];
      l.vol[l.id(l.ni - 1 + g, j)] = l.vol[l.id(l.ni - 1, j)];
    }
}
void ffghost(Lev& l, int c, double sx, double sy, double x, double y, double* o) {  // outward normal s
  double n = sqrt(sx * sx + sy * sy);
  sx /= n;
  sy /= n;
  double r = l.W[0][c], u = l.W[1][c] / r, v = l.W[2][c] / r, p = l.p[c], a = sqrt(G * p / r);
  double ui = winf[1], vi = winf[2], ai = 1, ri = 1, pi_ = pinf;
  if (VORT && CLvort != 0) {
    double B = sqrt(1 - Minf * Minf), dx = x - .25, dy = y, rr = sqrt(dx * dx + dy * dy), th = atan2(dy, dx);
    double q = .25 * CLvort * Minf * B / (M_PI * rr * (1 - pow(Minf * sin(th - al), 2))) * 1.0;
    // circulation = .5*CL*U*c ; velocity = Gamma*B/(2 pi r (1-M^2 sin^2))
    ui += q * sin(th);
    vi -= q * cos(th);
    double a2 = 1 + .5 * (G - 1) * (Minf * Minf - ui * ui - vi * vi);
    ai = sqrt(a2);
    ri = pow(a2, 1 / (G - 1));
    pi_ = ri * a2 / G;
  }
  double qn = u * sx + v * sy, qi = ui * sx + vi * sy;
  double Rp = qn + 2 * a / (G - 1), Rm = qi - 2 * ai / (G - 1);
  if (qn / a > 1) Rm = qn - 2 * a / (G - 1);
  if (qi / ai < -1) Rp = qi + 2 * ai / (G - 1);
  double qb = .5 * (Rp + Rm), ab = .25 * (G - 1) * (Rp - Rm), ub, vb, sb;
  if (qb > 0) {
    ub = u + (qb - qn) * sx;
    vb = v + (qb - qn) * sy;
    sb = p / pow(r, G);
  } else {
    ub = ui + (qb - qi) * sx;
    vb = vi + (qb - qi) * sy;
    sb = pi_ / pow(ri, G);
  }
  double rb = pow(ab * ab / (G * sb), 1 / (G - 1)), pb = rb * ab * ab / G;
  o[0] = rb;
  o[1] = rb * ub;
  o[2] = rb * vb;
  o[3] = pb / (G - 1) + .5 * rb * (ub * ub + vb * vb);
  o[4] = pb;
}
void press(Lev& l) {
  double *r = &l.W[0][0], *a = &l.W[1][0], *b = &l.W[2][0], *e = &l.W[3][0], *p = &l.p[0];
  for (int j = 0; j < l.nj; j++) {
    int c = l.id(0, j);
    for (int i = c; i < c + l.ni; i++) p[i] = (G - 1) * (e[i] - .5 * (a[i] * a[i] + b[i] * b[i]) / r[i]);
  }
}
void bc(Lev& l) {
  press(l);
  int ni = l.ni, nj = l.nj;
  double o[5];
  for (int i = 0; i < ni; i++) {
    bool wk = i < l.iw || i >= ni - l.iw;
    int m = ni - 1 - i;
    for (int g = 1; g <= 2; g++) {
      int d = l.id(i, -g), c = wk ? l.id(m, g - 1) : l.id(i, g - 1);
      double q = wk ? 1 : -1;
      l.W[0][d] = l.W[0][c];
      l.W[1][d] = q * l.W[1][c];
      l.W[2][d] = q * l.W[2][c];
      l.W[3][d] = l.W[3][c];
      l.p[d] = l.p[c];
    }
    int c = l.id(i, nj - 1), f = l.id(i, nj);
    ffghost(l, c, l.sjx[f], l.sjy[f], l.xc[c], l.yc[c], o);
    for (int g = 0; g < 2; g++) {
      int d = l.id(i, nj + g);
      for (int k = 0; k < 4; k++) l.W[k][d] = o[k];
      l.p[d] = o[4];
    }
  }
  for (int j = 0; j < nj; j++) {
    int c = l.id(0, j);
    ffghost(l, c, -l.six[c], -l.siy[c], l.xc[c], l.yc[c], o);
    for (int g = 1; g <= 2; g++) {
      int d = l.id(-g, j);
      for (int k = 0; k < 4; k++) l.W[k][d] = o[k];
      l.p[d] = o[4];
    }
    c = l.id(ni - 1, j);
    int f = l.id(ni, j);
    ffghost(l, c, l.six[f], l.siy[f], l.xc[c], l.yc[c], o);
    for (int g = 0; g < 2; g++) {
      int d = l.id(ni + g, j);
      for (int k = 0; k < 4; k++) l.W[k][d] = o[k];
      l.p[d] = o[4];
    }
  }
}
void conv(Lev& l) {  // R = sum of convective fluxes
  int ni = l.ni, nj = l.nj, s = l.s;
  double *r = &l.W[0][0], *a = &l.W[1][0], *b = &l.W[2][0], *e = &l.W[3][0], *p = &l.p[0];
  double *R0 = &l.R[0][0], *R1 = &l.R[1][0], *R2 = &l.R[2][0], *R3 = &l.R[3][0];
  static thread_local V f0, f1, f2, f3;
  int m = ni + 1;
  f0.resize(m);
  f1.resize(m);
  f2.resize(m);
  f3.resize(m);
  for (int j = 0; j < nj; j++) {
    int c0 = l.id(0, j);
    double *sx = &l.six[c0], *sy = &l.siy[c0];
    double *F0 = &f0[0], *F1 = &f1[0], *F2 = &f2[0], *F3 = &f3[0];
#pragma omp simd
    for (int i = 0; i <= ni; i++) {
      int q = c0 + i, w = q - 1;
      double ql = (a[w] * sx[i] + b[w] * sy[i]) / r[w], qr = (a[q] * sx[i] + b[q] * sy[i]) / r[q],
             ps = .5 * (p[w] + p[q]);
      F0[i] = .5 * (ql * r[w] + qr * r[q]);
      F1[i] = .5 * (ql * a[w] + qr * a[q]) + ps * sx[i];
      F2[i] = .5 * (ql * b[w] + qr * b[q]) + ps * sy[i];
      F3[i] = .5 * (ql * (e[w] + p[w]) + qr * (e[q] + p[q]));
    }
#pragma omp simd
    for (int i = 0; i < ni; i++) {
      R0[c0 + i] = F0[i + 1] - F0[i];
      R1[c0 + i] = F1[i + 1] - F1[i];
      R2[c0 + i] = F2[i + 1] - F2[i];
      R3[c0 + i] = F3[i + 1] - F3[i];
    }
  }
  for (int j = 0; j <= nj; j++) {
    int c0 = l.id(0, j);
    double *sx = &l.sjx[c0], *sy = &l.sjy[c0];
    double *F0 = &f0[0], *F1 = &f1[0], *F2 = &f2[0], *F3 = &f3[0];
#pragma omp simd
    for (int i = 0; i < ni; i++) {
      int q = c0 + i, w = q - s;
      double ql = (a[w] * sx[i] + b[w] * sy[i]) / r[w], qr = (a[q] * sx[i] + b[q] * sy[i]) / r[q],
             ps = .5 * (p[w] + p[q]);
      F0[i] = .5 * (ql * r[w] + qr * r[q]);
      F1[i] = .5 * (ql * a[w] + qr * a[q]) + ps * sx[i];
      F2[i] = .5 * (ql * b[w] + qr * b[q]) + ps * sy[i];
      F3[i] = .5 * (ql * (e[w] + p[w]) + qr * (e[q] + p[q]));
    }
    if (j == 0)
      for (int i = l.iw; i < ni - l.iw; i++) {
        F0[i] = F3[i] = 0;
        F1[i] = p[c0 + i] * sx[i];
        F2[i] = p[c0 + i] * sy[i];
      }
    if (j < nj)
#pragma omp simd
      for (int i = 0; i < ni; i++) {
        R0[c0 + i] -= F0[i];
        R1[c0 + i] -= F1[i];
        R2[c0 + i] -= F2[i];
        R3[c0 + i] -= F3[i];
      }
    if (j > 0)
#pragma omp simd
      for (int i = 0; i < ni; i++) {
        int q = c0 + i - s;
        R0[q] += F0[i];
        R1[q] += F1[i];
        R2[q] += F2[i];
        R3[q] += F3[i];
      }
  }
  if (DTR > 0) {
    double t = 1.5 / DTR;
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < nj; j++) {
        int c = l.id(0, j);
        for (int q = c; q < c + ni; q++) l.R[k][q] += t * l.vol[q] * l.W[k][q] + l.E[k][q];
      }
  }
}
void spectral(Lev& l, double cfl) {
  int ni = l.ni, nj = l.nj, s = l.s;
  for (int j = 0; j < nj; j++) {
    int c = l.id(0, j);
    for (int q = c; q < c + ni; q++) {
      double r = l.W[0][q], u = l.W[1][q] / r, v = l.W[2][q] / r, a2 = G * l.p[q] / r, a = sqrt(a2);
      double x = .5 * (l.six[q] + l.six[q + 1]), y = .5 * (l.siy[q] + l.siy[q + 1]);
      l.li[q] = fabs(u * x + v * y) + a * sqrt(x * x + y * y);
      x = .5 * (l.sjx[q] + l.sjx[q + s]);
      y = .5 * (l.sjy[q] + l.sjy[q + s]);
      double s2 = x * x + y * y;
      l.lj[q] = fabs(u * x + v * y) + a * sqrt(s2);
      double lv = G * (mulam(a2) / PR + l.mut[q] / PRT) / r * s2 / l.vol[q];
      double t = cfl / (l.li[q] + l.lj[q] + CVIS * lv);
      if (DTR > 0) t = min(t, .7 * DTR / l.vol[q]);
      l.dtv[q] = t;
      double ce = t * (l.li[q] + l.lj[q]);
      if (IRS) {
        double ri = l.lj[q] / l.li[q];
        double bi = ce / CFLS / (1 + PSI * ri), bj = ce / CFLS / (1 + PSI / ri);
        l.bi[q] = max(0., .25 * (bi * bi - 1));
        l.bj[q] = max(0., .25 * (bj * bj - 1));
      }
    }
    for (int g = 1; g <= 2; g++) {
      l.li[c - g] = l.li[c];
      l.lj[c - g] = l.lj[c];
      l.li[c + ni - 1 + g] = l.li[c + ni - 1];
      l.lj[c + ni - 1 + g] = l.lj[c + ni - 1];
    }
  }
  for (int i = 0; i < ni; i++) {
    bool wk = i < l.iw || i >= ni - l.iw;
    int a = l.id(i, -1), b = wk ? l.id(ni - 1 - i, 0) : l.id(i, 0);
    l.li[a] = l.li[b];
    l.lj[a] = l.lj[b];
    a = l.id(i, nj);
    b = l.id(i, nj - 1);
    l.li[a] = l.li[b];
    l.lj[a] = l.lj[b];
  }
  {
    int n = s * (nj + 4);
    const double *A = &l.li[0], *B = &l.lj[0];
    double *a = &l.ls[0], *b = &l.lt[0];
    for (int q = 0; q < n; q++)
      if (A[q] > 0 && B[q] > 0) {
        double c = cbrt(B[q] / A[q]);
        a[q] = A[q] * (1 + c * c);
        b[q] = B[q] * (1 + 1 / (c * c));
      }
  }
  if (IRS) {
    for (int j = 0; j < nj; j++) {
      int c = l.id(0, j);
      double pr = 0;
      for (int i = 0; i < ni; i++) {
        int q = c + i;
        double b = l.bi[q], lo = i ? b : 0, up = i < ni - 1 ? b : 0;
        double d = 1 / (1 + lo + up - lo * pr);
        l.di[q] = d;
        pr = l.ci[q] = up * d;
      }
    }
    for (int j = 0; j < nj; j++) {
      int c = l.id(0, j);
      for (int i = 0; i < ni; i++) {
        int q = c + i;
        double b = l.bj[q], lo = j ? b : 0, up = j < nj - 1 ? b : 0;
        double d = 1 / (1 + lo + up - lo * (j ? l.cj[q - s] : 0));
        l.dj[q] = d;
        l.cj[q] = up * d;
      }
    }
  }
}
void smooth(Lev& l) {
  int ni = l.ni, nj = l.nj, s = l.s;
  for (int k = 0; k < 4; k++) {
    double* r = &l.R[k][0];
    for (int j = 0; j < nj; j++) {
      int c = l.id(0, j);
      r[c] *= l.di[c];
      for (int q = c + 1; q < c + ni; q++) r[q] = (r[q] + l.bi[q] * r[q - 1]) * l.di[q];
      for (int q = c + ni - 2; q >= c; q--) r[q] += l.ci[q] * r[q + 1];
    }
    for (int j = 0; j < nj; j++) {
      int c = l.id(0, j);
      if (!j)
        for (int q = c; q < c + ni; q++) r[q] *= l.dj[q];
      else
#pragma omp simd
        for (int q = c; q < c + ni; q++) r[q] = (r[q] + l.bj[q] * r[q - s]) * l.dj[q];
    }
    for (int j = nj - 2; j >= 0; j--) {
      int c = l.id(0, j);
#pragma omp simd
      for (int q = c; q < c + ni; q++) r[q] += l.cj[q] * r[q + s];
    }
  }
}
void dissip(Lev& l, bool fine, V* Dst) {
  int ni = l.ni, nj = l.nj, s = l.s;
  for (int k = 0; k < 4; k++) fill(Dst[k].begin(), Dst[k].end(), 0.);
  double* p = &l.p[0];
  static thread_local V eh;
  eh.resize(l.W[3].size());
  for (size_t q = 0; q < eh.size(); q++) eh[q] = l.W[3][q] + p[q];
  const double* w[4] = {&l.W[0][0], &l.W[1][0], &l.W[2][0], &eh[0]};
  static thread_local V nu, e2, e4;
  nu.assign(s * (nj + 4), 0.);
  e2.resize(ni + 2);
  e4.resize(ni + 2);
  for (int dir = 0; dir < 2; dir++) {
    int st = dir ? s : 1;
    if (fine) {
      fill(nu.begin(), nu.end(), 0.);
      for (int j = 0; j < nj; j++) {
        int c = l.id(0, j);
#pragma omp simd
        for (int q = c; q < c + ni; q++)
          nu[q] = fabs(p[q + st] - 2 * p[q] + p[q - st]) / (p[q + st] + 2 * p[q] + p[q - st]);
      }
      if (dir)
        for (int i = 0; i < ni; i++) {
          bool wk = i < l.iw || i >= ni - l.iw;
          nu[l.id(i, -1)] = wk ? nu[l.id(ni - 1 - i, 0)] : nu[l.id(i, 0)];
          nu[l.id(i, -2)] = wk ? nu[l.id(ni - 1 - i, 1)] : nu[l.id(i, 1)];
        }
    }
    int j1 = dir ? nj : nj - 1, i1 = dir ? ni - 1 : ni;
    for (int j = 0; j <= j1; j++) {
      int c = l.id(0, j);
      const double* A = dir ? &l.lt[0] : &l.ls[0];
#pragma omp simd
      for (int i = 0; i <= i1; i++) {
        int q = c + i, m = q - st;
        double lf = .5 * (A[q] + A[m]);
        if (fine) {
          double n = max(max(nu[m - st], nu[m]), max(nu[q], nu[q + st]));
          double z = K2 * n;
          e2[i] = lf * z;
          e4[i] = lf * max(0., K4 - z);
        } else {
          e2[i] = lf * KC;
          e4[i] = 0;
        }
      }
      if (dir && j == 0)
        for (int i = l.iw; i < ni - l.iw; i++) e2[i] = e4[i] = 0;
      for (int k = 0; k < 4; k++) {
        const double* u = w[k];
        double* d = &Dst[k][0];
#pragma omp simd
        for (int i = 0; i <= i1; i++) {
          int q = c + i, m = q - st;
          l.nu[i] = e2[i] * (u[q] - u[m]) - e4[i] * (u[q + st] - 3 * u[q] + 3 * u[m] - u[m - st]);
        }
        if (dir) {
          if (j < nj)
            for (int i = 0; i < ni; i++) d[c + i] -= l.nu[i];
          if (j > 0)
            for (int i = 0; i < ni; i++) d[c + i - s] += l.nu[i];
        } else
          for (int i = 0; i < ni; i++) d[c + i] += l.nu[i + 1] - l.nu[i];
      }
    }
  }
}
void visc(Lev& l) {
  int ni = l.ni, nj = l.nj, s = l.s;
  for (int k = 0; k < 4; k++) fill(l.Qv[k].begin(), l.Qv[k].end(), 0.);
  for (int i = 0; i < ni; i++) {
    bool wk = i < l.iw || i >= ni - l.iw;
    l.mut[l.id(i, -1)] = wk ? l.mut[l.id(ni - 1 - i, 0)] : -l.mut[l.id(i, 0)];
    l.mut[l.id(i, nj)] = l.mut[l.id(i, nj - 1)];
  }
  for (int j = 0; j < nj; j++) {
    int c = l.id(0, j);
    for (int i = 0; i < ni; i++) {
      int q = c + i, m = q - s;
      double r = l.W[0][q], rm = l.W[0][m], u = l.W[1][q] / r, um = l.W[1][m] / rm, v = l.W[2][q] / r,
             vm = l.W[2][m] / rm, t = G * l.p[q] / r, tm = G * l.p[m] / rm;
      double x = l.sjx[q], y = l.sjy[q], iv = 2 / (l.vol[q] + l.vol[m]);
      double ml = mulam(.5 * (t + tm)), mt = .5 * (l.mut[q] + l.mut[m]), mu = ml + mt;
      double du = (u - um) * iv, dv = (v - vm) * iv, dt = (t - tm) * iv;
      double ux = du * x, uy = du * y, vx = dv * x, vy = dv * y;
      double txx = mu * (4 * ux - 2 * vy) / 3, tyy = mu * (4 * vy - 2 * ux) / 3, txy = mu * (uy + vx);
      double f1 = txx * x + txy * y, f2 = txy * x + tyy * y,
             f3 = .5 * (u + um) * f1 + .5 * (v + vm) * f2 +
                  (ml / PR + mt / PRT) / (G - 1) * dt * (x * x + y * y);
      l.Qv[1][q] += f1;
      l.Qv[2][q] += f2;
      l.Qv[3][q] += f3;
      if (j) {
        l.Qv[1][m] -= f1;
        l.Qv[2][m] -= f2;
        l.Qv[3][m] -= f3;
      }
    }
  }
}
void baldwin(Lev& l) {
  int ni = l.ni, nj = l.nj, s = l.s;
  static V om, q, F, dd;
  dd.resize(nj);
  om.resize(nj);
  q.resize(nj);
  F.resize(nj);
  for (int i = 0; i < ni; i++) {
    bool wk = i < l.iw || i >= ni - l.iw;
    double um = 0, un = 1e9;
    int je = nj;
    for (int j = 0; j < nj; j++) {
      int c = l.id(i, j);
      if (l.yd[c] > .5) {
        je = j;
        break;
      }
      auto U = [&](int k) { return l.W[1][k] / l.W[0][k]; };
      auto Vv = [&](int k) { return l.W[2][k] / l.W[0][k]; };
      double w = .5 *
                 ((Vv(c) + Vv(c + 1)) * l.six[c + 1] - (Vv(c) + Vv(c - 1)) * l.six[c] +
                  (Vv(c) + Vv(c + s)) * l.sjx[c + s] - (Vv(c) + Vv(c - s)) * l.sjx[c] -
                  ((U(c) + U(c + 1)) * l.siy[c + 1] - (U(c) + U(c - 1)) * l.siy[c] +
                   (U(c) + U(c + s)) * l.sjy[c + s] - (U(c) + U(c - s)) * l.sjy[c])) /
                 l.vol[c];
      om[j] = fabs(w);
      q[j] = hypot(U(c), Vv(c));
      um = max(um, q[j]);
      un = min(un, q[j]);
    }
    if (!wk) un = 0;
    int c0 = l.id(i, 0);
    double rw = l.W[0][c0], aw = G * l.p[c0] / rw, mw = mulam(aw), tw = wk ? 0 : mw * q[0] / l.yd[c0],
           yp = wk ? 0 : sqrt(rw * tw) / mw;
    double fm = -1;
    int jm = 0;
    for (int j = 0; j < je; j++) {
      double y = l.yd[l.id(i, j)], D = wk ? 1 : 1 - exp(-min(y * yp / 26, 40.));
      dd[j] = D;
      F[j] = y * om[j] * D;
    }
    if (BLF) {
      for (int j = 1; j < je - 1; j++)
        if (F[j] >= F[j - 1] && F[j] > F[j + 1] && l.yd[l.id(i, j)] * yp > 30 &&
            (j + 2 >= je || F[j] > F[j + 2] * 1.0)) {
          fm = F[j];
          jm = j;
          break;
        }
    }
    if (fm < 0)
      for (int j = 0; j < je; j++)
        if (F[j] > fm) {
          fm = F[j];
          jm = j;
        }
    double ym = l.yd[l.id(i, jm)];
    if (BLINT && jm > 0 && jm < je - 1) {
      double x0 = log(l.yd[l.id(i, jm - 1)]), x1 = log(ym), x2 = log(l.yd[l.id(i, jm + 1)]), f0 = F[jm - 1],
             f1 = F[jm], f2 = F[jm + 1];
      double d = (x0 - x1) * (x0 - x2) * (x1 - x2);
      double A = (x2 * (f1 - f0) + x1 * (f0 - f2) + x0 * (f2 - f1)) / d,
             B = (x2 * x2 * (f0 - f1) + x1 * x1 * (f2 - f0) + x0 * x0 * (f1 - f2)) / d;
      if (A < 0) {
        double xm = -B / (2 * A);
        if (xm > x0 && xm < x2) {
          fm = f1 + (xm - x1) * ((A * (xm + x1)) + B);
          ym = exp(xm);
        }
      }
    }
    double ud = um - un, fw = min(ym * fm, CWK * ym * ud * ud / max(fm, 1e-12));
    bool out = false;
    double x = l.xc[c0];
    for (int j = 0; j < nj; j++) {
      int c = l.id(i, j);
      if (j >= je) {
        l.mut[c] = 0;
        continue;
      }
      double y = l.yd[c], D = dd[j], r = l.W[0][c];
      double z1 = .4 * y * D, z2 = .3 * y / ym, z3 = z2 * z2;
      double mi = r * z1 * z1 * om[j], mo = .0168 * 1.6 * r * fw / (1 + 5.5 * z3 * z3 * z3);
      if (!out && mi > mo) out = true;
      double m = out ? mo : mi;
      if (!wk && x < xtr) m = 0;
      l.mut[c] = m;
    }
  }
}
void residual(Lev& l, bool fine) {
  bc(l);
  conv(l);
  int sv = IRS;
  IRS = 0;
  spectral(l, 1);
  IRS = sv;
  dissip(l, fine, l.Dn);
  visc(l);
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < l.nj; j++) {
      int c = l.id(0, j);
      for (int q = c; q < c + l.ni; q++) l.R[k][q] += l.Qv[k][q] - l.Dn[k][q];
    }
}
double resnorm = 0;
void rk(Lev& l, bool fine) {
  static const double a[5] = {1. / 4, 1. / 6, 3. / 8, 1. / 2, 1};
  bc(l);
  if (fine) baldwin(l);
  spectral(l, fine ? CFL : CFLC);
  visc(l);
  for (int k = 0; k < 4; k++) l.W0[k] = l.W[k];
  for (int m = 0; m < 5; m++) {
    if (m) bc(l);
    conv(l);
    if (m == 0) dissip(l, fine, l.D);
    else if (m == 2 || m == 4) {
      dissip(l, fine, l.Dn);
      double b = m == 2 ? .56 : .44;
      for (int k = 0; k < 4; k++)
        for (size_t q = 0; q < l.D[k].size(); q++) l.D[k][q] = b * l.Dn[k][q] + (1 - b) * l.D[k][q];
    }
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < l.nj; j++) {
        int c = l.id(0, j);
#pragma omp simd
        for (int q = c; q < c + l.ni; q++) l.R[k][q] = (l.R[k][q] + l.Qv[k][q] - l.D[k][q] + l.F[k][q]);
        if (fine && m == 0 && k == 0) {
          if (j == 0) resnorm = 0;
          for (int q = c; q < c + l.ni; q++) resnorm += pow(l.R[k][q] / l.vol[q], 2);
          if (j == l.nj - 1) resnorm = sqrt(resnorm / (l.ni * l.nj));
        }
        for (int q = c; q < c + l.ni; q++) l.R[k][q] *= l.dtv[q];
      }
    if (IRS) smooth(l);
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < l.nj; j++) {
        int c = l.id(0, j);
#pragma omp simd
        for (int q = c; q < c + l.ni; q++) l.W[k][q] = l.W0[k][q] - a[m] * l.R[k][q];
      }
  }
}
void prolong(Lev& f, Lev& c) {  // bilinear in index space, ghost corrections copied / mirrored across the cut
  int ni = c.ni, nj = c.nj;
  for (int k = 0; k < 4; k++) {
    V& d = c.R[k];
    for (int j = 0; j < nj; j++)
      for (int i = 0; i < ni; i++) {
        int q = c.id(i, j);
        d[q] = c.W[k][q] - c.Wr[k][q];
      }
    for (int i = 0; i < ni; i++) {
      bool wk = i < c.iw || i >= ni - c.iw;
      d[c.id(i, -1)] = wk ? d[c.id(ni - 1 - i, 0)] : ((k == 1 || k == 2) ? -1 : 1) * d[c.id(i, 0)];
      d[c.id(i, nj)] = 0;
    }
    for (int j = -1; j <= nj; j++) {
      d[c.id(-1, j)] = 0;
      d[c.id(ni, j)] = 0;
    }
    for (int j = 0; j < f.nj; j++) {
      int J = j / 2, dj = j % 2 ? 1 : -1;
      for (int i = 0; i < f.ni; i++) {
        int I = i / 2, di = i % 2 ? 1 : -1;
        int q = c.id(I, J);
        f.W[k][f.id(i, j)] += (9 * d[q] + 3 * d[q + di] + 3 * d[q + dj * c.s] + d[q + di + dj * c.s]) / 16;
      }
    }
  }
}
void cycle(int n) {
  Lev& l = L[n];
  rk(l, n == 0);
  if (n + 1 < NLEV) {
    Lev& c = L[n + 1];
    int rep = n + 1 < NLEV - 1 ? NG : 1;
    residual(l, n == 0);
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < c.nj; j++)
        for (int i = 0; i < c.ni; i++) {
          int q = c.id(i, j), a = l.id(2 * i, 2 * j), b = a + 1, d = a + l.s, e = d + 1;
          c.W[k][q] =
              (l.W[k][a] * l.vol[a] + l.W[k][b] * l.vol[b] + l.W[k][d] * l.vol[d] + l.W[k][e] * l.vol[e]) /
              c.vol[q];
          c.Wr[k][q] = c.W[k][q];
          c.E[k][q] =
              l.R[k][a] + l.R[k][b] + l.R[k][d] + l.R[k][e] + l.F[k][a] + l.F[k][b] + l.F[k][d] + l.F[k][e];
          if (!k)
            c.mut[q] =
                (l.mut[a] * l.vol[a] + l.mut[b] * l.vol[b] + l.mut[d] * l.vol[d] + l.mut[e] * l.vol[e]) /
                c.vol[q];
        }
    V tmp[4];
    for (int k = 0; k < 4; k++) {
      tmp[k] = c.E[k];
      fill(c.E[k].begin(), c.E[k].end(), 0.);
    }
    residual(c, false);
    for (int k = 0; k < 4; k++)
      for (size_t q = 0; q < tmp[k].size(); q++) c.F[k][q] = tmp[k][q] - c.R[k][q];
    for (int r = 0; r < rep; r++) cycle(n + 1);
    prolong(l, c);
  }
}
double CL, CD;
void forces(Lev& l) {
  double fx = 0, fy = 0;
  for (int i = l.iw; i < l.ni - l.iw; i++) {
    int c = l.id(i, 0);
    double p = l.p[c] - pinf;
    fx += -p * l.sjx[c] * 1;
    fy += -p * l.sjy[c];
    double r = l.W[0][c], u = l.W[1][c] / r, v = l.W[2][c] / r, m = mulam(G * l.p[c] / r),
           iv = 2 / (l.vol[c]);
    double x = l.sjx[c], y = l.sjy[c];
    double du = u * iv, dv = v * iv;
    fx += m * ((4 * du * x - 2 * dv * y) / 3 * x + (du * y + dv * x) * y);
    fy += m * ((du * y + dv * x) * x + (4 * dv * y - 2 * du * x) / 3 * y);
  }
  // sj points from the wall into the fluid, so pressure pushes the body along -sj
  double q = .5 * Minf * Minf;
  CL = (fy * cos(al) - fx * sin(al)) / q;
  CD = (fx * cos(al) + fy * sin(al)) / q;
}
double wallp(Lev& l, double x) {
  double best = 9, r = 0;
  for (int i = l.ni / 2; i < l.ni - l.iw; i++) {
    int c = l.id(i, 0);
    if (fabs(l.xc[c] - x) < best) {
      best = fabs(l.xc[c] - x);
      r = l.p[c] / pinf;
    }
  }
  return r;
}
double shockx(Lev& l) {
  double g = 0, x = 0;
  for (int i = l.ni / 2 + 10; i < l.ni - l.iw - 8; i++) {
    int c = l.id(i, 0);
    double d = (l.p[c + 1] - l.p[c - 1]) / (l.xc[c + 1] - l.xc[c - 1]);
    if (d > g) {
      g = d;
      x = l.xc[c];
    }
  }
  return x;
}
int main(int ac, char** av) {
  for (int i = 1; i < ac; i++) {
    string a = av[i];
    size_t e = a.find('=');
    opt[a.substr(0, e)] = a.substr(e + 1);
  }
  Minf = O("M", .725);
  al = O("alpha", 3.5) * M_PI / 180;
  Re = O("Re", 1e7);
  CFL = O("cfl", 7.5);
  CFLC = O("cflc", O("cfl", 7.5));
  CFLS = O("cfls", 3.75);
  K2 = O("k2", .5);
  K4 = O("k4", 1. / 64);
  KC = O("kc", 1. / 16);
  PSI = O("psi", .125);
  IRS = O("irs", 1);
  NLEV = O("lev", 4);
  NG = O("w", 2);
  VORT = O("vort", 1);
  CWK = O("cwk", .25);
  CVIS = O("cvis", 4);
  BLINT = O("blint", 1);
  BLF = O("blf", 0);
  TREF = O("tref", 300);
  xtr = O("xtr", 0.);
  string grid = S("grid", "g_te"), mode = S("mode", "steady"), out = S("out", "run"), init = S("init", "");
  int ncyc = O("n", 500), every = O("every", 1);
  setinf();
  int ni, nj, iw;
  FILE* f = fopen((grid + ".dim").c_str(), "r");
  if (fscanf(f, "%d %d %d", &ni, &nj, &iw) != 3) return 1;
  fclose(f);
  V X((ni + 1) * (nj + 1)), Y(X.size());
  f = fopen((grid + ".x").c_str(), "rb");
  if (fread(&X[0], 8, X.size(), f) != X.size()) return 1;
  fclose(f);
  f = fopen((grid + ".y").c_str(), "rb");
  if (fread(&Y[0], 8, Y.size(), f) != Y.size()) return 1;
  fclose(f);
  L.resize(NLEV);
  for (int n = 0; n < NLEV; n++) {
    Lev& l = L[n];
    int h = 1 << n;
    l.alloc(ni / h, nj / h, iw / h);
    auto x = [&](int i, int j) { return X[(j * h) * (ni + 1) + i * h]; };
    auto y = [&](int i, int j) { return Y[(j * h) * (ni + 1) + i * h]; };
    for (int j = 0; j <= l.nj; j++)
      for (int i = 0; i <= l.ni; i++) {
        int q = l.id(i, j);
        if (j < l.nj) {
          l.six[q] = y(i, j + 1) - y(i, j);
          l.siy[q] = -(x(i, j + 1) - x(i, j));
        }
        if (i < l.ni) {
          l.sjx[q] = -(y(i + 1, j) - y(i, j));
          l.sjy[q] = x(i + 1, j) - x(i, j);
        }
        if (i < l.ni && j < l.nj) {
          if (n == 0) {
            double a = x(i + 1, j + 1) - x(i, j), b = y(i + 1, j + 1) - y(i, j),
                   c = x(i, j + 1) - x(i + 1, j), d = y(i, j + 1) - y(i + 1, j);
            l.vol[q] = .5 * (a * d - b * c);
          } else {
            Lev& g = L[n - 1];
            int a = g.id(2 * i, 2 * j);
            l.vol[q] = g.vol[a] + g.vol[a + 1] + g.vol[a + g.s] + g.vol[a + g.s + 1];
          }
          if (l.vol[q] <= 0) {
            fprintf(stderr, "neg vol lev %d %d %d\n", n, i, j);
            return 1;
          }
          l.xc[q] = .25 * (x(i, j) + x(i + 1, j) + x(i, j + 1) + x(i + 1, j + 1));
          l.yc[q] = .25 * (y(i, j) + y(i + 1, j) + y(i, j + 1) + y(i + 1, j + 1));
        }
      }
    for (int i = 0; i < l.ni; i++) {
      double xm = .5 * (x(i, 0) + x(i + 1, 0)), ym = .5 * (y(i, 0) + y(i + 1, 0));
      int b = l.id(i, 0);
      double nx = l.sjx[b], ny = l.sjy[b], nn = hypot(nx, ny);
      for (int j = 0; j < l.nj; j++) {
        int q = l.id(i, j);
        double d = hypot(l.xc[q] - xm, l.yc[q] - ym);
        double dn = ((l.xc[q] - xm) * nx + (l.yc[q] - ym) * ny) / nn;
        l.yd[q] = j < 20 ? dn : d;
      }
    }
    ghostvol(l);
    for (int k = 0; k < 4; k++) fill(l.W[k].begin(), l.W[k].end(), winf[k]);
  }
  Lev& l = L[0];
  size_t N = l.W[0].size();
  V Wm[4];
  for (int k = 0; k < 4; k++) Wm[k] = l.W[k];
  bool have2 = false;
  double time = 0, ocl = 0;
  if (!init.empty()) {
    f = fopen(init.c_str(), "rb");
    if (!f) {
      fprintf(stderr, "no init\n");
      return 1;
    }
    double h[4];
    if (fread(h, 8, 4, f) != 4) return 1;
    ocl = h[1];
    have2 = h[2] > 0;
    for (int k = 0; k < 4; k++)
      if (fread(&l.W[k][0], 8, N, f) != N) return 1;
    for (int k = 0; k < 4; k++)
      if (fread(&Wm[k][0], 8, N, f) != N) return 1;
    fclose(f);
    if (have2 && mode == "dual" && O("cont", 0)) time = h[0];
    else have2 = false;
  }
  CLvort = ocl;
  f = fopen((out + ".log").c_str(), "w");
  double kick = O("kick", 0);
  if (kick != 0)
    for (int j = 0; j < l.nj; j++)
      for (int i = 0; i < l.ni; i++) {
        int q = l.id(i, j);
        double b = kick * exp(-(pow(l.xc[q] - .6, 2) + pow(l.yc[q] - .1, 2)) / .02);
        for (int k = 0; k < 4; k++) l.W[k][q] *= 1 + b;
      }
  auto log = [&](double t, int it, double r) {
    forces(l);
    fprintf(f, "%d %.6f %.8f %.8f %.4e %.6f %.6f %.6f %.5f\n", it, t, CL, CD, r, wallp(l, .524),
            wallp(l, .63), wallp(l, .9), shockx(l));
    if (!(CL == CL) || fabs(CL) > 10) {
      fprintf(stderr, "%s diverged at %d\n", out.c_str(), it);
      fclose(f);
      exit(3);
    }
  };
  if (mode == "steady") {
    int LV = NLEV, warm = O("warm", 0);
    double cc = CFL;
    for (int it = 1; it <= ncyc; it++) {
      NLEV = it <= warm ? 1 : LV;
      CFL = it <= warm ? min(cc, 5.) : cc;
      cycle(0);
      bc(l);
      forces(l);
      CLvort = CL;
      if (it % every == 0) log(it, it, resnorm);
      if (it % 200 == 0) fflush(f);
    }
  } else {
    double dt = O("dt", .3);
    int inner = O("inner", 30);
    double tol = O("tol", 1e-3);
    V Wn[4];
    long tot = 0;
    for (int it = 1; it <= ncyc; it++) { /* first step is BDF1 */
      DTR = have2 ? dt : 1.5 * dt;
      for (int k = 0; k < 4; k++) {
        Wn[k] = l.W[k];
        for (size_t q = 0; q < N; q++)
          l.E[k][q] = l.vol[q] * (have2 ? (-2 * Wn[k][q] + .5 * Wm[k][q]) / dt : -Wn[k][q] / dt);
      }

      double r0 = 0;
      int m = 0;
      double cl0 = 0;
      for (m = 0; m < inner; m++) {
        cycle(0);
        if (m == 0) r0 = resnorm;
        forces(l);
        CLvort = CL;
        double dc = fabs(CL - cl0);
        cl0 = CL;
        if (m >= 4 && resnorm < tol * r0 && dc < 1e-7) break;
      }
      tot += m;
      bc(l);
      for (int k = 0; k < 4; k++) Wm[k] = Wn[k];
      have2 = true;
      time += dt;
      log(time, it, resnorm / r0);
      if (it % 20 == 0) fflush(f);
    }
    fprintf(stderr, "%s avg inner %.1f\n", out.c_str(), (double)tot / ncyc);
    DTR = 0;
  }
  fclose(f);
  f = fopen((out + ".sav").c_str(), "wb");
  double h[4] = {time, CL, have2 ? 1. : 0., al};
  fwrite(h, 8, 4, f);
  for (int k = 0; k < 4; k++) fwrite(&l.W[k][0], 8, N, f);
  for (int k = 0; k < 4; k++) fwrite(&Wm[k][0], 8, N, f);
  fclose(f);
  f = fopen((out + ".cp").c_str(), "w");
  for (int i = l.iw; i < l.ni - l.iw; i++) {
    int c = l.id(i, 0);
    double r = l.W[0][c], ut = (l.W[1][c] * l.sjy[c] - l.W[2][c] * l.sjx[c]) / r / hypot(l.sjx[c], l.sjy[c]);
    double cf = mulam(G * l.p[c] / r) * ut / l.yd[c] / (.5 * Minf * Minf);
    double yp = l.yd[c] * sqrt(fabs(cf) * .5 * Minf * Minf * r) / mulam(G * l.p[c] / r);
    fprintf(f, "%d %.6f %.6f %.6e %.3f %.5e\n", i < l.ni / 2 ? -1 : 1, l.xc[c],
            (l.p[c] - pinf) / (.5 * Minf * Minf), cf, yp, l.dtv[c] * l.vol[c]);
  }
  fclose(f);
  printf("%s M=%.3f a=%.2f CL=%.5f CD=%.5f res=%.2e shock=%.3f\n", out.c_str(), Minf, al * 180 / M_PI, CL, CD,
         resnorm, shockx(l));
}
