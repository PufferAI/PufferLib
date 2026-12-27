#ifndef OSRS_PROJECTILE_H
#define OSRS_PROJECTILE_H

#include <math.h>

/* A projectile in flight as the client moves it (Projectile.java): x, y in 1/128 tile, z in model units (down), the last step's
   per-cycle velocity vx, vy, vz, yaw (orientation, 0 south) and pitch (the model's rotateZ) in 2048ths of a turn. moving: placed by
   a first step. */
typedef struct {
    double x, y, z, vx, vy, vz;
    int yaw, pitch, moving;
} OsrsProjectile;

/* Client Projectile.setDestination at client cycle `cycle` after `elapsed` cycles: the first step places p start_pos units along the
   line from the source (sx, sy, sz) toward the target and launches it at slope; every step aims the rest of the flight at the
   target (tx, ty, tz) so it arrives at cycle_end. z values are model units down (tile height minus the projectile's height). */
static inline void osrs_projectile_step(OsrsProjectile* p, double sx, double sy, double sz, double tx, double ty, double tz, int start_pos,
                                        int slope, int cycle_end, int cycle, int elapsed) {
    if (!p->moving) {
        double dx = tx - sx, dy = ty - sy, d = sqrt(dx * dx + dy * dy);
        p->x = fabs(d) < 0.009999999776482582 ? sx : dx * start_pos / d + sx;
        p->y = fabs(d) < 0.009999999776482582 ? sy : dy * start_pos / d + sy;
        p->z = sz;
    }
    double n = (double)(cycle_end + 1 - cycle);
    p->vx = (tx - p->x) / n, p->vy = (ty - p->y) / n;
    double v = sqrt(p->vx * p->vx + p->vy * p->vy);
    if (!p->moving) p->vz = -v * tan(0.02454369 * slope);
    double az = 2.0 * (tz - p->z - n * p->vz) / (n * n);
    p->moving = 1;
    p->x += elapsed * p->vx;
    p->y += elapsed * p->vy;
    p->z += p->vz * elapsed + elapsed * 0.5 * az * elapsed;
    p->vz += az * elapsed;
    p->yaw = ((int)(atan2(p->vx, p->vy) * 325.949) + 1024) & 2047;
    p->pitch = (int)(atan2(p->vz, v) * 325.949) & 2047;
}

#endif
