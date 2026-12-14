#include <algorithm>
#include <cmath>
using namespace std;
struct V {
    float x, y, z;
};
extern "C" void draw(V *v, int *f, int n, float *depth, unsigned char *img, int w, int h, int rgb) {
    for (int i = 0; i < n; i++, f += 3) {
        V a = v[f[0]], b = v[f[1]], c = v[f[2]];
        float x = b.x - a.x, y = b.y - a.y, z = b.z - a.z, u = c.x - a.x, t = c.y - a.y, s = c.z - a.z;
        float det = x * t - y * u;
        if (abs(det) < 1e-6)
            continue;
        float nx = (y * s - z * t) / det, ny = (z * u - x * s) / det;
        float l = .38f + .68f * max(0.f, (.84f + .34f * nx + .42f * ny) / sqrtf(1 + nx * nx + ny * ny));
        int x0 = max(0, (int)ceilf(min({a.x, b.x, c.x}))), x1 = min(w - 1, (int)floorf(max({a.x, b.x, c.x})));
        int y0 = max(0, (int)ceilf(min({a.y, b.y, c.y}))), y1 = min(h - 1, (int)floorf(max({a.y, b.y, c.y})));
        for (int j = y0; j <= y1; j++)
            for (int k = x0; k <= x1; k++) {
                float p = ((k - a.x) * t - (j - a.y) * u) / det, q = ((j - a.y) * x - (k - a.x) * y) / det;
                if (p < 0 || q < 0 || p + q > 1)
                    continue;
                int m = j * w + k;
                float d = a.z + p * z + q * s;
                if (d >= depth[m])
                    continue;
                depth[m] = d;
                for (int r = 0; r < 3; r++)
                    img[3 * m + r] = min(255.f, l * ((rgb >> (8 * r)) & 255));
            }
    }
}
