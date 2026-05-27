// ============================================================
//  Piqué Loco · Proyecto Final — Programación Paralela
//  PASO 1: Código Secuencial Base (generado con IA como demo)
//  Tarea A: Fractal de Mandelbrot 3840x2160 (4K)
//  Tarea B: Filtro Gaussiano 2D (radio 5)
// ============================================================
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>

// ---------- Parámetros globales ----------
const int WIDTH  = 3840;
const int HEIGHT = 2160;
const int MAX_ITER = 512;

// ---------- Estructura de pixel RGB ----------
struct Pixel { unsigned char r, g, b; };

// ============================================================
//  TAREA A — Generar Mandelbrot secuencial
// ============================================================
void generar_mandelbrot(std::vector<Pixel>& img) {
    const double xmin = -2.5, xmax = 1.0;
    const double ymin = -1.25, ymax = 1.25;

    for (int py = 0; py < HEIGHT; ++py) {
        for (int px = 0; px < WIDTH; ++px) {
            double x0 = xmin + (xmax - xmin) * px / WIDTH;
            double y0 = ymin + (ymax - ymin) * py / HEIGHT;
            double x = 0, y = 0;
            int iter = 0;
            while (x*x + y*y <= 4.0 && iter < MAX_ITER) {
                double xtemp = x*x - y*y + x0;
                y = 2*x*y + y0;
                x = xtemp;
                ++iter;
            }
            // Colorear según iteraciones (gradiente suave)
            double t = (double)iter / MAX_ITER;
            img[py * WIDTH + px] = {
                (unsigned char)(9   * (1-t)*t*t*t * 255),
                (unsigned char)(15  * (1-t)*(1-t)*t*t * 255),
                (unsigned char)(8.5 * (1-t)*(1-t)*(1-t)*t * 255)
            };
        }
    }
}

// ============================================================
//  TAREA B — Filtro Gaussiano 2D secuencial (radio=5)
// ============================================================
void generar_kernel_gaussiano(std::vector<float>& kernel, int radio, float sigma) {
    int tam = 2 * radio + 1;
    kernel.resize(tam * tam);
    float suma = 0;
    for (int ky = -radio; ky <= radio; ++ky)
        for (int kx = -radio; kx <= radio; ++kx) {
            float val = std::exp(-(kx*kx + ky*ky) / (2*sigma*sigma));
            kernel[(ky+radio)*tam + (kx+radio)] = val;
            suma += val;
        }
    for (auto& v : kernel) v /= suma; // normalizar
}

void aplicar_gaussiano(const std::vector<Pixel>& src,
                              std::vector<Pixel>& dst,
                       const std::vector<float>& kernel, int radio) {
    int tam = 2 * radio + 1;
    for (int py = 0; py < HEIGHT; ++py) {
        for (int px = 0; px < WIDTH; ++px) {
            float r=0, g=0, b=0;
            for (int ky = -radio; ky <= radio; ++ky) {
                for (int kx = -radio; kx <= radio; ++kx) {
                    int iy = std::min(std::max(py+ky, 0), HEIGHT-1);
                    int ix = std::min(std::max(px+kx, 0), WIDTH-1);
                    float w = kernel[(ky+radio)*tam + (kx+radio)];
                    r += src[iy*WIDTH+ix].r * w;
                    g += src[iy*WIDTH+ix].g * w;
                    b += src[iy*WIDTH+ix].b * w;
                }
            }
            dst[py*WIDTH+px] = {(unsigned char)r, (unsigned char)g, (unsigned char)b};
        }
    }
}

// ============================================================
//  MAIN
// ============================================================
int main() {
    std::vector<Pixel> imagen(WIDTH * HEIGHT);
    std::vector<Pixel> resultado(WIDTH * HEIGHT);
    std::vector<float> kernel;

    std::cout << "=== VERSION SECUENCIAL ===\n";
    std::cout << "Resolución: " << WIDTH << "x" << HEIGHT << "\n\n";

    // Tarea A
    auto t0 = std::chrono::high_resolution_clock::now();
    generar_mandelbrot(imagen);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_a = std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cout << "Tarea A (Mandelbrot):  " << ms_a << " ms\n";

    // Tarea B
    generar_kernel_gaussiano(kernel, 5, 2.0f);
    auto t2 = std::chrono::high_resolution_clock::now();
    aplicar_gaussiano(imagen, resultado, kernel, 5);
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_b = std::chrono::duration<double,std::milli>(t3-t2).count();
    std::cout << "Tarea B (Gaussiano):   " << ms_b << " ms\n";
    std::cout << "Total:                 " << (ms_a + ms_b) << " ms\n";

    return 0;
}
// Compilar: g++ -O2 -o secuencial 1_secuencial.cpp
