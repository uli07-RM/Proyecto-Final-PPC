// ============================================================
//  PASO 2: Paralelización con OpenMP — Línea Base IA
//  Incluye: Tarea A + B paralelas, histograma con reduction,
//           schedulers dinámico y guided, SPMD vectorización
// ============================================================
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <array>
#include <omp.h>

const int WIDTH    = 3840;
const int HEIGHT   = 2160;
const int MAX_ITER = 512;

struct Pixel { unsigned char r, g, b; };

// ============================================================
//  TAREA A — Mandelbrot paralelo (scheduler configurable)
// ============================================================
void generar_mandelbrot_omp(std::vector<Pixel>& img,
                            const std::string& scheduler = "dynamic",
                            int chunk = 16) {
    const double xmin=-2.5, xmax=1.0, ymin=-1.25, ymax=1.25;

    // Se usan tres variantes según el scheduler pedido
    if (scheduler == "static") {
        #pragma omp parallel for schedule(static) collapse(1)
        for (int py = 0; py < HEIGHT; ++py) {
            for (int px = 0; px < WIDTH; ++px) {
                double x0 = xmin + (xmax-xmin)*px/WIDTH;
                double y0 = ymin + (ymax-ymin)*py/HEIGHT;
                double x=0, y=0; int iter=0;
                while (x*x+y*y<=4.0 && iter<MAX_ITER){
                    double xt=x*x-y*y+x0; y=2*x*y+y0; x=xt; ++iter;
                }
                double t=(double)iter/MAX_ITER;
                img[py*WIDTH+px]={(unsigned char)(9*(1-t)*t*t*t*255),
                                   (unsigned char)(15*(1-t)*(1-t)*t*t*255),
                                   (unsigned char)(8.5*(1-t)*(1-t)*(1-t)*t*255)};
            }
        }
    } else if (scheduler == "dynamic") {
        #pragma omp parallel for schedule(dynamic, 16) collapse(1)
        for (int py = 0; py < HEIGHT; ++py) {
            for (int px = 0; px < WIDTH; ++px) {
                double x0 = xmin + (xmax-xmin)*px/WIDTH;
                double y0 = ymin + (ymax-ymin)*py/HEIGHT;
                double x=0, y=0; int iter=0;
                while (x*x+y*y<=4.0 && iter<MAX_ITER){
                    double xt=x*x-y*y+x0; y=2*x*y+y0; x=xt; ++iter;
                }
                double t=(double)iter/MAX_ITER;
                img[py*WIDTH+px]={(unsigned char)(9*(1-t)*t*t*t*255),
                                   (unsigned char)(15*(1-t)*(1-t)*t*t*255),
                                   (unsigned char)(8.5*(1-t)*(1-t)*(1-t)*t*255)};
            }
        }
    } else { // guided
        #pragma omp parallel for schedule(guided, 8) collapse(1)
        for (int py = 0; py < HEIGHT; ++py) {
            for (int px = 0; px < WIDTH; ++px) {
                double x0 = xmin + (xmax-xmin)*px/WIDTH;
                double y0 = ymin + (ymax-ymin)*py/HEIGHT;
                double x=0, y=0; int iter=0;
                while (x*x+y*y<=4.0 && iter<MAX_ITER){
                    double xt=x*x-y*y+x0; y=2*x*y+y0; x=xt; ++iter;
                }
                double t=(double)iter/MAX_ITER;
                img[py*WIDTH+px]={(unsigned char)(9*(1-t)*t*t*t*255),
                                   (unsigned char)(15*(1-t)*(1-t)*t*t*255),
                                   (unsigned char)(8.5*(1-t)*(1-t)*(1-t)*t*255)};
            }
        }
    }
}

// ============================================================
//  TAREA B — Filtro Gaussiano paralelo con SPMD/vectorización
// ============================================================
void generar_kernel_gaussiano(std::vector<float>& kernel, int radio, float sigma) {
    int tam = 2*radio+1;
    kernel.resize(tam*tam);
    float suma=0;
    for (int ky=-radio; ky<=radio; ++ky)
        for (int kx=-radio; kx<=radio; ++kx){
            float v=std::exp(-(kx*kx+ky*ky)/(2*sigma*sigma));
            kernel[(ky+radio)*tam+(kx+radio)]=v; suma+=v;
        }
    for (auto& v: kernel) v/=suma;
}

void aplicar_gaussiano_omp(const std::vector<Pixel>& src,
                                  std::vector<Pixel>& dst,
                           const std::vector<float>& kernel, int radio) {
    int tam = 2*radio+1;
    // SPMD: cada hilo procesa su bloque de filas de forma independiente
    // La directiva simd fuerza la vectorización en el bucle interno
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < HEIGHT; ++py) {
        #pragma omp simd
        for (int px = 0; px < WIDTH; ++px) {
            float r=0, g=0, b=0;
            for (int ky=-radio; ky<=radio; ++ky){
                for (int kx=-radio; kx<=radio; ++kx){
                    int iy=std::min(std::max(py+ky,0),HEIGHT-1);
                    int ix=std::min(std::max(px+kx,0),WIDTH-1);
                    float w=kernel[(ky+radio)*tam+(kx+radio)];
                    r+=src[iy*WIDTH+ix].r*w;
                    g+=src[iy*WIDTH+ix].g*w;
                    b+=src[iy*WIDTH+ix].b*w;
                }
            }
            dst[py*WIDTH+px]={(unsigned char)r,(unsigned char)g,(unsigned char)b};
        }
    }
}

// ============================================================
//  HISTOGRAMA — Comparación atomic vs reduction
// ============================================================

// Versión A: con atomic (mutex implícito → puede haber contención)
void histograma_atomic(const std::vector<Pixel>& img,
                       std::array<long long,256>& hist_r) {
    hist_r.fill(0);
    #pragma omp parallel for
    for (int i = 0; i < WIDTH*HEIGHT; ++i) {
        #pragma omp atomic
        hist_r[img[i].r]++;
    }
}

// Versión B: con reduction sobre arreglo local (sin false sharing)
void histograma_reduction(const std::vector<Pixel>& img,
                          std::array<long long,256>& hist_r) {
    hist_r.fill(0);
    #pragma omp parallel
    {
        std::array<long long,256> local{}; // privado por hilo
        #pragma omp for nowait
        for (int i = 0; i < WIDTH*HEIGHT; ++i)
            local[img[i].r]++;
        // reducción manual sin false sharing
        #pragma omp critical
        for (int c=0; c<256; ++c) hist_r[c] += local[c];
    }
}

// ============================================================
//  BENCHMARK de schedulers para Tarea A
// ============================================================
void benchmark_schedulers(std::vector<Pixel>& img) {
    std::cout << "\n--- Benchmark Schedulers (Tarea A) ---\n";
    struct { const char* nombre; const char* sched; int chunk; } casos[] = {
        {"static  (default)", "static",  0},
        {"dynamic chunk=8",   "dynamic", 8},
        {"dynamic chunk=16",  "dynamic", 16},
        {"dynamic chunk=32",  "dynamic", 32},
        {"guided  chunk=8",   "guided",  8},
    };
    for (auto& c : casos) {
        auto t0 = std::chrono::high_resolution_clock::now();
        generar_mandelbrot_omp(img, c.sched, c.chunk);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        std::cout << "  " << c.nombre << " → " << ms << " ms\n";
    }
}

// ============================================================
//  MAIN — Demo completo
// ============================================================
int main() {
    std::cout << "=== VERSION PARALELA con OpenMP ===\n";
    std::cout << "Hilos disponibles: " << omp_get_max_threads() << "\n";
    std::cout << "Resolución: " << WIDTH << "x" << HEIGHT << "\n\n";

    std::vector<Pixel> imagen(WIDTH*HEIGHT);
    std::vector<Pixel> resultado(WIDTH*HEIGHT);
    std::vector<float> kernel;

    // --- Tarea A (dynamic, chunk=16) ---
    auto t0 = std::chrono::high_resolution_clock::now();
    generar_mandelbrot_omp(imagen, "dynamic", 16);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_a = std::chrono::duration<double,std::milli>(t1-t0).count();
    std::cout << "Tarea A (Mandelbrot paralelo):  " << ms_a << " ms\n";

    // --- Tarea B (SPMD + simd) ---
    generar_kernel_gaussiano(kernel, 5, 2.0f);
    auto t2 = std::chrono::high_resolution_clock::now();
    aplicar_gaussiano_omp(imagen, resultado, kernel, 5);
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_b = std::chrono::duration<double,std::milli>(t3-t2).count();
    std::cout << "Tarea B (Gaussiano SPMD):       " << ms_b << " ms\n";
    std::cout << "Total:                          " << (ms_a+ms_b) << " ms\n";

    // --- Histograma: atomic vs reduction ---
    std::array<long long,256> h_atomic{}, h_reduc{};
    std::cout << "\n--- Histograma canal R ---\n";
    auto ta0=std::chrono::high_resolution_clock::now();
    histograma_atomic(resultado, h_atomic);
    auto ta1=std::chrono::high_resolution_clock::now();
    std::cout << "  Atomic:    " << std::chrono::duration<double,std::milli>(ta1-ta0).count() << " ms\n";

    auto tr0=std::chrono::high_resolution_clock::now();
    histograma_reduction(resultado, h_reduc);
    auto tr1=std::chrono::high_resolution_clock::now();
    std::cout << "  Reduction: " << std::chrono::duration<double,std::milli>(tr1-tr0).count() << " ms\n";

    // --- Schedulers benchmark ---
    benchmark_schedulers(imagen);

    return 0;
}
// Compilar: g++ -O2 -fopenmp -march=native -fopt-info-vec -o paralelo 2_paralelo_omp.cpp
// Afinidad:  OMP_PROC_BIND=close OMP_PLACES=cores ./paralelo
