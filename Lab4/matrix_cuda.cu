#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <random>
#include <cuda_runtime.h>

using namespace std;
using namespace std::chrono;

__global__ void matrixMulKernel(double* A, double* B, double* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < N && col < N) {
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

void generateMatrix(int N, string filename) {
    ofstream file(filename);
    file << N << "\n";
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dis(1.0, 10.0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << dis(gen) << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
    file.close();
}

vector<double> readMatrixFlat(string filename, int& N) {
    ifstream file(filename);
    file >> N;
    vector<double> matrix(N * N);
    for (int i = 0; i < N * N; ++i) {
        file >> matrix[i];
    }
    file.close();
    return matrix;
}

void saveMatrixFlat(vector<double>& matrix, int N, string filename) {
    ofstream file(filename);
    file << N << "\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << matrix[i * N + j] << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
    file.close();
}

int main(int argc, char** argv) {
    int N = 800;
    int blockSize = 16;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) blockSize = atoi(argv[2]);

    generateMatrix(N, "matrix_A.txt");
    generateMatrix(N, "matrix_B.txt");

    int read_N;
    auto h_A = readMatrixFlat("matrix_A.txt", read_N);
    auto h_B = readMatrixFlat("matrix_B.txt", read_N);
    vector<double> h_C(N * N, 0.0);

    size_t bytes = N * N * sizeof(double);

    double *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(blockSize, blockSize);
    dim3 numBlocks((N + blockSize - 1) / blockSize, (N + blockSize - 1) / blockSize);

    auto start = high_resolution_clock::now();
    
    matrixMulKernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    
    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<milliseconds>(stop - start);

    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

    cout << "Size: " << N << "x" << N << endl;
    cout << "Block Size: " << blockSize << "x" << blockSize << endl;
    cout << "Time: " << duration.count() << " ms" << endl;

    saveMatrixFlat(h_C, N, "result_C.txt");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}